"""
Единый офлайн/онлайн-модуль отбора кандидатов и расчета признакового пространства (FeatureStore).
Зона ответственности: U2 (п. 3.2 и п. 4 ARCHITECTURE.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import validate_contract

_SESSION_KEY = ["session_id", "user_client_id"]
_DAY = pd.Timedelta(days=1)


class FeatureStore:
    """
    Формирует пул товаров-кандидатов и рассчитывает вектор признаков регулярности спроса
    и циклов потребления (feat_cycle_*, feat_u2s_*, feat_user_*, feat_sku_*, feat_ctx_*)
    строго на исторических событиях (< session_start_ts).

    Обеспечивает идентичность признаков (Training-Serving Parity) между:
      - build_offline_dataset() для батчевого обучения и валидации (U4);
      - build_online_features() для онлайн-инференса в локальном веб-стенде (U3).
    """

    def __init__(self, half_life_days: float = 14.0, default_interval_days: float = 14.0) -> None:
        self.half_life_days = half_life_days
        self.default_interval_days = default_interval_days
        self.sku_popularity_: pd.DataFrame | None = None
        self.global_interval_median_: float = default_interval_days

    def fit(self, train_events_df: pd.DataFrame, sku_catalog_df: pd.DataFrame) -> "FeatureStore":
        """Обучает глобальные статистики популярности SKU из справочника на обучающих событиях."""
        validate_contract(train_events_df, "events_sessionized")

        valid_adds = train_events_df.loc[
            (train_events_df["is_cart_add"] == 1) & train_events_df["sku"].notna(),
            ["user_client_id", "sku", "timestamp"],
        ].copy()
        valid_adds["sku"] = valid_adds["sku"].astype("int64")

        catalog_skus = set(sku_catalog_df["sku"].astype("int64").unique())
        valid_adds = valid_adds[valid_adds["sku"].isin(catalog_skus)]

        if len(valid_adds) > 0:
            counts = valid_adds["sku"].value_counts()
            max_cnt = max(int(counts.max()), 1)
            pop_df = pd.DataFrame(
                {
                    "sku": counts.index.to_numpy(dtype="int64"),
                    "feat_sku_popularity": (counts.to_numpy(dtype=np.float32) / max_cnt).round(4),
                }
            )
        else:
            pop_df = pd.DataFrame(
                {
                    "sku": sku_catalog_df["sku"].astype("int64").to_numpy(),
                    "feat_sku_popularity": np.float32(0.1),
                }
            )

        self.sku_popularity_ = pop_df.sort_values(
            by=["feat_sku_popularity", "sku"],
            ascending=[False, True],
        ).reset_index(drop=True)
        return self

    def build_offline_dataset(
        self,
        target_sessions_df: pd.DataFrame,
        historical_events_df: pd.DataFrame,
        sku_catalog_df: pd.DataFrame,
        targets_df: pd.DataFrame | None = None,
        top_k: int = 80,
    ) -> pd.DataFrame:
        """
        Формирует матрицу кандидатов и признаков по контракту п. 3.2 строго без утечки будущего.
        """
        if self.sku_popularity_ is None:
            raise RuntimeError("FeatureStore не обучен. Сначала вызовите fit().")

        validate_contract(historical_events_df, "events_sessionized")

        sessions = (
            target_sessions_df[[*_SESSION_KEY, "session_start_ts"]]
            .drop_duplicates(_SESSION_KEY)
            .copy()
        )
        sessions["session_start_ts"] = pd.to_datetime(sessions["session_start_ts"])

        # Отбираем только исторические добавления в корзину строго до начала целевой сессии
        adds = historical_events_df.loc[
            (historical_events_df["is_cart_add"] == 1) & historical_events_df["sku"].notna(),
            ["user_client_id", "session_id", "sku", "timestamp"],
        ].copy()
        adds["sku"] = adds["sku"].astype("int64")
        adds["timestamp"] = pd.to_datetime(adds["timestamp"])

        hist = sessions.merge(
            adds.rename(columns={"session_id": "hist_session_id"}),
            on="user_client_id",
            how="inner",
        )
        hist = hist[hist["timestamp"] < hist["session_start_ts"]].copy()

        # 1. Расчет пользовательских профильных признаков (средний размер корзины и число визитов)
        if len(hist) > 0:
            sess_sizes = (
                hist.groupby([*_SESSION_KEY, "hist_session_id"], as_index=False)["sku"]
                .nunique()
                .rename(columns={"sku": "cart_size"})
            )
            user_stats = (
                sess_sizes.groupby(_SESSION_KEY, as_index=False)
                .agg(
                    user_total_sessions=("hist_session_id", "nunique"),
                    feat_user_avg_cart_size=("cart_size", "mean"),
                )
            )
            last_sess_ts = (
                hist.groupby(_SESSION_KEY, as_index=False)["timestamp"]
                .max()
                .rename(columns={"timestamp": "user_last_ts"})
            )
            hist = hist.merge(last_sess_ts, on=_SESSION_KEY, how="left")
            hist["in_last_cart"] = (
                (hist["user_last_ts"] - hist["timestamp"]) <= pd.Timedelta(hours=2)
            ).astype("int8")

            # Расчет интервалов и давности по каждой паре (сессия, товар)
            hist["age_days"] = np.maximum(
                (hist["session_start_ts"] - hist["timestamp"]) / _DAY,
                0.5,
            )
            hist["decay_w"] = 0.5 ** (hist["age_days"] / self.half_life_days)

            u2s = (
                hist.groupby([*_SESSION_KEY, "sku"], as_index=False)
                .agg(
                    buy_sessions=("hist_session_id", "nunique"),
                    decay_sum=("decay_w", "sum"),
                    feat_cycle_days_since_last=("age_days", "min"),
                    max_age_days=("age_days", "max"),
                    feat_u2s_last_cart=("in_last_cart", "max"),
                )
            )
            u2s = u2s.merge(user_stats, on=_SESSION_KEY, how="left")
            u2s["feat_u2s_buy_rate"] = (
                u2s["buy_sessions"] / np.maximum(u2s["user_total_sessions"], 1)
            ).clip(0.01, 1.0)

            span_days = np.maximum(u2s["max_age_days"] - u2s["feat_cycle_days_since_last"], 1.0)
            est_interval = np.where(
                u2s["buy_sessions"] > 1,
                span_days / np.maximum(u2s["buy_sessions"] - 1, 1),
                self.default_interval_days,
            )
            u2s["feat_cycle_avg_interval"] = np.clip(est_interval, 2.0, 60.0)
            u2s["feat_cycle_maturity"] = (
                u2s["feat_cycle_days_since_last"] / u2s["feat_cycle_avg_interval"]
            ).round(4)

            max_decay = u2s.groupby(_SESSION_KEY)["decay_sum"].transform("max").clip(lower=1e-6)
            u2s["feat_u2s_time_decay"] = (u2s["decay_sum"] / max_decay).round(4)
            u2s["candidate_raw_score"] = (
                0.50 + 0.50 * (0.6 * u2s["feat_u2s_time_decay"] + 0.4 * u2s["feat_u2s_buy_rate"])
            ).clip(0.50, 0.99)

            habit_cands = u2s[
                [
                    *_SESSION_KEY,
                    "sku",
                    "candidate_raw_score",
                    "feat_u2s_last_cart",
                    "feat_u2s_buy_rate",
                    "feat_u2s_time_decay",
                    "feat_cycle_days_since_last",
                    "feat_cycle_avg_interval",
                    "feat_cycle_maturity",
                    "feat_user_avg_cart_size",
                ]
            ].assign(
                source_habit=np.int8(1),
                source_search=np.int8(0),
                source_collab=np.int8(0),
                source_cold=np.int8(0),
                is_new_item=np.int8(0),
            )
        else:
            user_stats = sessions[_SESSION_KEY].assign(
                user_total_sessions=0,
                feat_user_avg_cart_size=4.0,
            )
            habit_cands = pd.DataFrame()

        # 2. Генератор популярности / холодного старта (добивает пул кандидатов до top_k)
        top_pop = self.sku_popularity_.head(top_k).copy()
        cold_cands = sessions[_SESSION_KEY].merge(top_pop, how="cross")
        cold_cands = cold_cands.merge(
            user_stats[[*_SESSION_KEY, "feat_user_avg_cart_size"]],
            on=_SESSION_KEY,
            how="left",
        )
        cold_cands["feat_user_avg_cart_size"] = cold_cands["feat_user_avg_cart_size"].fillna(4.0)
        cold_cands["candidate_raw_score"] = (0.45 * cold_cands["feat_sku_popularity"]).clip(0.01, 0.49)
        cold_cands = cold_cands.assign(
            source_habit=np.int8(0),
            source_search=np.int8(0),
            source_collab=np.int8(1),
            source_cold=np.int8(1),
            is_new_item=np.int8(1),
            feat_u2s_last_cart=np.int8(0),
            feat_u2s_buy_rate=0.0,
            feat_u2s_time_decay=0.0,
            feat_cycle_days_since_last=999.0,
            feat_cycle_avg_interval=self.default_interval_days,
            feat_cycle_maturity=0.0,
        ).drop(columns=["feat_sku_popularity"])

        all_cands = (
            pd.concat([habit_cands, cold_cands], ignore_index=True)
            if len(habit_cands) > 0
            else cold_cands
        )

        # Дедупликация (приоритет у habit_cands, так как их candidate_raw_score >= 0.50)
        all_cands = all_cands.sort_values(
            by=[*_SESSION_KEY, "is_new_item", "candidate_raw_score", "sku"],
            ascending=[True, True, True, False, True],
        ).drop_duplicates(subset=[*_SESSION_KEY, "sku"], keep="first")

        all_cands = all_cands.sort_values(
            by=[*_SESSION_KEY, "candidate_raw_score", "sku"],
            ascending=[True, True, False, True],
        )
        all_cands = all_cands[all_cands.groupby(_SESSION_KEY, sort=False).cumcount() < top_k].copy()

        # Присоединяем глобальную популярность SKU и контекст сессии (выходной день)
        all_cands = all_cands.merge(self.sku_popularity_, on="sku", how="left")
        all_cands["feat_sku_popularity"] = all_cands["feat_sku_popularity"].fillna(0.05)

        sess_ctx = sessions[[*_SESSION_KEY, "session_start_ts"]].copy()
        sess_ctx["feat_ctx_is_weekend"] = (
            sess_ctx["session_start_ts"].dt.dayofweek.isin([5, 6]).astype("int8")
        )
        all_cands = all_cands.merge(
            sess_ctx[[*_SESSION_KEY, "feat_ctx_is_weekend"]],
            on=_SESSION_KEY,
            how="left",
        )

        # Присоединение таргета в офлайн-режиме
        if targets_df is not None:
            validate_contract(targets_df, "session_targets")
            pos_targets = (
                targets_df[targets_df["target"] == 1][[*_SESSION_KEY, "sku"]]
                .drop_duplicates()
                .assign(target=np.int8(1))
            )
            all_cands = all_cands.merge(pos_targets, on=[*_SESSION_KEY, "sku"], how="left")
            all_cands["target"] = all_cands["target"].fillna(0).astype("int8")

        all_cands = all_cands.astype(
            {
                "sku": "int64",
                "source_habit": "int8",
                "source_search": "int8",
                "source_collab": "int8",
                "source_cold": "int8",
                "candidate_raw_score": "float32",
                "is_new_item": "int8",
                "feat_u2s_last_cart": "int8",
                "feat_u2s_buy_rate": "float32",
                "feat_u2s_time_decay": "float32",
                "feat_cycle_days_since_last": "float32",
                "feat_cycle_avg_interval": "float32",
                "feat_cycle_maturity": "float32",
                "feat_user_avg_cart_size": "float32",
                "feat_sku_popularity": "float32",
                "feat_ctx_is_weekend": "int8",
            }
        ).reset_index(drop=True)

        validate_contract(all_cands, "features_df", require_features=True)
        return all_cands

    def build_online_features(
        self,
        user_history_events_df: pd.DataFrame,
        current_ts: pd.Timestamp,
        sku_catalog_df: pd.DataFrame,
        top_k: int = 80,
    ) -> pd.DataFrame:
        """
        Онлайн-генерация кандидатов и признаков для одного визита в локальном веб-стенде.
        Использует ту же векторизованную логику, что и build_offline_dataset().
        """
        if len(user_history_events_df) > 0:
            user_id = user_history_events_df["user_client_id"].iloc[0]
        else:
            user_id = 0

        virtual_session_df = pd.DataFrame(
            {
                "session_id": ["online_session"],
                "user_client_id": [user_id],
                "session_start_ts": [pd.to_datetime(current_ts)],
            }
        )
        return self.build_offline_dataset(
            target_sessions_df=virtual_session_df,
            historical_events_df=user_history_events_df,
            sku_catalog_df=sku_catalog_df,
            targets_df=None,
            top_k=top_k,
        )
