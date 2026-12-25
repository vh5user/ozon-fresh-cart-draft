"""
Единый офлайн/онлайн-модуль отбора кандидатов и расчета признакового пространства (FeatureStore).
Зона ответственности: U2 (п. 3.2 и п. 4 ARCHITECTURE.md).
"""

from __future__ import annotations

import hashlib
from itertools import islice

import numpy as np
import pandas as pd

from src.contracts import validate_contract
from src.data_and_personas import build_item_to_item, enrich_catalog, item_neighbor_table, visit_deadlines

_SESSION_KEY = ["session_id", "user_client_id"]
_SOURCES = frozenset({"habit", "cold", "search", "collab"})
_DAY = pd.Timedelta(days=1)
_DTYPES = {
    "feat_user_history_visits": "int32",
    "sku":"int64", "source_habit":"int8", "source_search":"int8", "source_collab":"int8", "source_cold":"int8",
    "candidate_raw_score":"float32", "is_new_item":"int8", "feat_u2s_last_cart":"int8", "feat_u2s_buy_rate":"float32",
    "feat_u2s_time_decay":"float32", "feat_cycle_days_since_last":"float32", "feat_cycle_avg_interval":"float32",
    "feat_cycle_maturity":"float32", "feat_user_avg_cart_size":"float32", "feat_sku_popularity":"float32", "feat_ctx_is_weekend":"int8",
    "feat_sku_category_id":"int32", "feat_sku_semantic_group":"int32", "feat_u2s_category_cooccurrence":"float32",
    "feat_u2s_view_count":"int32", "feat_u2s_search_hits":"int32", "feat_u2s_days_since_view":"float32", "feat_u2s_collab_score":"float32",
}


class FeatureStore:
    """
    Формирует пул товаров-кандидатов и рассчитывает вектор признаков регулярности спроса
    и циклов потребления (feat_cycle_*, feat_u2s_*, feat_user_*, feat_sku_*, feat_ctx_*)
    строго на исторических событиях (< session_start_ts).

    Обеспечивает идентичность признаков (Training-Serving Parity) между:
      - build_offline_dataset() для батчевого обучения и валидации (U4);
      - build_online_features() для онлайн-инференса в локальном веб-стенде (U3).
    """

    def __init__(self, half_life_days: float = 14.0, default_interval_days: float = 14.0, interest_half_life_days: float = 7.0) -> None:
        self.half_life_days = half_life_days
        self.default_interval_days = default_interval_days
        self.interest_half_life_days = interest_half_life_days
        self.sku_popularity_: pd.DataFrame | None = None
        self._last_train_ts = pd.NaT
        self._train_before: pd.Timestamp | None = None
        self.global_interval_median_: float = default_interval_days
        self.sku_intervals_: pd.Series = pd.Series(dtype="float64")
        self.category_intervals_: pd.Series = pd.Series(dtype="float64")
        self.sku_categories_: pd.Series = pd.Series(dtype="object")
        self.query_index_: pd.DataFrame = pd.DataFrame(columns=["query", "sku"])
        self.item_neighbors_ = pd.DataFrame(columns=["sku_a", "sku_b", "cosine"])
        self.category_ids_: pd.Series = pd.Series(dtype="int32")
        self.semantic_ids_: pd.Series = pd.Series(dtype="int32")

    @staticmethod
    def _stable_id(value: object) -> int:
        return int.from_bytes(hashlib.blake2b(str(value).encode("utf-8"), digest_size=4).digest(), "big") & 0x7fffffff

    def fit(self, train_events_df: pd.DataFrame, sku_catalog_df: pd.DataFrame, *,
            before: pd.Timestamp | None = None) -> "FeatureStore":
        """Обучает популярность и интервалы повторных покупок только на train.

        С before берем визиты, у которых к границе уже истек таймаут U1.
        Без before ожидаем готовый срез завершенных визитов.

        Интервал — медиана положительных промежутков между разными корзинами
        одного пользователя с одним SKU. Медиана устойчива к длинным паузам.
        Для нового пользователя используем медиану SKU, затем категории и
        наконец default_interval_days; оценку ограничиваем 2–60 днями.
        """
        # При ошибке повторного fit нельзя смешивать старую статистику с новой границей.
        self.sku_popularity_ = None
        validate_contract(train_events_df, "events_sessionized")
        times = pd.to_datetime(train_events_df["timestamp"], utc=True, format="mixed")
        if times.isna().any():
            raise ValueError("Для обучения нужны временные метки всех событий.")
        self._train_before = None
        if before is not None:
            cutoff = pd.to_datetime(before, utc=True)
            if pd.isna(cutoff):
                raise ValueError("Для before нужна дата начала оцениваемого периода.")
            self._train_before = cutoff
            mask = visit_deadlines(train_events_df, times) < cutoff
            train_events_df = train_events_df.loc[mask]
            times = times.loc[mask]
        self._last_train_ts = times.max()

        valid_adds = train_events_df.loc[
            (train_events_df["is_cart_add"] == 1) & train_events_df["sku"].notna(),
            ["user_client_id", "session_id", "sku", "timestamp"],
        ].copy()
        valid_adds["sku"] = valid_adds["sku"].astype("int64")

        catalog_skus = set(sku_catalog_df["sku"].astype("int64").unique())
        valid_adds = valid_adds[valid_adds["sku"].isin(catalog_skus)]

        # Используем готовые признаки U1 или строим сигнатуры по тому же правилу.
        catalog = sku_catalog_df.copy()
        if "category" not in catalog: catalog["category"] = ""
        if "sku_name" not in catalog: catalog["sku_name"] = ""
        if "semantic_signature" not in catalog and "semantic_group" not in catalog and "feat_sku_semantic_group" not in catalog:
            has_brands = "brand" in catalog.columns
            catalog = enrich_catalog(catalog)
            if not has_brands:
                # Для частых товаров без атрибута brand сохраняем тип и сорт;
                # иначе название марки попало бы в подпись как часть продукта.
                names = catalog["sku_name"].fillna("").astype(str).str.lower().str.replace("ё", "е")
                eggs = names.str.contains(r"\bяйц[ао]\b", regex=True)
                grade = names.str.extract(r"\b[сc]([0-2oо])\b", expand=False).fillna("?").replace({"о":"0", "o":"0"})
                kind = np.select([names.str.contains("перепел", regex=False), names.str.contains("курин", regex=False)], ["перепелиные", "куриные"], default="тип не указан")
                catalog.loc[eggs, "semantic_signature"] = ("яйца|" + pd.Series(kind, index=catalog.index) + "|с" + grade).loc[eggs]
                mince = names.str.contains("фарш", regex=False)
                meat = names.str.extract(r"(свин\w*|говяж\w*|курин\w*|индюш\w*|индюшат\w*)", expand=False).fillna("")
                meat = meat.str.replace(r"^(свин|говяж|курин|индюш).*", r"\1", regex=True)
                selected = mince & meat.ne("")
                catalog.loc[selected, "semantic_signature"] = ("фарш|" + meat).loc[selected]
        if "feat_sku_category_id" in catalog and catalog["feat_sku_category_id"].notna().all():
            self.category_ids_ = catalog.set_index("sku")["feat_sku_category_id"].astype("int32")
        else:
            self.category_ids_ = catalog.set_index("sku")["category"].fillna("").map(self._stable_id).astype("int32")
        if "feat_sku_semantic_group" in catalog:
            self.semantic_ids_ = catalog.set_index("sku")["feat_sku_semantic_group"].astype("int32")
        else:
            semcol = "semantic_signature" if "semantic_signature" in catalog else "semantic_group"
            self.semantic_ids_ = catalog.set_index("sku")[semcol].fillna("").map(self._stable_id).astype("int32")

        self.item_neighbors_ = item_neighbor_table(build_item_to_item(valid_adds, catalog))

        # Поисковый индекс строим только при fit: пары запрос–товар в train и
        # отдельные слова названий каталога. До 20 SKU на запрос.
        searches = train_events_df.loc[
            train_events_df["is_cart_add"].eq(0) & train_events_df["search_query"].notna(),
            ["user_client_id", "session_id", "search_query", "sku"],
        ].copy()
        searches["query"] = searches["search_query"].astype("string").str.lower().str.replace(r"[^\w\s]", " ", regex=True).str.strip().str.replace(r"\s+", " ", regex=True)
        searches = searches.loc[searches["query"].ne("")]
        linked = searches[["user_client_id", "session_id", "query"]].merge(
            valid_adds[["user_client_id", "session_id", "sku"]], on=["user_client_id", "session_id"], how="inner")
        direct = searches.loc[searches["sku"].notna(), ["query", "sku"]]
        names = sku_catalog_df[["sku", "sku_name"]].copy()
        names["query"] = names["sku_name"].fillna("").astype(str).str.lower().str.findall(r"[\w]+")
        names = names.explode("query")
        names = names.loc[names["query"].notna() & names["query"].str.len().ge(3), ["query", "sku"]]
        index = pd.concat([linked[["query", "sku"]], direct, names], ignore_index=True)
        index = index.loc[index["sku"].notna() & index["sku"].isin(catalog_skus)].copy()
        if not index.empty:
            index["sku"] = index["sku"].astype("int64")
            index = index.groupby(["query", "sku"], as_index=False).size().sort_values(["query", "size", "sku"], ascending=[True, False, True])
            self.query_index_ = index.groupby("query", sort=False).head(20)[["query", "sku"]].reset_index(drop=True)
        else:
            self.query_index_ = pd.DataFrame(columns=["query", "sku"])

        self.sku_intervals_ = pd.Series(dtype="float64")
        self.category_intervals_ = pd.Series(dtype="float64")
        if "category" in sku_catalog_df.columns:
            categories = sku_catalog_df[["sku", "category"]].dropna(subset=["sku"]).drop_duplicates("sku")
            self.sku_categories_ = categories.set_index("sku")["category"]
        else:
            self.sku_categories_ = pd.Series(dtype="object")
        purchases = valid_adds.copy()
        purchases["timestamp"] = pd.to_datetime(purchases["timestamp"], utc=True, format="mixed")
        purchases = purchases.groupby(["user_client_id", "sku", "session_id"], as_index=False, observed=True)["timestamp"].min()
        purchases = purchases.sort_values(["user_client_id", "sku", "timestamp"])
        purchases["interval"] = purchases.groupby(["user_client_id", "sku"])["timestamp"].diff().dt.total_seconds() / 86400
        gaps = purchases.loc[purchases["interval"] > 0].copy()
        if not gaps.empty:
            self.sku_intervals_ = gaps.groupby("sku")["interval"].median().clip(2, 60)
            gaps["category"] = gaps["sku"].map(self.sku_categories_)
            self.category_intervals_ = gaps.groupby("category")["interval"].median().clip(2, 60)

        if len(valid_adds) > 0:
            # При равных частотах сохраняем порядок SKU, заданный groupby.
            counts = valid_adds.groupby("sku").size().sort_values(ascending=False, kind="stable")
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
                    "sku": sku_catalog_df["sku"].astype("int64").sort_values().to_numpy(),
                    "feat_sku_popularity": np.float32(0.0),
                }
            )

        self.sku_popularity_ = pop_df
        return self

    def _collab_candidates(self, bought: pd.DataFrame, current_skus: set[int]) -> pd.DataFrame:
        """До 20 доступных новинок на купленный SKU и до 25 на весь визит."""
        rows = []
        # У каждого SKU непрерывный диапазон соседей без отдельных Python-объектов на каждую связь.
        sources = self.item_neighbors_["sku_a"].to_numpy()
        neighbors = self.item_neighbors_["sku_b"].to_numpy()
        cosine = self.item_neighbors_["cosine"].to_numpy()
        histories = bought.groupby(_SESSION_KEY, sort=False)["sku"].agg(set).reset_index()
        for session, user, known in histories.itertuples(index=False, name=None):
            scores: dict[int, float] = {}
            for source in known:
                start = sources.searchsorted(source)
                end = sources.searchsorted(source, side="right")
                available = ((sku, score) for sku, score in zip(neighbors[start:end], cosine[start:end])
                             if sku in current_skus and sku not in known)
                for sku, score in islice(available, 20):
                    scores[sku] = max(score, scores.get(sku, 0.0))
            strongest = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:25]
            rows.extend((session, user, sku, score) for sku, score in strongest)
        return pd.DataFrame(rows, columns=[*_SESSION_KEY, "sku", "collab_score"])

    def build_offline_dataset(
        self,
        target_sessions_df: pd.DataFrame,
        historical_events_df: pd.DataFrame,
        sku_catalog_df: pd.DataFrame,
        targets_df: pd.DataFrame | None = None,
        top_k: int = 80,
        *,
        sources: set[str] | frozenset[str] = _SOURCES,
    ) -> pd.DataFrame:
        """
        Формирует матрицу кандидатов и признаков по контракту п. 3.2 строго без утечки будущего.
        sources ограничивает отбор и ранжирование. Для оценки новинок всегда сохраняем
        фактическую историю просмотров и поиска у отобранных товаров.
        """
        if self.sku_popularity_ is None:
            raise RuntimeError("FeatureStore не обучен. Сначала вызовите fit().")
        if not isinstance(sources, (set, frozenset)) or not sources or not sources <= _SOURCES:
            raise ValueError("Передайте множество источников из habit, cold, search, collab.")

        if historical_events_df.empty:
            historical_events_df = historical_events_df.reindex(columns=list(dict.fromkeys([*historical_events_df.columns, "user_client_id", "session_id", "timestamp", "sku", "is_cart_add", "action_type", "action_family", "search_query"])))
        validate_contract(historical_events_df, "events_sessionized")

        if target_sessions_df.empty or top_k <= 0 or sku_catalog_df.empty:
            result = pd.DataFrame({"session_id": pd.Series(dtype="object"), "user_client_id": pd.Series(dtype="object"), **{key: pd.Series(dtype=value) for key,value in _DTYPES.items()}})
            if targets_df is not None:
                result["target"] = pd.Series(dtype="int8")
            return result

        sessions = (
            target_sessions_df[[*_SESSION_KEY, "session_start_ts"]]
            .drop_duplicates(_SESSION_KEY)
            .copy()
        )
        # На pandas 2 группировка категорий создает и несуществующие пары пользователь-визит.
        for key in _SESSION_KEY:
            if isinstance(sessions[key].dtype, pd.CategoricalDtype):
                sessions[key] = sessions[key].astype(sessions[key].cat.categories.dtype)
        sessions["session_start_ts"] = pd.to_datetime(sessions["session_start_ts"], utc=True, format="mixed")
        if sessions["session_start_ts"].isna().any():
            raise ValueError("Для каждого визита нужно время начала.")
        start = sessions["session_start_ts"].min()
        if ((self._train_before is not None and self._train_before > start)
                or (pd.notna(self._last_train_ts) and self._last_train_ts >= start)):
            raise ValueError("Обучите FeatureStore.fit с before до начала первого оцениваемого визита.")

        # У профиля одно время на корзину. Учитываем и визиты без покупок.
        history = historical_events_df[[*_SESSION_KEY, "timestamp"]].copy()
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True, format="mixed")
        starts = history.groupby(_SESSION_KEY, as_index=False, observed=True).agg(visit_start=("timestamp", "min"))
        visits = sessions.merge(starts.drop(columns="session_id"), on="user_client_id", how="inner")
        past = visits.loc[visits["visit_start"] < visits["session_start_ts"]]
        history_visit_counts = past.groupby(_SESSION_KEY).size().rename("feat_user_history_visits")

        # Отбираем только исторические добавления в корзину строго до начала целевой сессии
        adds = historical_events_df.loc[
            (historical_events_df["is_cart_add"] == 1) & historical_events_df["sku"].notna(),
            ["user_client_id", "session_id", "sku", "timestamp"],
        ].copy()
        adds["sku"] = adds["sku"].astype("int64")
        adds = adds.loc[adds["sku"].isin(sku_catalog_df["sku"].dropna())]
        adds["timestamp"] = pd.to_datetime(adds["timestamp"], utc=True, format="mixed")
        # Проверяем время самого добавления до замены его временем начала визита.
        adds = adds.groupby([*_SESSION_KEY, "sku"], as_index=False, observed=True)["timestamp"].min()
        adds = adds.merge(starts, on=_SESSION_KEY, how="left")

        hist = sessions.merge(
            adds.rename(columns={"session_id": "hist_session_id"}),
            on="user_client_id",
            how="inner",
        )
        hist = hist[hist["timestamp"] < hist["session_start_ts"]].copy()
        hist["timestamp"] = hist.pop("visit_start")

        # 1. Расчет пользовательских профильных признаков (средний размер корзины и число визитов)
        if len(hist) > 0:
            sess_sizes = (
                hist.groupby([*_SESSION_KEY, "hist_session_id"], as_index=False, observed=True)["sku"]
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
            cat_visits = hist[[*_SESSION_KEY, "hist_session_id", "sku"]].drop_duplicates().copy()
            cat_visits["category"] = cat_visits["sku"].map(self.sku_categories_)
            cat_counts = cat_visits.groupby([*_SESSION_KEY, "hist_session_id", "category"], as_index=False, observed=True)["sku"].nunique()
            cat_counts["multiple"] = cat_counts["sku"].ge(2).astype("int8")
            cooccurrence = cat_counts.groupby([*_SESSION_KEY, "category"], as_index=False)["multiple"].mean().rename(columns={"multiple":"feat_u2s_category_cooccurrence"})
            last_session = hist.sort_values("timestamp").drop_duplicates(_SESSION_KEY, keep="last")[[*_SESSION_KEY, "hist_session_id"]].rename(columns={"hist_session_id":"last_hist_session_id"})
            hist = hist.merge(last_session, on=_SESSION_KEY, how="left")
            hist["in_last_cart"] = hist["hist_session_id"].eq(hist["last_hist_session_id"]).astype("int8")

            # Расчет интервалов и давности по каждой паре (сессия, товар)
            hist["age_days"] = np.maximum(
                (hist["session_start_ts"] - hist["timestamp"]) / _DAY,
                0.0,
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

            visits = hist.groupby([*_SESSION_KEY, "sku", "hist_session_id"], as_index=False, observed=True)["timestamp"].min()
            visits = visits.sort_values([*_SESSION_KEY, "sku", "timestamp"])
            visits["gap"] = visits.groupby([*_SESSION_KEY, "sku"])["timestamp"].diff().dt.total_seconds() / 86400
            personal = visits.loc[visits["gap"] > 0].groupby([*_SESSION_KEY, "sku"], as_index=False)["gap"].median()
            u2s = u2s.merge(personal, on=[*_SESSION_KEY, "sku"], how="left")
            sku_fallback = u2s["sku"].map(self.sku_intervals_)
            category_fallback = u2s["sku"].map(self.sku_categories_).map(self.category_intervals_)
            u2s["feat_cycle_avg_interval"] = u2s["gap"].fillna(sku_fallback).fillna(category_fallback).fillna(self.default_interval_days).clip(2.0, 60.0)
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
            cooccurrence = pd.DataFrame(columns=[*_SESSION_KEY, "category", "feat_u2s_category_cooccurrence"])
            user_stats = sessions[_SESSION_KEY].assign(
                user_total_sessions=0,
                feat_user_avg_cart_size=4.0,
            )
            habit_cands = pd.DataFrame()

        # 2. Генератор популярности / холодного старта (добивает пул кандидатов до top_k)
        current_skus = set(sku_catalog_df["sku"].dropna().astype("int64"))
        top_pop = self.sku_popularity_.loc[self.sku_popularity_["sku"].isin(current_skus)].head(top_k).copy()
        if "cold" not in sources:
            top_pop = top_pop.iloc[:0]
        top_pop["_source_rank"] = top_pop.index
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
            source_collab=np.int8(0),
            source_cold=np.int8(1),
            is_new_item=np.int8(1),
            feat_u2s_last_cart=np.int8(0),
            feat_u2s_buy_rate=0.0,
            feat_u2s_time_decay=0.0,
            feat_cycle_days_since_last=999.0,
            feat_cycle_avg_interval=self.default_interval_days,
            feat_cycle_maturity=0.0,
        ).drop(columns=["feat_sku_popularity"])
        cold_cands["feat_cycle_avg_interval"] = (
            cold_cands["sku"].map(self.sku_intervals_)
            .fillna(cold_cands["sku"].map(self.sku_categories_).map(self.category_intervals_))
            .fillna(self.default_interval_days).clip(2.0, 60.0)
        )
        cold_origin = cold_cands[[*_SESSION_KEY, "sku"]].drop_duplicates().assign(_cold_origin=np.int8(1))

        all_cands = (
            pd.concat([habit_cands, cold_cands], ignore_index=True)
            if "habit" in sources and len(habit_cands) > 0
            else cold_cands
        )

        # Сигналы интереса допускаются строго до начала целевой сессии.
        signals = historical_events_df.loc[
            historical_events_df["is_cart_add"].eq(0)
            & historical_events_df["action_type"].isin(["view", "click", "favorite", "search"]),
            ["user_client_id", "timestamp", "sku", "action_type", "search_query"],
        ].copy()
        signals["timestamp"] = pd.to_datetime(signals["timestamp"], utc=True, format="mixed")
        signals = sessions.merge(signals, on="user_client_id", how="inner")
        signals = signals.loc[signals["timestamp"] < signals["session_start_ts"]].copy()
        signals["query"] = signals["search_query"].astype("string").fillna("").str.lower().str.replace(r"[^\w\s]", " ", regex=True).str.strip().str.replace(r"\s+", " ", regex=True)
        signals["is_search"] = signals["action_type"].eq("search").astype("int8")
        signals["_signal_id"] = np.arange(len(signals), dtype="int64")
        direct_signals = signals.loc[signals["sku"].notna()].copy()
        direct_signals = direct_signals.loc[direct_signals["sku"].isin(current_skus)].copy()
        search_only = signals.loc[signals["sku"].isna() & signals["query"].ne("") & signals["is_search"].eq(1)].drop(columns="sku")
        exact = search_only[["_signal_id", "query"]].merge(self.query_index_, on="query", how="inner")[["_signal_id", "sku"]]
        words = search_only[["_signal_id", "query"]].copy()
        words["token"] = words["query"].str.split()
        words = words.explode("token").drop_duplicates(["_signal_id", "token"])
        needed = words.groupby("_signal_id")["token"].nunique()
        found = words.merge(self.query_index_, left_on="token", right_on="query", how="inner")
        found = found.groupby(["_signal_id", "sku"], as_index=False)["token"].nunique()
        found = found.loc[found["token"].eq(found["_signal_id"].map(needed)), ["_signal_id", "sku"]]
        query_matches = pd.concat([exact, found], ignore_index=True).drop_duplicates(["_signal_id", "sku"])
        query_matches = query_matches.loc[query_matches["sku"].isin(current_skus)]
        query_matches = query_matches.sort_values(["_signal_id", "sku"]).groupby("_signal_id", sort=False).head(20)
        query_signals = search_only.merge(query_matches, on="_signal_id", how="inner")
        interest = pd.concat([direct_signals, query_signals], ignore_index=True)
        if not interest.empty:
            interest["sku"] = interest["sku"].astype("int64")
            interest["view"] = (1 - interest["is_search"]).astype("int8")
            interest["days"] = (interest["session_start_ts"] - interest["timestamp"]).dt.total_seconds() / 86400
            istats = interest.groupby([*_SESSION_KEY, "sku"], as_index=False).agg(
                feat_u2s_view_count=("view", "sum"), feat_u2s_search_hits=("is_search", "sum"), feat_u2s_days_since_view=("days", "min"))
        else:
            istats = pd.DataFrame(columns=[*_SESSION_KEY, "sku", "feat_u2s_view_count", "feat_u2s_search_hits", "feat_u2s_days_since_view"])
        if "search" in sources and not istats.empty:
            new_interest = istats[[*_SESSION_KEY, "sku", "feat_u2s_days_since_view"]].merge(user_stats[[*_SESSION_KEY, "feat_user_avg_cart_size"]], on=_SESSION_KEY, how="left")
            new_interest["feat_user_avg_cart_size"] = new_interest["feat_user_avg_cart_size"].fillna(4.0)
            interest_score = 0.40 + 0.09 * np.exp2(-new_interest.pop("feat_u2s_days_since_view") / max(self.interest_half_life_days, 1e-6))
            new_interest = new_interest.assign(candidate_raw_score=interest_score, source_habit=np.int8(0), source_search=np.int8(1), source_collab=np.int8(0), source_cold=np.int8(0), is_new_item=np.int8(1), feat_u2s_last_cart=np.int8(0), feat_u2s_buy_rate=0.0, feat_u2s_time_decay=0.0, feat_cycle_days_since_last=999.0, feat_cycle_maturity=0.0)
            new_interest["feat_cycle_avg_interval"] = new_interest["sku"].map(self.sku_intervals_).fillna(new_interest["sku"].map(self.sku_categories_).map(self.category_intervals_)).fillna(self.default_interval_days).clip(2, 60)
            all_cands = pd.concat([all_cands, new_interest], ignore_index=True)

        # Находим товары, которые часто встречались с прошлыми покупками.
        bought = hist[[*_SESSION_KEY, "sku"]].drop_duplicates()
        collab = self._collab_candidates(bought, current_skus) if "collab" in sources else pd.DataFrame()
        if not collab.empty:
            new_collab = collab[[*_SESSION_KEY, "sku"]].merge(user_stats[[*_SESSION_KEY, "feat_user_avg_cart_size"]], on=_SESSION_KEY, how="left")
            new_collab["_source_rank"] = new_collab.groupby(_SESSION_KEY, sort=False).cumcount()
            new_collab["feat_user_avg_cart_size"] = new_collab["feat_user_avg_cart_size"].fillna(4.0)
            new_collab = new_collab.assign(candidate_raw_score=0.46, source_habit=np.int8(0), source_search=np.int8(0), source_collab=np.int8(1), source_cold=np.int8(0), is_new_item=np.int8(1), feat_u2s_last_cart=np.int8(0), feat_u2s_buy_rate=0.0, feat_u2s_time_decay=0.0, feat_cycle_days_since_last=999.0, feat_cycle_maturity=0.0)
            new_collab["feat_cycle_avg_interval"] = new_collab["sku"].map(self.sku_intervals_).fillna(new_collab["sku"].map(self.sku_categories_).map(self.category_intervals_)).fillna(self.default_interval_days).clip(2, 60)
            all_cands = pd.concat([all_cands, new_collab], ignore_index=True)
        else:
            collab = pd.DataFrame(columns=[*_SESSION_KEY, "sku", "collab_score"])

        # Дедупликация (приоритет у habit_cands, так как их candidate_raw_score >= 0.50)
        all_cands = all_cands.sort_values(
            by=[*_SESSION_KEY, "is_new_item", "candidate_raw_score", "sku"],
            ascending=[True, True, True, False, True],
        ).drop_duplicates(subset=[*_SESSION_KEY, "sku"], keep="first")

        if "habit" not in sources:
            all_cands = all_cands.merge(bought.assign(_known=True), on=[*_SESSION_KEY, "sku"], how="left")
            all_cands["is_new_item"] = all_cands.pop("_known").isna().astype("int8")

        all_cands = all_cands.merge(istats, on=[*_SESSION_KEY, "sku"], how="left")
        all_cands = all_cands.merge(cold_origin, on=[*_SESSION_KEY, "sku"], how="left")
        all_cands["source_cold"] = all_cands.pop("_cold_origin").fillna(0).astype("int8")
        has_interest = all_cands["feat_u2s_days_since_view"].notna()
        all_cands["source_search"] = (has_interest & ("search" in sources)).astype("int8")
        all_cands["feat_u2s_view_count"] = pd.to_numeric(all_cands["feat_u2s_view_count"]).fillna(0).astype("int32")
        all_cands["feat_u2s_search_hits"] = pd.to_numeric(all_cands["feat_u2s_search_hits"]).fillna(0).astype("int32")
        all_cands["feat_u2s_days_since_view"] = pd.to_numeric(all_cands["feat_u2s_days_since_view"]).fillna(999.0).astype("float32")
        all_cands = all_cands.merge(collab, on=[*_SESSION_KEY, "sku"], how="left")
        all_cands["feat_u2s_collab_score"] = pd.to_numeric(all_cands.pop("collab_score")).fillna(0).clip(0, 1).astype("float32")
        all_cands["source_collab"] = all_cands["feat_u2s_collab_score"].gt(0).astype("int8")
        all_cands["feat_sku_category_id"] = all_cands["sku"].map(self.category_ids_).fillna(0).astype("int32")
        all_cands["feat_sku_semantic_group"] = all_cands["sku"].map(self.semantic_ids_).fillna(0).astype("int32")
        all_cands["category"] = all_cands["sku"].map(self.sku_categories_)
        all_cands = all_cands.merge(cooccurrence, on=[*_SESSION_KEY, "category"], how="left").drop(columns="category")
        all_cands["feat_u2s_category_cooccurrence"] = pd.to_numeric(all_cands["feat_u2s_category_cooccurrence"]).fillna(0).astype("float32")

        # Одинаковые баллы после отсечения сохраняют исходный порядок источника.
        all_cands = all_cands.sort_values(
            by=[*_SESSION_KEY, "candidate_raw_score", "_source_rank", "sku"],
            ascending=[True, True, False, True, True],
        ).drop(columns="_source_rank")
        all_cands = all_cands[all_cands.groupby(_SESSION_KEY, sort=False).cumcount() < top_k].copy()

        # Присоединяем глобальную популярность SKU и контекст сессии (выходной день)
        all_cands = all_cands.merge(self.sku_popularity_, on="sku", how="left")
        all_cands["feat_sku_popularity"] = all_cands["feat_sku_popularity"].fillna(0.0)
        all_cands = all_cands.join(history_visit_counts, on=_SESSION_KEY)
        all_cands["feat_user_history_visits"] = all_cands["feat_user_history_visits"].fillna(0).astype("int32")

        sess_ctx = sessions[[*_SESSION_KEY, "session_start_ts"]].copy()
        sess_ctx["feat_ctx_is_weekend"] = (
            sess_ctx["session_start_ts"].dt.day_of_week.isin([5, 6]).astype("int8")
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
