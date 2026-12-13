"""
Модуль ранжирования кандидатов, разрешения субститутов, контура Exploration и офлайн-валидации.
Зона ответственности: U4 (п. 3.3 и п. 4 ARCHITECTURE.md).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.contracts import FEATURE_PREFIXES, generate_synthetic_benchmark, validate_contract

_BASE_CYCLE_FEATURES: tuple[str, ...] = (
    "feat_u2s_last_cart",
    "feat_u2s_buy_rate",
    "feat_u2s_time_decay",
    "feat_cycle_days_since_last",
    "feat_cycle_avg_interval",
    "feat_cycle_maturity",
    "feat_user_avg_cart_size",
    "feat_sku_popularity",
    "feat_ctx_is_weekend",
)

_EXPLORATION_FEATURES: tuple[str, ...] = (
    "feat_u2s_view_count",
    "feat_u2s_search_hits",
    "feat_u2s_days_since_view",
    "feat_u2s_category_cooccurrence",
)


class CartRanker:
    """
    Реализует 6 этапов развития алгоритма формирования черновика корзины:
      - Этап 1: 'last_cart' (fixed_k=6) — повтор последней корзины.
      - Этап 2: 'time_decay' (fixed_k=6) — частотная модель с затуханием давности.
      - Этап 3: 'ml_boosting' (fixed_k=6) — градиентный бустинг на циклах потребления.
      - Этап 4: 'ml_boosting' (dynamic_utility) — бустинг + динамический выбор размера черновика.
      - Этап 5: 'ml_boosting' (resolve_substitutes=True) — бустинг + индивидуальный фильтр субститутов
                (подавление чередуемых дубликатов при сохранении совместно покупаемых комплементов).
      - Этап 6: 'ml_boosting' (include_exploration=True) — бустинг с признаками неподтвержденного интереса
                (просмотры, клики, поиск без покупки для прогноза новых товаров).
    """

    def __init__(
        self,
        model_type: str = "ml_boosting",
        sizing_strategy: str = "dynamic_utility",
        fixed_k: int = 6,
        prob_threshold: float = 0.35,
        utility_threshold: float = 0.34,
        exploration_draft_threshold: float = 0.52,
        resolve_substitutes: bool = False,
        substitute_cooc_threshold: float = 0.15,
        include_exploration: bool = False,
        min_k: int = 1,
        max_k: int = 12,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.sizing_strategy = sizing_strategy
        self.fixed_k = fixed_k
        self.prob_threshold = prob_threshold
        self.utility_threshold = utility_threshold
        self.exploration_draft_threshold = exploration_draft_threshold
        self.resolve_substitutes = resolve_substitutes
        self.substitute_cooc_threshold = substitute_cooc_threshold
        self.include_exploration = include_exploration
        self.min_k = min_k
        self.max_k = max_k
        self.random_state = random_state

        self.feature_cols_: list[str] = []
        self.model_: Any = None
        self.is_fitted_: bool = False

    def _select_feature_cols(self, df: pd.DataFrame) -> list[str]:
        all_feats = [col for col in df.columns if col.startswith(FEATURE_PREFIXES)]
        if not self.include_exploration:
            base_available = [col for col in all_feats if col in _BASE_CYCLE_FEATURES]
            if base_available:
                return sorted(base_available)
        # Исключаем технические ID групп из дерева, оставляя количественные признаки
        excluded = {"feat_sku_category_id", "feat_sku_semantic_group"}
        return sorted([col for col in all_feats if col not in excluded])

    def fit(
        self,
        train_features_df: pd.DataFrame,
        val_features_df: pd.DataFrame | None = None,
    ) -> "CartRanker":
        """Обучает градиентный бустинг на матрице признаков от U2."""
        validate_contract(train_features_df, "features_df", require_features=False)
        if val_features_df is not None:
            validate_contract(val_features_df, "features_df", require_features=False)

        self.feature_cols_ = self._select_feature_cols(train_features_df)

        if self.model_type == "ml_boosting":
            if "target" not in train_features_df.columns:
                raise ValueError("Для обучения 'ml_boosting' в train_features_df необходим столбец 'target'.")
            if not self.feature_cols_:
                raise ValueError("В train_features_df отсутствуют признаки с префиксами feat_*.")

            train_sub = train_features_df
            if not self.include_exploration and "is_new_item" in train_features_df.columns:
                # До Этапа 6 бустинг фокусируется на повторном спросе
                repeat_mask = train_features_df["is_new_item"] == 0
                if repeat_mask.any():
                    train_sub = train_features_df

            x_train = train_sub[self.feature_cols_].fillna(0.0).to_numpy(dtype=np.float32)
            y_train = train_sub["target"].to_numpy(dtype=np.int32)

            self.model_ = HistGradientBoostingClassifier(
                max_iter=130,
                learning_rate=0.06,
                max_depth=5,
                min_samples_leaf=18,
                random_state=self.random_state,
            )
            self.model_.fit(x_train, y_train)

        self.is_fitted_ = True
        return self

    def _predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_type == "last_cart":
            if "feat_u2s_last_cart" in df.columns:
                base = df["feat_u2s_last_cart"].fillna(0).to_numpy(dtype=np.float32)
                tie_breaker = df.get("feat_u2s_buy_rate", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy()
                return np.clip(0.75 * base + 0.24 * tie_breaker, 0.0, 1.0).astype(np.float32)
            return np.clip(df["candidate_raw_score"].to_numpy(dtype=np.float32), 0.0, 1.0)

        if self.model_type == "time_decay":
            if "feat_u2s_time_decay" in df.columns and "feat_u2s_buy_rate" in df.columns:
                td = df["feat_u2s_time_decay"].fillna(0.0).to_numpy(dtype=np.float32)
                br = df["feat_u2s_buy_rate"].fillna(0.0).to_numpy(dtype=np.float32)
                return np.clip(0.55 * br + 0.45 * td, 0.0, 1.0).astype(np.float32)
            if "feat_u2s_buy_rate" in df.columns:
                return np.clip(df["feat_u2s_buy_rate"].fillna(0.0).to_numpy(dtype=np.float32), 0.0, 1.0)
            return np.clip(df["candidate_raw_score"].to_numpy(dtype=np.float32), 0.0, 1.0)

        if self.model_type == "ml_boosting":
            if not self.is_fitted_ or self.model_ is None:
                raise RuntimeError("Модель 'ml_boosting' не обучена. Сначала вызовите fit().")
            avail_cols = [c for c in self.feature_cols_ if c in df.columns]
            x_pred = df[avail_cols].fillna(0.0).to_numpy(dtype=np.float32)
            probs = self.model_.predict_proba(x_pred)[:, 1]
            if not self.include_exploration and "is_new_item" in df.columns:
                probs = np.where(df["is_new_item"].to_numpy() == 1, probs * 0.25, probs)
            return np.clip(probs, 0.0, 1.0).astype(np.float32)

        raise ValueError(f"Неизвестный тип модели: '{self.model_type}'.")

    def _apply_substitute_filter(self, df: pd.DataFrame) -> pd.Series:
        """
        Индивидуальный критерий разрешения субститутов и комплементов (Этап 5):
        Если в одной сессии несколько товаров имеют одинаковую семантическую сигнатуру
        (например, два бренда яиц С0) И низкую индивидуальную совместную встречаемость у пользователя
        (feat_u2s_category_cooccurrence < substitute_cooc_threshold), оставляем только лидера по pred_prob.
        Если товары семантически различны (свиной и говяжий фарш) или имеют высокую совместную покупаемость,
        сохраняем оба товара.
        """
        if "feat_sku_semantic_group" not in df.columns:
            return pd.Series(False, index=df.index)

        dup_in_sem_group = df.duplicated(subset=["session_id", "feat_sku_semantic_group"], keep="first")
        if "feat_u2s_category_cooccurrence" in df.columns:
            low_cooc = df["feat_u2s_category_cooccurrence"].fillna(0.0) < self.substitute_cooc_threshold
        else:
            low_cooc = pd.Series(True, index=df.index)

        return dup_in_sem_group & low_cooc

    def predict_and_size(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Ранжирует кандидатов, разрешает коллизии субститутов и определяет состав черновика (selected_for_draft).
        """
        validate_contract(features_df, "features_df", require_features=False)
        df = features_df.copy()
        df["pred_prob"] = self._predict_scores(df)

        df = df.sort_values(
            by=["session_id", "pred_prob", "sku"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

        if self.resolve_substitutes:
            is_redundant_sub = self._apply_substitute_filter(df)
            # Понижаем эффективную вероятность дубликата-субститута, чтобы он не попадал в черновик
            df["pred_prob"] = np.where(is_redundant_sub, df["pred_prob"] * 0.15, df["pred_prob"]).astype(np.float32)
            df = df.sort_values(
                by=["session_id", "pred_prob", "sku"],
                ascending=[True, False, True],
            ).reset_index(drop=True)

        df["rank"] = (df.groupby("session_id").cumcount() + 1).astype(np.int32)

        if self.sizing_strategy == "fixed_k":
            selected = (df["rank"] <= self.fixed_k) & (df["pred_prob"] > 0.0)
        elif self.sizing_strategy == "threshold":
            selected = (df["pred_prob"] >= self.prob_threshold) & (df["rank"] <= self.max_k)
        elif self.sizing_strategy == "dynamic_utility":
            if "feat_user_avg_cart_size" in df.columns:
                user_cap = np.clip(
                    np.round(df["feat_user_avg_cart_size"].fillna(self.fixed_k) * 1.15),
                    self.min_k,
                    self.max_k,
                )
            else:
                user_cap = self.max_k

            is_new = df["is_new_item"] == 1
            eff_threshold = np.where(
                is_new,
                self.exploration_draft_threshold if self.include_exploration else 0.99,
                self.utility_threshold,
            )
            selected = (df["pred_prob"] >= eff_threshold) & (df["rank"] <= user_cap)
            top_fallback = (df["rank"] <= self.min_k) & (df["pred_prob"] >= 0.20)
            selected = selected | top_fallback
        else:
            raise ValueError(f"Неизвестная стратегия размера черновика: '{self.sizing_strategy}'.")

        df["selected_for_draft"] = selected.astype(np.int8)

        output_cols = [
            "session_id",
            "user_client_id",
            "sku",
            "pred_prob",
            "rank",
            "is_new_item",
            "selected_for_draft",
        ]
        result = df[output_cols].copy()
        validate_contract(result, "ranked_predictions_df")
        return result

    def save(self, path: str | Path) -> None:
        """Сохраняет обученный бустинг на диск."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "CartRanker":
        """Загружает сериализованный бустинг с диска."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Ожидался объект CartRanker, получен {type(obj)}.")
        return obj


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame | None = None,
) -> dict[str, float]:
    """
    Векторизованный расчет продуктовых метрик качества черновика корзины,
    включая метрики Спринта 3 (доля дубликатов-субститутов и точность Exploration).
    """
    validate_contract(predictions_df, "ranked_predictions_df")
    validate_contract(actual_targets_df, "session_targets")

    all_sessions = predictions_df[["session_id", "user_client_id"]].drop_duplicates()
    if len(all_sessions) == 0:
        return {
            "acceptance_rate": 0.0,
            "rejection_rate": 0.0,
            "utility_size": 0.0,
            "recall": 0.0,
            "user_coverage": 0.0,
            "mean_draft_size": 0.0,
            "net_saved_actions": 0.0,
            "substitute_dup_rate": 0.0,
            "exploration_hit_rate": 0.0,
        }

    draft_df = (
        predictions_df[predictions_df["selected_for_draft"] == 1][
            ["session_id", "sku", "is_new_item"]
        ]
        .drop_duplicates(subset=["session_id", "sku"])
    )
    actual_df = (
        actual_targets_df[actual_targets_df["target"] == 1][["session_id", "sku"]]
        .drop_duplicates()
    )

    hits_df = draft_df.merge(actual_df, on=["session_id", "sku"], how="inner")

    draft_counts = draft_df.groupby("session_id").size().rename("draft_size")
    actual_counts = actual_df.groupby("session_id").size().rename("actual_size")
    hit_counts = hits_df.groupby("session_id").size().rename("hit_count")

    stats = (
        all_sessions[["session_id"]]
        .merge(draft_counts, on="session_id", how="left")
        .merge(actual_counts, on="session_id", how="left")
        .merge(hit_counts, on="session_id", how="left")
        .fillna(0.0)
    )
    stats["rejected_count"] = stats["draft_size"] - stats["hit_count"]
    stats["saved_actions"] = 3.0 * stats["hit_count"] - 1.0 * stats["rejected_count"]

    non_empty_drafts = stats[stats["draft_size"] > 0]
    if len(non_empty_drafts) > 0:
        session_precision = non_empty_drafts["hit_count"] / non_empty_drafts["draft_size"]
        acceptance_rate = float(session_precision.mean())
        rejection_rate = float(1.0 - acceptance_rate)
    else:
        acceptance_rate = 0.0
        rejection_rate = 0.0

    non_empty_actuals = stats[stats["actual_size"] > 0]
    if len(non_empty_actuals) > 0:
        session_recall = non_empty_actuals["hit_count"] / non_empty_actuals["actual_size"]
        recall = float(session_recall.mean())
    else:
        recall = 0.0

    # Расчет доли дубликатов-субститутов в черновике (если передана матрица признаков с семантическими группами)
    substitute_dup_rate = 0.0
    if features_df is not None and "feat_sku_semantic_group" in features_df.columns:
        sem_map = features_df[["session_id", "sku", "feat_sku_semantic_group"]].drop_duplicates(
            subset=["session_id", "sku"]
        )
        draft_sem = draft_df.merge(sem_map, on=["session_id", "sku"], how="left")
        if len(draft_sem) > 0:
            dups = draft_sem.duplicated(subset=["session_id", "feat_sku_semantic_group"], keep="first")
            substitute_dup_rate = float(dups.mean())

    # Точность угадывания новых товаров (Exploration Hit Rate)
    new_in_draft = draft_df[draft_df["is_new_item"] == 1]
    if len(new_in_draft) > 0:
        new_hits = new_in_draft.merge(actual_df, on=["session_id", "sku"], how="inner")
        exploration_hit_rate = float(len(new_hits) / len(new_in_draft))
    else:
        exploration_hit_rate = 0.0

    return {
        "acceptance_rate": round(acceptance_rate, 4),
        "rejection_rate": round(rejection_rate, 4),
        "utility_size": round(float(stats["hit_count"].mean()), 4),
        "recall": round(recall, 4),
        "user_coverage": round(float((stats["draft_size"] > 0).mean()), 4),
        "mean_draft_size": round(float(stats["draft_size"].mean()), 4),
        "net_saved_actions": round(float(stats["saved_actions"].mean()), 4),
        "substitute_dup_rate": round(substitute_dup_rate, 4),
        "exploration_hit_rate": round(exploration_hit_rate, 4),
    }


if __name__ == "__main__":
    train_df, test_df, test_targets = generate_synthetic_benchmark()
    configs = [
        ("Этап 1: Повтор прошлой корзины (K=6)", dict(model_type="last_cart", sizing_strategy="fixed_k", fixed_k=6)),
        ("Этап 2: Частотная Time-Decay (K=6)", dict(model_type="time_decay", sizing_strategy="fixed_k", fixed_k=6)),
        ("Этап 3: Бустинг на циклах (K=6)", dict(model_type="ml_boosting", sizing_strategy="fixed_k", fixed_k=6)),
        ("Этап 4: Бустинг + Динамический K", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility")),
        ("Этап 5: Бустинг + Фильтр субститутов", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True)),
        ("Этап 6: Бустинг + Exploration (Интерес)", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True, include_exploration=True)),
    ]
    for label, kw in configs:
        ranker = CartRanker(**kw).fit(train_df)
        preds = ranker.predict_and_size(test_df)
        m = evaluate_predictions(preds, test_targets, test_df)
        print(
            f"{label:<42} | Acc: {m['acceptance_rate']:.1%} | Rej: {m['rejection_rate']:.1%} "
            f"| DupSub: {m['substitute_dup_rate']:.1%} | Saved: +{m['net_saved_actions']:.2f}"
        )
