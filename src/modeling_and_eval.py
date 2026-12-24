"""
Модуль ранжирования кандидатов, разрешения субститутов, Exploration, Item-to-Item и офлайн-валидации.
Зона ответственности: U4 (п. 3.3 и п. 4 ARCHITECTURE.md).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.contracts import FEATURE_PREFIXES, validate_contract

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

_EXPLORATION_ONLY_FEATURES: tuple[str, ...] = (
    "feat_u2s_view_count",
    "feat_u2s_search_hits",
    "feat_u2s_days_since_view",
)


class CartRanker:
    """
    Реализует этапы 1-7 алгоритма формирования черновика корзины (включая Item-to-Item):
      1. last_cart (fixed_k=6)
      2. time_decay (fixed_k=6)
      3. ml_boosting (fixed_k=6, циклы потребления)
      4. ml_boosting (dynamic_utility)
      5. + индивидуальный фильтр субститутов
      6. + Exploration (сигналы просмотров и поиска)
      7. + коллаборативный признак Item-to-Item (feat_u2s_collab_score)
    """

    def __init__(
        self,
        model_type: str = "ml_boosting",
        sizing_strategy: str = "dynamic_utility",
        fixed_k: int = 6,
        prob_threshold: float = 0.35,
        utility_threshold: float = 0.34,
        exploration_draft_threshold: float = 0.52,
        collab_draft_threshold: float = 0.46,
        resolve_substitutes: bool = False,
        substitute_cooc_threshold: float = 0.15,
        include_exploration: bool = False,
        include_collab: bool = False,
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
        self.collab_draft_threshold = collab_draft_threshold
        self.resolve_substitutes = resolve_substitutes
        self.substitute_cooc_threshold = substitute_cooc_threshold
        self.include_exploration = include_exploration
        self.include_collab = include_collab
        self.min_k = min_k
        self.max_k = max_k
        self.random_state = random_state

        self.feature_cols_: list[str] = []
        self.model_: Any = None
        self.is_fitted_: bool = False

    def _select_feature_cols(self, df: pd.DataFrame) -> list[str]:
        all_feats = [col for col in df.columns if col.startswith(FEATURE_PREFIXES)]
        excluded = {"feat_sku_category_id", "feat_sku_semantic_group", "feat_u2s_category_cooccurrence"}
        if not self.include_exploration and not self.include_collab:
            base = [col for col in all_feats if col in _BASE_CYCLE_FEATURES]
            if base:
                return sorted(base)
        if not self.include_collab:
            excluded.add("feat_u2s_collab_score")
        if not self.include_exploration:
            excluded.update(_EXPLORATION_ONLY_FEATURES)
        return sorted([col for col in all_feats if col not in excluded])

    def _build_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Безопасная сборка матрицы признаков: отсутствующие опциональные столбцы заполняются 0.0."""
        x_frame = pd.DataFrame(index=df.index)
        for col in self.feature_cols_:
            if col in df.columns:
                x_frame[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            else:
                x_frame[col] = 0.0
        return x_frame.to_numpy(dtype=np.float32)

    def fit(
        self,
        train_features_df: pd.DataFrame,
        val_features_df: pd.DataFrame | None = None,
    ) -> "CartRanker":
        validate_contract(train_features_df, "features_df", require_features=False)
        if val_features_df is not None:
            validate_contract(val_features_df, "features_df", require_features=False)

        self.feature_cols_ = self._select_feature_cols(train_features_df)

        if self.model_type == "ml_boosting":
            if "target" not in train_features_df.columns:
                raise ValueError("Для обучения 'ml_boosting' необходим столбец 'target'.")
            if not self.feature_cols_:
                raise ValueError("Отсутствуют признаки feat_* для обучения.")

            x_train = self._build_feature_matrix(train_features_df)
            y_train = train_features_df["target"].to_numpy(dtype=np.int32)
            self.model_ = HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.06,
                max_depth=5,
                min_samples_leaf=18,
                random_state=self.random_state,
            )
            self.model_.fit(x_train, y_train)

        self.is_fitted_ = True
        return self

    def _predict_raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_type == "last_cart":
            if "feat_u2s_last_cart" in df.columns:
                base = df["feat_u2s_last_cart"].fillna(0).to_numpy(dtype=np.float32)
                tie = df.get("feat_u2s_buy_rate", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy()
                return np.clip(0.75 * base + 0.24 * tie, 0.0, 1.0).astype(np.float32)
            return np.clip(df["candidate_raw_score"].to_numpy(dtype=np.float32), 0.0, 1.0)

        if self.model_type == "time_decay":
            if "feat_u2s_time_decay" in df.columns and "feat_u2s_buy_rate" in df.columns:
                td = df["feat_u2s_time_decay"].fillna(0.0).to_numpy(dtype=np.float32)
                br = df["feat_u2s_buy_rate"].fillna(0.0).to_numpy(dtype=np.float32)
                return np.clip(0.55 * br + 0.45 * td, 0.0, 1.0).astype(np.float32)
            return np.clip(df["candidate_raw_score"].to_numpy(dtype=np.float32), 0.0, 1.0)

        if self.model_type == "ml_boosting":
            if not self.is_fitted_ or self.model_ is None:
                raise RuntimeError("Модель не обучена. Сначала вызовите fit().")
            probs = self.model_.predict_proba(self._build_feature_matrix(df))[:, 1]
            is_new = df["is_new_item"].to_numpy() == 1 if "is_new_item" in df.columns else np.zeros(len(df), dtype=bool)
            if not self.include_exploration and not self.include_collab:
                probs = np.where(is_new, probs * 0.20, probs)
            elif self.include_exploration and not self.include_collab:
                has_collab_only = (
                    (df["source_collab"].to_numpy() == 1) & (df["source_search"].to_numpy() == 0)
                    if ("source_collab" in df.columns and "source_search" in df.columns)
                    else np.zeros(len(df), dtype=bool)
                )
                probs = np.where(is_new & has_collab_only, probs * 0.22, probs)
            return np.clip(probs, 0.0, 1.0).astype(np.float32)

        raise ValueError(f"Неизвестный тип модели: '{self.model_type}'.")

    def _apply_substitute_filter(self, df: pd.DataFrame) -> pd.Series:
        if "feat_sku_semantic_group" not in df.columns:
            return pd.Series(False, index=df.index)
        dup_in_sem = df.duplicated(subset=["session_id", "feat_sku_semantic_group"], keep="first")
        if "feat_u2s_category_cooccurrence" in df.columns:
            low_cooc = df["feat_u2s_category_cooccurrence"].fillna(0.0) < self.substitute_cooc_threshold
        else:
            low_cooc = pd.Series(True, index=df.index)
        return dup_in_sem & low_cooc

    def predict_and_size(self, features_df: pd.DataFrame) -> pd.DataFrame:
        validate_contract(features_df, "features_df", require_features=False)
        df = features_df.copy()
        df["pred_prob"] = self._predict_raw_scores(df)
        df = df.sort_values(["session_id", "pred_prob", "sku"], ascending=[True, False, True]).reset_index(drop=True)

        if self.resolve_substitutes:
            red_sub = self._apply_substitute_filter(df)
            df["pred_prob"] = np.where(red_sub, df["pred_prob"] * 0.12, df["pred_prob"]).astype(np.float32)
            df = df.sort_values(["session_id", "pred_prob", "sku"], ascending=[True, False, True]).reset_index(drop=True)

        df["rank"] = (df.groupby("session_id").cumcount() + 1).astype(np.int32)

        if self.sizing_strategy == "fixed_k":
            selected = (df["rank"] <= self.fixed_k) & (df["pred_prob"] > 0.0)
        elif self.sizing_strategy == "threshold":
            selected = (df["pred_prob"] >= self.prob_threshold) & (df["rank"] <= self.max_k)
        elif self.sizing_strategy == "dynamic_utility":
            user_cap = (
                np.clip(np.round(df["feat_user_avg_cart_size"].fillna(self.fixed_k) * 1.15), self.min_k, self.max_k)
                if "feat_user_avg_cart_size" in df.columns
                else self.max_k
            )
            is_new = df["is_new_item"] == 1
            is_collab = (df["source_collab"] == 1) & (df["source_search"] == 0) if ("source_collab" in df.columns and "source_search" in df.columns) else pd.Series(False, index=df.index)
            new_thr = np.where(is_collab, self.collab_draft_threshold if self.include_collab else 0.99, self.exploration_draft_threshold if self.include_exploration else 0.99)
            eff_thr = np.where(is_new, new_thr, self.utility_threshold)
            selected = ((df["pred_prob"] >= eff_thr) & (df["rank"] <= user_cap)) | ((df["rank"] <= self.min_k) & (df["pred_prob"] >= 0.20))
        else:
            raise ValueError(f"Неизвестная стратегия размера: '{self.sizing_strategy}'.")

        df["selected_for_draft"] = selected.astype(np.int8)
        result = df[["session_id", "user_client_id", "sku", "pred_prob", "rank", "is_new_item", "selected_for_draft"]].copy()
        validate_contract(result, "ranked_predictions_df")
        return result

    def save(self, path: str | Path) -> None:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "CartRanker":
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
    """Векторизованный расчёт продуктовых метрик черновика корзины."""
    validate_contract(predictions_df, "ranked_predictions_df")
    validate_contract(actual_targets_df, "session_targets")

    all_sessions = predictions_df[["session_id", "user_client_id"]].drop_duplicates()
    if len(all_sessions) == 0:
        return {
            "acceptance_rate": 0.0, "rejection_rate": 0.0, "utility_size": 0.0,
            "recall": 0.0, "user_coverage": 0.0, "mean_draft_size": 0.0,
            "net_saved_actions": 0.0, "substitute_dup_rate": 0.0, "exploration_hit_rate": 0.0,
        }

    draft_df = predictions_df[predictions_df["selected_for_draft"] == 1][["session_id", "user_client_id", "sku", "is_new_item"]].drop_duplicates(["session_id", "user_client_id", "sku"])
    actual_df = actual_targets_df[actual_targets_df["target"] == 1][["session_id", "user_client_id", "sku"]].drop_duplicates()
    hits_df = draft_df.merge(actual_df, on=["session_id", "user_client_id", "sku"], how="inner")

    draft_counts = draft_df.groupby(["session_id", "user_client_id"]).size().rename("draft_size")
    actual_counts = actual_df.groupby(["session_id", "user_client_id"]).size().rename("actual_size")
    hit_counts = hits_df.groupby(["session_id", "user_client_id"]).size().rename("hit_count")

    stats = (
        all_sessions
        .merge(draft_counts, on=["session_id", "user_client_id"], how="left")
        .merge(actual_counts, on=["session_id", "user_client_id"], how="left")
        .merge(hit_counts, on=["session_id", "user_client_id"], how="left")
        .fillna(0.0)
    )
    stats["rejected_count"] = stats["draft_size"] - stats["hit_count"]
    stats["saved_actions"] = 3.0 * stats["hit_count"] - 1.0 * stats["rejected_count"]

    non_empty = stats[stats["draft_size"] > 0]
    acc = float((non_empty["hit_count"] / non_empty["draft_size"]).mean()) if len(non_empty) > 0 else 0.0
    non_empty_act = stats[stats["actual_size"] > 0]
    rec = float((non_empty_act["hit_count"] / non_empty_act["actual_size"]).mean()) if len(non_empty_act) > 0 else 0.0

    sub_dup_rate = 0.0
    if features_df is not None and "feat_sku_semantic_group" in features_df.columns:
        sem_map = features_df[["session_id", "user_client_id", "sku", "feat_sku_semantic_group"]].drop_duplicates(["session_id", "user_client_id", "sku"])
        draft_sem = draft_df.merge(sem_map, on=["session_id", "user_client_id", "sku"], how="left")
        if len(draft_sem) > 0:
            sub_dup_rate = float(draft_sem.duplicated(subset=["session_id", "user_client_id", "feat_sku_semantic_group"], keep="first").mean())

    new_in_draft = draft_df[draft_df["is_new_item"] == 1]
    exp_hit = float(len(new_in_draft.merge(actual_df, on=["session_id", "user_client_id", "sku"], how="inner")) / len(new_in_draft)) if len(new_in_draft) > 0 else 0.0

    return {
        "acceptance_rate": round(acc, 4),
        "rejection_rate": round(1.0 - acc, 4),
        "utility_size": round(float(stats["hit_count"].mean()), 4),
        "recall": round(rec, 4),
        "user_coverage": round(float((stats["draft_size"] > 0).mean()), 4),
        "mean_draft_size": round(float(stats["draft_size"].mean()), 4),
        "net_saved_actions": round(float(stats["saved_actions"].mean()), 4),
        "substitute_dup_rate": round(sub_dup_rate, 4),
        "exploration_hit_rate": round(exp_hit, 4),
    }
