"""
Модуль ранжирования кандидатов, разрешения субститутов, Exploration, Item-to-Item,
изотонической калибровки вероятностей, когортной адаптации порогов и офлайн-валидации.
Зона ответственности: U4 (п. 3.3 и п. 4 ARCHITECTURE.md).
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from src.contracts import CONTRACT_SCHEMAS, FEATURE_PREFIXES, generate_synthetic_benchmark, validate_contract
from src.explainer import HistoryBySession, visible_draft

_SESSION_KEY = ["session_id", "user_client_id"]
_FEATURE_SCHEMA_VERSION = 1  # У знакомых товаров feat_u2s_collab_score равен нулю.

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


def _collab_only(df: pd.DataFrame) -> np.ndarray:
    return df["source_collab"].eq(1).to_numpy() & df["source_search"].eq(0).to_numpy()


def _visit_counts(history_visits: pd.Series) -> np.ndarray:
    message = "В feat_user_history_visits нужны целые неотрицательные числа для каждого визита."
    dtype = history_visits.dtype
    numeric = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
    if not history_visits.empty and not numeric:
        raise ValueError(message)
    visits = history_visits.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(visits).all() or (visits < 0).any() or (visits != np.floor(visits)).any():
        raise ValueError(message)
    return visits


def assign_user_cohort(history_visits: pd.Series) -> pd.Series:
    """Разбивает пользователей на когорты активности: Cold (0-1), Warm (2-5), Heavy (6+)."""
    v = _visit_counts(history_visits)
    return pd.Series(
        np.where(v <= 1, "Cold (0–1)", np.where(v <= 5, "Warm (2–5)", "Heavy (6+)")),
        index=history_visits.index,
    )


class CartRanker:
    """
    Полная 8-этапная эволюция алгоритма формирования черновика корзины:
      1. last_cart (последняя непустая корзина, fixed_k=6)
      2. time_decay (динамический размер, как на стенде без весов)
      3. ml_boosting (fixed_k=6, циклы потребления)
      4. ml_boosting (dynamic_utility)
      5. + индивидуальный фильтр субститутов
      6. + Exploration (просмотры и поиск без покупки)
      7. + коллаборативный признак Item-to-Item (feat_u2s_collab_score)
      8. + изотоническая калибровка вероятностей и когортная адаптация порогов (Cold / Warm / Heavy)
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
        use_calibration: bool = False,
        use_cohort_thresholds: bool = False,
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
        self.use_calibration = use_calibration
        self.use_cohort_thresholds = use_cohort_thresholds
        self.min_k = min_k
        self.max_k = max_k
        self.random_state = random_state

        self.feature_cols_: list[str] = []
        self.model_: Any = None
        self.calibrator_: IsotonicRegression | None = None
        self.is_fitted_: bool = False

    @classmethod
    def time_decay(cls) -> "CartRanker":
        """Общая базовая модель для стенда без весов и второго этапа оценки."""
        return cls(model_type="time_decay", sizing_strategy="dynamic_utility")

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
        self.calibrator_ = None

        if self.model_type == "ml_boosting":
            if "target" not in train_features_df.columns:
                raise ValueError("Для обучения 'ml_boosting' необходим столбец 'target'.")
            if not self.feature_cols_:
                raise ValueError("Отсутствуют признаки feat_* для обучения.")

            fit_df = train_features_df
            cal_df = val_features_df
            # Номер сессии может повторяться у разных пользователей. Для калибровки берем 20% целых визитов.
            if self.use_calibration and cal_df is None:
                visits = train_features_df.groupby(_SESSION_KEY, sort=True, observed=True, dropna=False)
                if visits.ngroups >= 10:
                    mask_val = visits.ngroup() >= int(visits.ngroups * 0.8)
                    fit_df = train_features_df.loc[~mask_val]
                    cal_df = train_features_df.loc[mask_val]

            x_train = self._build_feature_matrix(fit_df)
            y_train = fit_df["target"].to_numpy(dtype=np.int32)
            self.model_ = HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.06,
                max_depth=5,
                min_samples_leaf=18,
                random_state=self.random_state,
            )
            self.model_.fit(x_train, y_train)
            self.is_fitted_ = True

            if self.use_calibration and cal_df is not None and "target" in cal_df.columns and len(cal_df) >= 20:
                raw_val = self._predict_raw_scores(cal_df, apply_calibrator=False)
                y_val = cal_df["target"].to_numpy(dtype=np.int32)
                if len(np.unique(y_val)) == 2:
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    iso.fit(raw_val, y_val)
                    self.calibrator_ = iso
            self.feature_schema_version_ = _FEATURE_SCHEMA_VERSION
        else:
            self.is_fitted_ = True

        return self

    def _predict_raw_scores(self, df: pd.DataFrame, apply_calibrator: bool = True) -> np.ndarray:
        if self.model_type == "last_cart":
            if "feat_u2s_last_cart" not in df:
                raise ValueError("Для повтора корзины нужен feat_u2s_last_cart.")
            # Частота задает порядок только внутри последней непустой корзины.
            base = df["feat_u2s_last_cart"].eq(1).fillna(False).to_numpy(dtype=np.float32)
            tie = df.get("feat_u2s_buy_rate", pd.Series(0.0, index=df.index)).fillna(0.0).clip(0, 1)
            return base * (0.75 + 0.24 * tie.to_numpy(dtype=np.float32))

        if self.model_type == "time_decay":
            if "feat_u2s_time_decay" in df.columns and "feat_u2s_buy_rate" in df.columns:
                td = df["feat_u2s_time_decay"].fillna(0.0).to_numpy(dtype=np.float32)
                br = df["feat_u2s_buy_rate"].fillna(0.0).to_numpy(dtype=np.float32)
                # Относительный вес истории не меняется при переносе даты визита.
                # Считаем полные дни. К середине обычного интервала вес восстанавливается.
                if {"feat_cycle_days_since_last", "feat_cycle_avg_interval"}.issubset(df.columns):
                    days = pd.Series(np.floor(df["feat_cycle_days_since_last"]), index=df.index)
                    interval = df["feat_cycle_avg_interval"]
                    readiness = (2 * days / interval.where(interval > 0)).clip(0, 1).fillna(1)
                    td = td * readiness.to_numpy(dtype=np.float32)
                return np.clip(0.55 * br + 0.45 * td, 0.0, 1.0).astype(np.float32)
            return np.clip(df["candidate_raw_score"].to_numpy(dtype=np.float32), 0.0, 1.0)

        if self.model_type == "ml_boosting":
            if not self.is_fitted_ or self.model_ is None:
                raise RuntimeError("Модель не обучена. Сначала вызовите fit().")
            if df.empty:
                return np.empty(0, dtype=np.float32)
            probs = self.model_.predict_proba(self._build_feature_matrix(df))[:, 1]
            if apply_calibrator and self.calibrator_ is not None:
                probs = self.calibrator_.predict(probs)
            return probs

        raise ValueError(f"Неизвестный тип модели: '{self.model_type}'.")

    def _apply_new_item_penalty(self, df: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
        if self.model_type != "ml_boosting" or df.empty:
            return probs
        is_new = df["is_new_item"].to_numpy() == 1
        if not self.include_exploration and not self.include_collab:
            probs = np.where(is_new, probs * 0.20, probs)
        elif self.include_exploration and not self.include_collab:
            probs = np.where(is_new & _collab_only(df), probs * 0.22, probs)
        return np.clip(probs, 0.0, 1.0).astype(np.float32)

    def _apply_substitute_filter(self, df: pd.DataFrame) -> pd.Series:
        if "feat_sku_semantic_group" not in df.columns:
            return pd.Series(False, index=df.index)
        dup_in_sem = df.duplicated(subset=[*_SESSION_KEY, "feat_sku_semantic_group"], keep="first")
        if "feat_u2s_category_cooccurrence" in df.columns:
            low_cooc = df["feat_u2s_category_cooccurrence"].fillna(0.0) < self.substitute_cooc_threshold
        else:
            low_cooc = pd.Series(True, index=df.index)
        return dup_in_sem & low_cooc

    def predict_and_size(
        self,
        features_df: pd.DataFrame,
        apply_calibrator: bool = True,
        *,
        include_model_prob: bool = False,
    ) -> pd.DataFrame:
        """По запросу сохраняет model_prob после калибровки, до штрафов за новизну и замену."""
        validate_contract(features_df, "features_df", require_features=False)
        df = features_df.copy()
        model_prob = self._predict_raw_scores(df, apply_calibrator=apply_calibrator)
        df["pred_prob"] = self._apply_new_item_penalty(df, model_prob)
        columns = CONTRACT_SCHEMAS["ranked_predictions_df"].copy()
        if include_model_prob:
            df["model_prob"] = model_prob
            columns.append("model_prob")
        df = df.sort_values(["session_id", "pred_prob", "sku"], ascending=[True, False, True]).reset_index(drop=True)

        if self.resolve_substitutes:
            red_sub = self._apply_substitute_filter(df)
            df["pred_prob"] = np.where(red_sub, df["pred_prob"] * 0.12, df["pred_prob"]).astype(np.float32)
            df = df.sort_values(["session_id", "pred_prob", "sku"], ascending=[True, False, True]).reset_index(drop=True)

        df["rank"] = (df.groupby(_SESSION_KEY).cumcount() + 1).astype(np.int32)

        if self.sizing_strategy == "fixed_k":
            selected = (df["rank"] <= self.fixed_k) & (df["pred_prob"] > 0.0)
        elif self.sizing_strategy == "threshold":
            selected = (df["pred_prob"] >= self.prob_threshold) & (df["rank"] <= self.max_k)
        elif self.sizing_strategy == "dynamic_utility":
            avg_sz = df["feat_user_avg_cart_size"].fillna(self.fixed_k) if "feat_user_avg_cart_size" in df.columns else pd.Series(self.fixed_k, index=df.index)
            if self.use_cohort_thresholds:
                if "feat_user_history_visits" not in df:
                    raise ValueError("Для когортных порогов нужен feat_user_history_visits.")
                visits = _visit_counts(df["feat_user_history_visits"])
                habit_thr = np.where(visits <= 1, 0.40, np.where(visits <= 5, 0.34, 0.30))
                cap_mult = np.where(visits <= 1, 1.0, np.where(visits <= 5, 1.15, 1.30))
                user_cap = np.clip(np.round(avg_sz.to_numpy() * cap_mult), self.min_k, self.max_k)
                user_cap = np.where(visits <= 1, np.minimum(user_cap, 3), user_cap)
            else:
                habit_thr = self.utility_threshold
                user_cap = np.clip(np.round(avg_sz.to_numpy() * 1.15), self.min_k, self.max_k)

            is_new = df["is_new_item"] == 1
            new_thr = np.where(_collab_only(df), self.collab_draft_threshold if self.include_collab else 0.99, self.exploration_draft_threshold if self.include_exploration else 0.99)
            eff_thr = np.where(is_new, new_thr, habit_thr)
            selected = ((df["pred_prob"] >= eff_thr) & (df["rank"] <= user_cap)) | ((df["rank"] <= self.min_k) & (df["pred_prob"] >= 0.25))
        else:
            raise ValueError(f"Неизвестная стратегия размера: '{self.sizing_strategy}'.")

        if self.model_type == "last_cart":
            selected &= df["feat_u2s_last_cart"].eq(1).fillna(False)
        df["selected_for_draft"] = selected.astype(np.int8)
        result = df[columns].copy()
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
        version = getattr(obj, "feature_schema_version_", None)
        if obj.model_type == "ml_boosting" and version != _FEATURE_SCHEMA_VERSION:
            warnings.warn(
                "У весов ml_boosting нет актуальной версии схемы признаков. "
                "Переобучите модель на данных из нового FeatureStore.",
                stacklevel=2,
            )
        return obj


def _check_session_coverage(registry: pd.DataFrame, *inputs: pd.DataFrame | None) -> None:
    """Проверяет реестр до того, как разбиение по когортам может скрыть пропущенные визиты."""
    if not set(_SESSION_KEY).issubset(registry.columns) or registry[_SESSION_KEY].isna().any().any():
        raise ValueError("Для каждого визита в sessions_df нужны session_id и user_client_id.")
    registered = pd.MultiIndex.from_frame(registry[_SESSION_KEY].drop_duplicates())
    for frame in inputs:
        if frame is None or frame is registry:
            continue
        observed = pd.MultiIndex.from_frame(frame[_SESSION_KEY].drop_duplicates())
        if not observed.isin(registered).all():
            raise ValueError("Передайте полный реестр sessions_df для всех визитов из прогнозов, целей и признаков.")


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame | None = None,
    *,
    sessions_df: pd.DataFrame | None = None,
    sku_catalog_df: pd.DataFrame | None = None,
    history_by_session: HistoryBySession | None = None,
) -> dict[str, float]:
    """Оценивает видимый черновик. Реестр учитывает и визиты без кандидатов и покупок."""
    validate_contract(predictions_df, "ranked_predictions_df")
    validate_contract(actual_targets_df, "session_targets")

    if sessions_df is None:
        inputs = [predictions_df, actual_targets_df]
        if features_df is not None:
            inputs.append(features_df)
        sessions_df = pd.concat([frame[_SESSION_KEY] for frame in inputs], ignore_index=True)
    else:
        _check_session_coverage(sessions_df, predictions_df, actual_targets_df, features_df)
    all_sessions = sessions_df[_SESSION_KEY].drop_duplicates()
    draft = visible_draft(predictions_df, features_df, sku_catalog_df=sku_catalog_df,
                          history_by_session=history_by_session)
    return _draft_metrics(draft, actual_targets_df, features_df, all_sessions)


def _draft_metrics(
    draft_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame | None,
    all_sessions: pd.DataFrame,
) -> dict[str, float]:
    if len(all_sessions) == 0:
        return {
            "acceptance_rate": 0.0, "rejection_rate": 0.0, "utility_size": 0.0,
            "recall": 0.0, "user_coverage": 0.0, "mean_draft_size": 0.0,
            "net_saved_actions": 0.0, "substitute_dup_rate": 0.0, "exploration_hit_rate": 0.0,
        }

    draft_df = draft_df[[*_SESSION_KEY, "sku", "is_new_item"]]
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
    if features_df is not None and {"sku", "feat_sku_semantic_group"}.issubset(features_df):
        sem_map = features_df[["session_id", "user_client_id", "sku", "feat_sku_semantic_group"]].drop_duplicates(["session_id", "user_client_id", "sku"])
        draft_sem = draft_df.merge(sem_map, on=["session_id", "user_client_id", "sku"], how="left")
        if len(draft_sem) > 0:
            sub_dup_rate = float(draft_sem.duplicated(subset=["session_id", "user_client_id", "feat_sku_semantic_group"], keep="first").mean())

    new_in_draft = draft_df[draft_df["is_new_item"] == 1]
    exp_hit = float(len(new_in_draft.merge(actual_df, on=["session_id", "user_client_id", "sku"], how="inner")) / len(new_in_draft)) if len(new_in_draft) > 0 else 0.0

    return {
        "acceptance_rate": round(acc, 4),
        "rejection_rate": round(1.0 - acc, 4) if len(non_empty) else 0.0,
        "utility_size": round(float(stats["hit_count"].mean()), 4),
        "recall": round(rec, 4),
        "user_coverage": round(float((stats["draft_size"] > 0).mean()), 4),
        "mean_draft_size": round(float(stats["draft_size"].mean()), 4),
        "net_saved_actions": round(float(stats["saved_actions"].mean()), 4),
        "substitute_dup_rate": round(sub_dup_rate, 4),
        "exploration_hit_rate": round(exp_hit, 4),
    }


def evaluate_by_cohort(
    predictions_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    sessions_df: pd.DataFrame | None = None,
    sku_catalog_df: pd.DataFrame | None = None,
    history_by_session: HistoryBySession | None = None,
) -> pd.DataFrame:
    """Без sessions_df признаки должны содержать число прошлых визитов для каждой сессии."""
    registry = features_df if sessions_df is None else sessions_df
    _check_session_coverage(registry, predictions_df, actual_targets_df, features_df)
    if "feat_user_history_visits" not in registry:
        raise ValueError("Для оценки когорт передайте sessions_df с feat_user_history_visits для каждого визита.")
    sess_visits = registry[[*_SESSION_KEY, "feat_user_history_visits"]].drop_duplicates().copy()
    if sess_visits.duplicated(_SESSION_KEY).any():
        raise ValueError("В sessions_df ожидается одно значение feat_user_history_visits для каждой сессии.")
    sess_visits["cohort"] = assign_user_cohort(sess_visits["feat_user_history_visits"])
    rows = []
    for cohort_name in ["Cold (0–1)", "Warm (2–5)", "Heavy (6+)"]:
        c_keys = sess_visits[sess_visits["cohort"] == cohort_name][["session_id", "user_client_id"]]
        if len(c_keys) == 0:
            continue
        p_sub = predictions_df.merge(c_keys, on=["session_id", "user_client_id"], how="inner")
        t_sub = actual_targets_df.merge(c_keys, on=["session_id", "user_client_id"], how="inner")
        f_sub = features_df.merge(c_keys, on=["session_id", "user_client_id"], how="inner")
        m = evaluate_predictions(p_sub, t_sub, f_sub, sessions_df=c_keys, sku_catalog_df=sku_catalog_df,
                                 history_by_session=history_by_session)
        rows.append({"cohort": cohort_name, "sessions": int(len(c_keys)), **m})
    return pd.DataFrame(rows)


def compute_calibration_stats(
    predictions_df: pd.DataFrame,
    features_df: pd.DataFrame,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Использует вероятности до штрафов за новизну и замену, если они сохранены при прогнозе."""
    probability = "model_prob" if "model_prob" in predictions_df else "pred_prob"
    joined = predictions_df[["session_id", "user_client_id", "sku", probability]].merge(
        features_df[["session_id", "user_client_id", "sku", "target"]],
        on=["session_id", "user_client_id", "sku"],
        how="inner",
    )
    y_true = joined["target"].to_numpy(dtype=np.int32)
    y_prob = np.clip(joined[probability].to_numpy(dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y_true, y_prob))
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return {
        "brier": round(brier, 5),
        "prob_true": prob_true.tolist(),
        "prob_pred": prob_pred.tolist(),
    }


def evaluate_unviewed(
    predictions_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    sku_catalog_df: pd.DataFrame | None = None,
    history_by_session: HistoryBySession | None = None,
) -> dict[str, float]:
    """Для всех покупок и предложений нужна история до визита, включая покупки вне топ-K."""
    validate_contract(predictions_df, "ranked_predictions_df")
    validate_contract(actual_targets_df, "session_targets")
    draft = visible_draft(predictions_df, features_df, sku_catalog_df=sku_catalog_df,
                          history_by_session=history_by_session)
    return _unviewed_metrics(draft, actual_targets_df, features_df)


def _unviewed_metrics(
    draft: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
    features_df: pd.DataFrame,
) -> dict[str, float]:
    keys = [*_SESSION_KEY, "sku"]
    signals = ["is_new_item", "feat_u2s_view_count", "feat_u2s_search_hits"]
    if not set(keys + signals).issubset(features_df.columns):
        raise ValueError(f"В features_df нужны столбцы {keys + signals}.")

    purchases = actual_targets_df.loc[actual_targets_df["target"].eq(1)]
    required = pd.concat([draft[keys], purchases[keys]], ignore_index=True).drop_duplicates()
    history = required.merge(features_df[keys + signals].drop_duplicates(), on=keys, how="left")
    if history.duplicated(keys).any() or history[signals].isna().any().any():
        raise ValueError("В features_df нужна полная и однозначная история для каждого купленного и предложенного товара.")

    unviewed_new_items = history.loc[
        history["is_new_item"].eq(1)
        & history["feat_u2s_view_count"].eq(0)
        & history["feat_u2s_search_hits"].eq(0),
        keys,
    ]
    predictions = draft.merge(unviewed_new_items, on=keys).assign(is_new_item=1)
    targets = purchases.merge(unviewed_new_items, on=keys)
    metrics = evaluate_predictions(predictions, targets)
    return {
        "unviewed_hit_rate": metrics["exploration_hit_rate"],
        "unviewed_recall": metrics["recall"],
    }


def run_benchmark() -> pd.DataFrame:
    """Сравнивает восемь этапов на одних и тех же синтетических визитах.

    Генератор выбирает покупки только из синтетических кандидатов. Связь между
    товарами влияет на вероятность покупки уже при генерации целевых меток.
    По этим результатам нельзя судить об эффекте для реальных пользователей.
    """
    train_df, test_df, test_targets = generate_synthetic_benchmark(640, 300, seed=42)
    uniq_s = sorted(train_df["session_id"].unique())
    cut = int(len(uniq_s) * 0.75)
    tr_split = train_df[train_df["session_id"].isin(set(uniq_s[:cut]))]
    va_split = train_df[train_df["session_id"].isin(set(uniq_s[cut:]))]
    visits = test_df[_SESSION_KEY].drop_duplicates()
    keys = [*_SESSION_KEY, "sku"]
    rows = []
    for stage in range(1, 9):
        if stage == 1:
            ranker = CartRanker(model_type="last_cart", sizing_strategy="fixed_k")
        elif stage == 2:
            ranker = CartRanker.time_decay()
        else:
            ranker = CartRanker(
                sizing_strategy="fixed_k" if stage == 3 else "dynamic_utility",
                resolve_substitutes=stage >= 5,
                include_exploration=stage >= 6,
                include_collab=stage >= 7,
                use_calibration=stage == 8,
                use_cohort_thresholds=stage == 8,
            ).fit(tr_split, va_split)
        preds = ranker.predict_and_size(test_df, include_model_prob=True)
        _check_session_coverage(visits, preds, test_targets)
        draft = visible_draft(preds, test_df)
        metrics = _draft_metrics(draft, test_targets, test_df, visits)
        hits = len(draft[keys].merge(test_targets, on=keys))
        rows.append({
            "stage": stage, **metrics,
            "missed": len(test_targets) - hits, "extra": len(draft) - hits,
            **_unviewed_metrics(draft, test_targets, test_df),
            "brier": compute_calibration_stats(preds, test_df)["brier"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run_benchmark().to_string(index=False))
