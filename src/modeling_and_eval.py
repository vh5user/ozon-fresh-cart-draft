"""
Модуль ранжирования кандидатов, выбора размера черновика корзины и стенд офлайн-валидации.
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


class CartRanker:
    """
    Реализует последовательность моделей ранжирования (model_type):
      1. 'last_cart'   — Этап 1: Наивный ретроспективный повтор последней корзины.
      2. 'time_decay'  — Этап 2: Частотная модель с экспоненциальным затуханием по времени.
      3. 'ml_boosting' — Этап 3: Градиентный бустинг на признаках циклов потребления.

    И правила определения размера черновика (sizing_strategy):
      - 'fixed_k'         — Фиксированный размер Top-K на каждую сессию.
      - 'threshold'       — Отсечение по фиксированному порогу вероятности prob_threshold.
      - 'dynamic_utility' — Динамический выбор размера черновика на основе ожидаемой полезности
                            и индивидуального исторического размера корзины пользователя.
    """

    def __init__(
        self,
        model_type: str = "ml_boosting",
        sizing_strategy: str = "dynamic_utility",
        fixed_k: int = 6,
        prob_threshold: float = 0.35,
        utility_threshold: float = 0.28,
        min_k: int = 1,
        max_k: int = 12,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.sizing_strategy = sizing_strategy
        self.fixed_k = fixed_k
        self.prob_threshold = prob_threshold
        self.utility_threshold = utility_threshold
        self.min_k = min_k
        self.max_k = max_k
        self.random_state = random_state

        self.feature_cols_: list[str] = []
        self.model_: Any = None
        self.is_fitted_: bool = False

    @staticmethod
    def _extract_feature_cols(df: pd.DataFrame) -> list[str]:
        return sorted([col for col in df.columns if col.startswith(FEATURE_PREFIXES)])

    def fit(
        self,
        train_features_df: pd.DataFrame,
        val_features_df: pd.DataFrame | None = None,
    ) -> "CartRanker":
        """Обучает выбранный этап модели ранжирования на матрице признаков от U2."""
        validate_contract(train_features_df, "features_df", require_features=False)
        if val_features_df is not None:
            validate_contract(val_features_df, "features_df", require_features=False)

        self.feature_cols_ = self._extract_feature_cols(train_features_df)

        if self.model_type == "ml_boosting":
            if "target" not in train_features_df.columns:
                raise ValueError("Для обучения 'ml_boosting' в train_features_df необходим столбец 'target'.")
            if not self.feature_cols_:
                raise ValueError("В train_features_df отсутствуют признаки с префиксами feat_*.")

            x_train = train_features_df[self.feature_cols_].fillna(0.0).to_numpy(dtype=np.float32)
            y_train = train_features_df["target"].to_numpy(dtype=np.int32)

            self.model_ = HistGradientBoostingClassifier(
                max_iter=120,
                learning_rate=0.06,
                max_depth=5,
                min_samples_leaf=20,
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
            x_pred = df[self.feature_cols_].fillna(0.0).to_numpy(dtype=np.float32)
            probs = self.model_.predict_proba(x_pred)[:, 1]
            return np.clip(probs, 0.0, 1.0).astype(np.float32)

        raise ValueError(f"Неизвестный тип модели: '{self.model_type}'.")

    def predict_and_size(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Вычисляет вероятности добавления кандидатов в корзину, ранжирует их внутри сессии
        и определяет состав черновика (selected_for_draft) согласно контракту п. 3.3.
        """
        validate_contract(features_df, "features_df", require_features=False)
        df = features_df.copy()
        df["pred_prob"] = self._predict_scores(df)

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
                    np.ceil(df["feat_user_avg_cart_size"].fillna(self.fixed_k) * 1.35),
                    self.min_k,
                    self.max_k,
                )
            else:
                user_cap = self.max_k
            selected = (df["pred_prob"] >= self.utility_threshold) & (df["rank"] <= user_cap)
            # Гарантируем минимум min_k товар для сохранения охвата при ненулевом скоре лидера
            top_fallback = (df["rank"] <= self.min_k) & (df["pred_prob"] >= 0.15)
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
        """Сериализует обученный ранжировщик на диск."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "CartRanker":
        """Загружает сериализованный ранжировщик с диска."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Ожидался объект CartRanker, получен {type(obj)}.")
        return obj


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    actual_targets_df: pd.DataFrame,
) -> dict[str, float]:
    """
    Векторизованный расчет продуктовых метрик качества черновика корзины:
      - acceptance_rate: доля востребованных товаров среди предложенных в черновике.
      - rejection_rate: доля лишних товаров в черновике (1 - acceptance_rate).
      - utility_size: среднее число угаданных товаров на сессию.
      - recall: доля товаров реальной корзины, закрытая черновиком.
      - user_coverage: доля сессий с непустым черновиком.
      - mean_draft_size: средний размер предложенного черновика.
      - net_saved_actions: среднее число сэкономленных действий (3 * угаданные - 1 * лишние).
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
        }

    draft_df = (
        predictions_df[predictions_df["selected_for_draft"] == 1][["session_id", "sku"]]
        .drop_duplicates()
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

    return {
        "acceptance_rate": round(acceptance_rate, 4),
        "rejection_rate": round(rejection_rate, 4),
        "utility_size": round(float(stats["hit_count"].mean()), 4),
        "recall": round(recall, 4),
        "user_coverage": round(float((stats["draft_size"] > 0).mean()), 4),
        "mean_draft_size": round(float(stats["draft_size"].mean()), 4),
        "net_saved_actions": round(float(stats["saved_actions"].mean()), 4),
    }


if __name__ == "__main__":
    train_df, test_df, test_targets = generate_synthetic_benchmark()
    for m_type, s_strat, label in [
        ("last_cart", "fixed_k", "Этап 1: Повтор прошлой корзины (K=6)"),
        ("time_decay", "fixed_k", "Этап 2: Частотная Time-Decay (K=6)"),
        ("ml_boosting", "fixed_k", "Этап 3: ML Бустинг на циклах (K=6)"),
        ("ml_boosting", "dynamic_utility", "Этап 4: ML Бустинг + Динамический размер"),
    ]:
        ranker = CartRanker(model_type=m_type, sizing_strategy=s_strat, fixed_k=6).fit(train_df)
        preds = ranker.predict_and_size(test_df)
        m = evaluate_predictions(preds, test_targets)
        print(
            f"{label:<44} | Acc: {m['acceptance_rate']:.2%} | Rej: {m['rejection_rate']:.2%} "
            f"| Utility: {m['utility_size']:.2f} | Recall: {m['recall']:.2%} | SavedClicks: {m['net_saved_actions']:.2f}"
        )
