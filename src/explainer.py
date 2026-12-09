"""Формирует черновик корзины и объясняет рекомендации."""

from __future__ import annotations

from collections.abc import Hashable
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from src.contracts import validate_contract


_CANDIDATE_KEY = ["session_id", "user_client_id", "sku"]
_METADATA = ["sku_name", "category"]
_REASON_TEXT = {
    "search": "Подходит к вашему запросу.",
    "cycle": "Похоже, пора пополнить запас.",
    "habit": "Товар из вашей истории.",
    "popular": "Этот товар часто добавляют в корзину.",
}


def _validate_predictions(predictions: pd.DataFrame) -> None:
    """Проверяет вероятность до сравнения с границами общего контракта."""
    if isinstance(predictions, pd.DataFrame) and not predictions.empty and "pred_prob" in predictions:
        probabilities = predictions["pred_prob"]
        is_number = is_float_dtype(probabilities) or is_integer_dtype(probabilities)
        if not is_number or not np.isfinite(probabilities.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("pred_prob должен содержать конечные числа.")
    validate_contract(predictions, "ranked_predictions_df")


def _reason_tag(row: dict[Hashable, Any]) -> str:
    """Выбирает первый доступный сигнал в порядке приоритета."""
    maturity = row.get("feat_cycle_maturity")
    tag = "model_score"
    if row["source_search"] == 1:
        tag = "search"
    elif isinstance(maturity, Real) and 0.8 <= float(maturity) <= 1.55:
        tag = "cycle"
    elif row.get("feat_u2s_last_cart") == 1 or row["source_habit"] == 1:
        tag = "habit"
    elif row["source_cold"] == 1:
        tag = "popular"

    return tag


class CartExplainer:
    """Готовит карточки для выдачи по одному визиту пользователя."""

    def format_cart_output(
        self,
        ranked_predictions_df: pd.DataFrame,
        features_df: pd.DataFrame,
        sku_catalog_df: pd.DataFrame,
    ) -> dict[str, list[dict[str, str | int | float]]]:
        """Дополняет прогнозы данными о товарах и причинами рекомендаций."""
        _validate_predictions(ranked_predictions_df)
        validate_contract(features_df, "features_df")
        validate_contract(sku_catalog_df, "sku_catalog_clean")

        result: dict[str, list[dict[str, str | int | float]]] = {"draft": [], "explore": []}
        if ranked_predictions_df.empty:

            return result

        session_key = ranked_predictions_df[_CANDIDATE_KEY[:2]]
        if len(session_key.drop_duplicates()) != 1 or session_key.isna().any(axis=None):
            raise ValueError("Ожидается выдача для одной сессии одного пользователя.")
        for frame in (ranked_predictions_df, features_df, sku_catalog_df):
            sku = frame["sku"]
            if not sku.empty and (not is_integer_dtype(sku) or sku.hasnans):
                raise ValueError("sku должен содержать целые числа без пропусков.")

        ranked = ranked_predictions_df[
            [*_CANDIDATE_KEY, "pred_prob", "rank", "selected_for_draft"]
        ].reset_index(drop=True)
        optional_signals = [
            name for name in ("feat_cycle_maturity", "feat_u2s_last_cart") if name in features_df
        ]
        features = features_df[
            [*_CANDIDATE_KEY, "source_search", "source_habit", "source_cold", *optional_signals]
        ].reset_index(drop=True)
        catalog = sku_catalog_df[["sku", *_METADATA]].reset_index(drop=True)

        items = ranked.merge(features, on=_CANDIDATE_KEY, how="left", validate="one_to_one")
        items = items.merge(catalog, on="sku", how="left", validate="many_to_one", indicator=True)
        if items["_merge"].ne("both").any():
            raise ValueError("В каталоге отсутствует товар из выдачи.")
        for column in _METADATA:
            if not items[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
                raise ValueError(f"В каталоге {column} должен содержать непустой текст.")

        items = items.sort_values(["selected_for_draft", "rank", "sku"], ascending=[False, True, True])
        seen: set[tuple[str, ...]] = set()
        for row in items.to_dict(orient="records"):
            identity = tuple(" ".join(row[column].casefold().split()) for column in _METADATA)
            if identity in seen:
                continue
            seen.add(identity)

            probability = float(row["pred_prob"])
            tag = _reason_tag(row)
            text = f"Шанс добавления в корзину составляет {probability:.0%}."
            if tag in _REASON_TEXT:
                text = f"{_REASON_TEXT[tag]} {text}"
            item = {
                "sku": int(row["sku"]),
                "sku_name": row["sku_name"],
                "category": row["category"],
                "pred_prob": probability,
                "reason_tag": tag,
                "reason_text": text,
            }
            if row["selected_for_draft"] == 1:
                item["recommended_qty"] = 1
                result["draft"].append(item)
            else:
                result["explore"].append(item)

        return result
