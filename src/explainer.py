"""Формирует черновик корзины и объясняет рекомендации."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterator, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from src.contracts import validate_contract


_CANDIDATE_KEY = ["session_id", "user_client_id", "sku"]
_METADATA = ["sku_name", "category"]
_SUBSTITUTE_FEATURES = ("feat_sku_semantic_group", "feat_u2s_category_cooccurrence")
_INTEREST_FEATURES = (
    "feat_u2s_favorite_count",
    "feat_u2s_search_hits",
    "feat_u2s_click_count",
    "feat_u2s_view_count",
    "feat_u2s_days_since_view",
)
_OPTIONAL_FEATURES = ("feat_cycle_maturity", "feat_u2s_last_cart", *_SUBSTITUTE_FEATURES, *_INTEREST_FEATURES)
_INTEREST_COLUMNS = frozenset((*_SUBSTITUTE_FEATURES, "semantic_signature", *_INTEREST_FEATURES))
_COOCCURRENCE_LIMIT = 0.15
_REASON_TEXT = {
    "favorite": "Вы добавляли этот товар в избранное.",
    "search": "Подходит к вашему запросу.",
    "click": "Вы переходили к карточке товара.",
    "view": "Вы уже смотрели этот товар.",
    "cycle": "Похоже, пора пополнить запас.",
    "habit": "Товар из вашей истории.",
    "collab": "Этот товар покупают вместе с продуктами из ваших прошлых заказов.",
    "popular": "Этот товар часто добавляют в корзину.",
}


def collaborative_candidates(features: pd.DataFrame) -> pd.Series:
    """При двойном флаге отличает реальную связь от старой разметки холодного старта."""
    personal = features["source_cold"].eq(0)
    if "feat_u2s_collab_score" in features:
        score = pd.to_numeric(features["feat_u2s_collab_score"], errors="coerce")
        personal |= score.between(0, 1, inclusive="right").fillna(False)
    return features["source_collab"].eq(1) & personal


def _validate_predictions(predictions: pd.DataFrame) -> None:
    """Проверяет вероятность до сравнения с границами общего контракта."""
    if isinstance(predictions, pd.DataFrame) and not predictions.empty and "pred_prob" in predictions:
        probabilities = predictions["pred_prob"]
        is_number = is_float_dtype(probabilities) or is_integer_dtype(probabilities)
        if not is_number or not np.isfinite(probabilities.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("pred_prob должен содержать конечные числа.")
    validate_contract(predictions, "ranked_predictions_df")


def _normalized(value: Any) -> str:
    """Приводит текст и числовые идентификаторы групп к ключу сравнения."""
    return "" if pd.isna(value) else " ".join(str(value).casefold().split())


def _semantic_peers(rows: list[dict[Hashable, Any]]) -> dict[int, set[int]]:
    """Сопоставляет знакомые товары черновика по однозначной группе или сигнатуре."""
    signatures: dict[tuple[str, str], set[str]] = {}
    groups: dict[tuple[str, str], set[str]] = {}
    candidates: dict[int, tuple[str, str, str]] = {}
    for row in rows:
        category = _normalized(row["category"])
        group = _normalized(row.get("feat_sku_semantic_group"))
        signature = _normalized(row.get("semantic_signature"))
        if group and signature:
            signatures.setdefault((category, group), set()).add(signature)
            groups.setdefault((category, signature), set()).add(group)
        flags = (row["is_new_item"], row["is_new_item_feature"])
        familiar = all(pd.notna(flag) and flag == 0 for flag in flags)
        if row["selected_for_draft"] and (group or signature) and familiar:
            candidates[row["sku"]] = category, group, signature

    matches: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for sku, (category, group, signature) in candidates.items():
        if group and signature:
            matches[category, group, signature].add(sku)
        if group and len(signatures.get((category, group), ())) <= 1:
            matches[category, group, ""].add(sku)
        if signature and len(groups.get((category, signature), ())) <= 1:
            matches[category, "", signature].add(sku)

    peers: dict[int, set[int]] = defaultdict(set)
    for matching in matches.values():
        for sku in matching:
            peers[sku].update(matching - {sku})
    return peers


def _alternates(first: set[int], second: set[int], rate_a: Any, rate_b: Any) -> bool:
    """Для раздельных покупок без частот ищет возврат к одной из марок."""
    if pd.isna(rate_a) and pd.isna(rate_b):
        # У непересекающихся наборов визитов интервалы перекрываются только при A-B-A или B-A-B.
        return bool(first and second) and min(first) < max(second) and min(second) < max(first)
    return all(isinstance(rate, Real) and 0 <= float(rate) < _COOCCURRENCE_LIMIT for rate in (rate_a, rate_b))


def _unique_items(items: pd.DataFrame, visits: dict[int, set[int]]) -> Iterator[dict[Hashable, Any]]:
    """Сохраняет совместные покупки и оставляет лидера среди подтвержденных замен."""
    rows = items.to_dict(orient="records")
    peers = _semantic_peers(rows)
    rates = {row["sku"]: row.get("feat_u2s_category_cooccurrence") for row in rows}
    kept: set[int] = set()
    for row in rows:
        sku = row["sku"]
        similar = peers.get(sku, set())
        purchases = visits.get(sku, set())
        together = any(not purchases.isdisjoint(visits.get(other, set())) for other in similar)
        if not together and any(
            _alternates(purchases, visits.get(other, set()), rates[sku], rates[other])
            for other in kept.intersection(similar)
        ):
            continue
        kept.add(sku)
        yield row


def _signal(value: Any) -> float:
    """Считает отсутствующий признак нулевым при выборе объяснения."""
    return float(value) if isinstance(value, Real) and np.isfinite(float(value)) else 0.0


def _reason_tag(row: dict[Hashable, Any], has_popularity: bool) -> str:
    """Ставит явное действие выше прогноза по истории покупок."""
    if _signal(row.get("feat_u2s_favorite_count")) > 0:
        return "favorite"
    interest = _signal(row["source_search"]) == 1
    legacy_search = interest and _INTEREST_COLUMNS.isdisjoint(row)
    if _signal(row.get("feat_u2s_search_hits")) > 0 or legacy_search:
        return "search"
    if _signal(row.get("feat_u2s_click_count")) > 0:
        return "click"
    views = _signal(row.get("feat_u2s_view_count"))
    if views > 0 and (interest or _signal(row["is_new_item"]) == 1):
        return "view"
    if 0.8 <= _signal(row.get("feat_cycle_maturity")) <= 1.55:
        return "cycle"
    if _signal(row.get("feat_u2s_last_cart")) == 1 or _signal(row["source_habit"]) == 1:
        return "habit"
    if views >= 2:
        return "view"
    if _signal(row["is_collab"]) == 1:
        return "collab"
    if has_popularity and _signal(row["source_cold"]) == 1:
        return "popular"
    return "model_score"


class CartExplainer:
    """Готовит карточки для выдачи по одному визиту пользователя."""

    def __init__(
        self, *, history: Sequence[Sequence[dict[str, int]]] = (), has_popularity: bool = True
    ) -> None:
        """Из прошлых корзин в порядке времени запоминает визиты и последнее количество по SKU."""
        self._has_popularity = has_popularity
        self._visits: dict[int, set[int]] = defaultdict(set)
        self._last_qty: dict[int, int] = {}
        for index, basket in enumerate(history):
            for item in basket:
                self._visits[item["sku"]].add(index)
                self._last_qty[item["sku"]] = item["qty"]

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
            [*_CANDIDATE_KEY, "pred_prob", "rank", "selected_for_draft", "is_new_item"]
        ].reset_index(drop=True)
        optional_signals = [name for name in _OPTIONAL_FEATURES if name in features_df]
        features = features_df[
            [*_CANDIDATE_KEY, "is_new_item", "source_search", "source_habit", "source_cold", *optional_signals]
        ].rename(columns={"is_new_item": "is_new_item_feature"})
        features["is_collab"] = collaborative_candidates(features_df)
        features = features.reset_index(drop=True)
        metadata = ["sku", *_METADATA]
        if "semantic_signature" in sku_catalog_df:
            metadata.append("semantic_signature")
        catalog = sku_catalog_df[metadata].reset_index(drop=True)

        items = ranked.merge(features, on=_CANDIDATE_KEY, how="left", validate="one_to_one")
        items = items.merge(catalog, on="sku", how="left", validate="many_to_one", indicator=True)
        if items["_merge"].ne("both").any():
            raise ValueError("В каталоге отсутствует товар из выдачи.")
        for column in _METADATA:
            if not items[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
                raise ValueError(f"В каталоге {column} должен содержать непустой текст.")

        items = items.sort_values(["selected_for_draft", "rank", "sku"], ascending=[False, True, True])
        for row in _unique_items(items, self._visits):
            probability = float(row["pred_prob"])
            tag = _reason_tag(row, self._has_popularity)
            text = f"Оценка модели {probability:.0%}."
            if tag in _REASON_TEXT:
                text = f"{_REASON_TEXT[tag]} {text}"
            elif not self._visits and probability == 0 and _signal(row["source_cold"]) == 1:
                text = "Товар из каталога. Для персонального подбора пока мало данных."
            item = {
                "sku": int(row["sku"]),
                "sku_name": row["sku_name"],
                "category": row["category"],
                "pred_prob": probability,
                "reason_tag": tag,
                "reason_text": text,
            }
            if row["selected_for_draft"] == 1:
                item["recommended_qty"] = self._last_qty.get(row["sku"], 1)
                result["draft"].append(item)
            else:
                result["explore"].append(item)

        return result
