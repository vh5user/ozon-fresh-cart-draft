"""
Межмодульные контракты данных, валидатор схем и генератор контрольного бенчмарка (п. 3.1 - 3.4 ARCHITECTURE.md).
Зона ответственности: U4.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CONTRACT_SCHEMAS: dict[str, list[str]] = {
    "events_sessionized": [
        "user_client_id",
        "timestamp",
        "action_family",
        "action_type",
        "search_query",
        "sku",
        "session_id",
        "is_cart_add",
    ],
    "sessions_meta": [
        "session_id",
        "user_client_id",
        "session_start_ts",
        "split",
    ],
    "session_targets": [
        "session_id",
        "user_client_id",
        "sku",
        "target",
    ],
    "sku_catalog_clean": [
        "sku",
        "sku_name",
        "category",
    ],
    "features_df": [
        "session_id",
        "user_client_id",
        "sku",
        "source_habit",
        "source_search",
        "source_collab",
        "source_cold",
        "candidate_raw_score",
        "is_new_item",
    ],
    "ranked_predictions_df": [
        "session_id",
        "user_client_id",
        "sku",
        "pred_prob",
        "rank",
        "is_new_item",
        "selected_for_draft",
    ],
}

FEATURE_PREFIXES: tuple[str, ...] = (
    "feat_cycle_",
    "feat_u2s_",
    "feat_user_",
    "feat_sku_",
    "feat_ctx_",
)


def validate_contract(
    df: pd.DataFrame,
    contract_name: str,
    require_features: bool = False,
) -> bool:
    """Проверяет соответствие pandas.DataFrame спецификации контракта из ARCHITECTURE.md."""
    if contract_name not in CONTRACT_SCHEMAS:
        raise ValueError(f"Неизвестный контракт: '{contract_name}'.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Ожидался pandas.DataFrame для '{contract_name}', получен {type(df)}.")

    required_cols = CONTRACT_SCHEMAS[contract_name]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Нарушение контракта '{contract_name}': отсутствуют обязательные столбцы {missing_cols}."
        )

    if contract_name == "features_df" and require_features:
        feature_cols = [col for col in df.columns if col.startswith(FEATURE_PREFIXES)]
        if not feature_cols:
            raise ValueError(
                f"Нарушение контракта 'features_df': отсутствуют столбцы признаков с префиксами {FEATURE_PREFIXES}."
            )

    if contract_name == "ranked_predictions_df" and len(df) > 0:
        if df["pred_prob"].min() < 0.0 or df["pred_prob"].max() > 1.0:
            raise ValueError("Нарушение контракта 'ranked_predictions_df': 'pred_prob' вне диапазона [0.0, 1.0].")
        if not set(df["selected_for_draft"].unique()).issubset({0, 1}):
            raise ValueError("Нарушение контракта 'ranked_predictions_df': 'selected_for_draft' должен быть {0, 1}.")

    return True


def validate_api_session_response(payload: dict[str, Any]) -> bool:
    """Проверяет соответствие JSON-ответа локального сервера контракту п. 3.4 ARCHITECTURE.md."""
    required_top_keys = {
        "playground_session_id",
        "visit_number",
        "current_virtual_date",
        "history_summary",
        "draft",
        "explore",
        "model_telemetry",
    }
    missing = required_top_keys - set(payload.keys())
    if missing:
        raise ValueError(f"Нарушение JSON-контракта API: отсутствуют ключи {sorted(missing)}.")
    return True


def generate_synthetic_benchmark(
    n_train_sessions: int = 400,
    n_test_sessions: int = 220,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Формирует контрольные выборки (train_features_df, test_features_df, test_targets_df)
    по контрактам п. 3.1 и п. 3.2.
    Включает эффекты Спринта 3:
      1. Взаимозаменяемые субституты (например, 2 бренда яиц С0, которые пользователь чередует в разных визитах)
         против комплементарных пар одной категории (например, свиной и говяжий фарш в одной корзине).
      2. Сигналы неподтвержденного интереса (Exploration: просмотры карточек и поисковые запросы без прошлой покупки).
    """
    rng = np.random.default_rng(seed)

    def _build_split(n_sessions: int, start_idx: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        feat_rows: list[dict[str, Any]] = []
        target_rows: list[dict[str, Any]] = []

        for s_idx in range(start_idx, start_idx + n_sessions):
            session_id = f"sess_{s_idx:04d}"
            user_id = int((s_idx % 60) + 1000)
            visit_scale = float(rng.choice([0.50, 1.0, 1.50], p=[0.30, 0.50, 0.20]))
            avg_cart_size = round(4.8 * visit_scale, 2)
            is_weekend = int((s_idx % 7) in (5, 6))
            n_cands = int(rng.integers(15, 24))

            # Моделируем 2 пары внутри сессии:
            # Пара (c_idx 0 и 1) — взаимозаменяемые субституты (яйца С0 разных брендов: cooccurrence ~ 0.02, берут только один)
            # Пара (c_idx 2 и 3) — комплементарные товары одной категории (два вида фарша: cooccurrence ~ 0.78, берут оба вместе)
            sub_winner = int(rng.choice([0, 1]))
            comp_active = bool(rng.random() < 0.62 * visit_scale)

            for c_idx in range(n_cands):
                sku = int(10000 + c_idx * 7 + (user_id % 13))
                is_new = int(c_idx >= int(n_cands * 0.74))
                category_id = int(c_idx // 2)

                if c_idx in (0, 1):
                    # Субституты (2 бренда яиц С0): оба часто встречаются в истории, но никогда в одной корзине
                    semantic_group = int(100 + (user_id % 13))
                    cat_cooc = round(float(rng.uniform(0.0, 0.06)), 4)
                    buy_rate = float(np.clip(rng.normal(0.66, 0.06), 0.50, 0.82))
                    avg_interval = 7.0
                    days_since_last = float(rng.integers(6, 9))
                    in_last_cart = int(c_idx == sub_winner)
                    time_decay = float(buy_rate * (0.5 ** (days_since_last / 14.0)))
                    maturity = round(days_since_last / avg_interval, 4)
                    view_cnt, search_hits, days_since_view = 1, 0, 6.0
                    source_habit, source_search, source_cold = 1, 0, 0
                    # Истинная покупка: пользователь берет только ОДИН бренд яиц за визит
                    true_prob = 0.84 if c_idx == sub_winner else 0.03
                elif c_idx in (2, 3):
                    # Комплементы одной категории (свиной и говяжий фарш): разная семантика, высокая совместная покупка
                    semantic_group = int(200 + c_idx * 10 + (user_id % 13))
                    cat_cooc = round(float(rng.uniform(0.68, 0.92)), 4)
                    buy_rate = float(np.clip(rng.normal(0.58, 0.07), 0.42, 0.78))
                    avg_interval = 10.0
                    days_since_last = float(rng.integers(8, 13)) if comp_active else float(rng.integers(1, 4))
                    in_last_cart = int(not comp_active)
                    time_decay = float(buy_rate * (0.5 ** (days_since_last / 14.0)))
                    maturity = round(days_since_last / avg_interval, 4)
                    view_cnt, search_hits, days_since_view = 2, 0, 4.0
                    source_habit, source_search, source_cold = 1, 0, 0
                    true_prob = 0.78 if comp_active else 0.08
                elif is_new == 0:
                    semantic_group = int(300 + c_idx * 10 + (user_id % 13))
                    cat_cooc = round(float(rng.uniform(0.20, 0.55)), 4)
                    buy_rate = float(np.clip(rng.beta(2.2, 3.0), 0.05, 0.92))
                    avg_interval = float(rng.choice([3.0, 7.0, 14.0, 30.0], p=[0.25, 0.40, 0.20, 0.15]))
                    days_since_last = float(rng.integers(1, 35))
                    in_last_cart = int((days_since_last <= 7.0) or (rng.random() < buy_rate * 0.55))
                    time_decay = float(buy_rate * (0.5 ** (days_since_last / 14.0)))
                    maturity = round(days_since_last / avg_interval, 4)
                    view_cnt = int(rng.integers(0, 3))
                    search_hits = int(rng.random() < 0.15)
                    days_since_view = float(rng.integers(1, 14))
                    source_habit, source_search, source_cold = 1, search_hits, 0

                    if maturity < 0.45:
                        cycle_mult = 0.10
                    elif 0.80 <= maturity <= 1.55:
                        cycle_mult = 1.45
                    else:
                        cycle_mult = 0.70
                    true_prob = float(np.clip(buy_rate * cycle_mult * visit_scale, 0.01, 0.92))
                else:
                    # Новые товары (is_new_item = 1): либо пользователь присматривался (view/search), либо холодный фон
                    semantic_group = int(500 + c_idx * 10 + (user_id % 13))
                    cat_cooc = 0.30
                    buy_rate, avg_interval, days_since_last = 0.0, 14.0, 999.0
                    in_last_cart, time_decay, maturity = 0, 0.0, 0.0

                    has_intent = bool((c_idx == int(n_cands * 0.74)) and (rng.random() < 0.68))
                    if has_intent:
                        view_cnt = int(rng.integers(3, 7))
                        search_hits = int(rng.integers(1, 3))
                        days_since_view = float(rng.integers(1, 4))
                        source_habit, source_search, source_cold = 0, 1, 0
                        true_prob = float(np.clip(0.58 + 0.05 * view_cnt, 0.45, 0.86))
                    else:
                        view_cnt = int(rng.random() < 0.20)
                        search_hits = 0
                        days_since_view = 30.0
                        source_habit, source_search, source_cold = 0, 0, 1
                        true_prob = 0.04

                sku_pop = float(rng.uniform(0.05, 0.55))
                raw_score = float(np.clip(0.5 + 0.5 * time_decay if is_new == 0 else 0.45 * sku_pop, 0.01, 0.99))
                target = int(rng.random() < true_prob)

                feat_rows.append(
                    {
                        "session_id": session_id,
                        "user_client_id": user_id,
                        "sku": sku,
                        "source_habit": np.int8(source_habit),
                        "source_search": np.int8(source_search),
                        "source_collab": np.int8(is_new),
                        "source_cold": np.int8(source_cold),
                        "candidate_raw_score": np.float32(raw_score),
                        "is_new_item": np.int8(is_new),
                        "target": np.int8(target),
                        "feat_u2s_last_cart": np.int8(in_last_cart),
                        "feat_u2s_buy_rate": round(buy_rate, 4),
                        "feat_u2s_time_decay": round(time_decay, 4),
                        "feat_cycle_days_since_last": days_since_last,
                        "feat_cycle_avg_interval": avg_interval,
                        "feat_cycle_maturity": maturity,
                        "feat_user_avg_cart_size": avg_cart_size,
                        "feat_sku_popularity": round(sku_pop, 4),
                        "feat_ctx_is_weekend": np.int8(is_weekend),
                        "feat_sku_category_id": np.int32(category_id),
                        "feat_sku_semantic_group": np.int32(semantic_group),
                        "feat_u2s_category_cooccurrence": np.float32(cat_cooc),
                        "feat_u2s_view_count": np.int32(view_cnt),
                        "feat_u2s_search_hits": np.int32(search_hits),
                        "feat_u2s_days_since_view": np.float32(days_since_view),
                    }
                )
                if target == 1:
                    target_rows.append(
                        {
                            "session_id": session_id,
                            "user_client_id": user_id,
                            "sku": sku,
                            "target": np.int8(1),
                        }
                    )

        return pd.DataFrame(feat_rows), pd.DataFrame(target_rows)

    train_df, _ = _build_split(n_train_sessions, start_idx=1)
    test_df, test_targets_df = _build_split(n_test_sessions, start_idx=n_train_sessions + 1)

    validate_contract(train_df, "features_df", require_features=True)
    validate_contract(test_df, "features_df", require_features=True)
    validate_contract(test_targets_df, "session_targets")
    return train_df, test_df, test_targets_df
