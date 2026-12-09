"""Формирует отчет о причинах рекомендаций U3 во втором спринте."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.contracts import generate_synthetic_benchmark
from src.explainer import CartExplainer
from src.modeling_and_eval import CartRanker


REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "s2" / "u3"
SESSION_KEYS = ["session_id", "user_client_id"]
BLOCK_LABELS = {"draft": "Черновик", "explore": "Рекомендации"}
REASON_LABELS = {
    "search": "Поиск",
    "cycle": "Цикл покупки",
    "habit": "Привычка",
    "popular": "Популярность",
    "model_score": "Оценка модели",
}
BENCHMARK_SEED = 42
DRAFT_LIMIT = 6


def _synthetic_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ранжирует выборку U4 и добавляет синтетический справочник товаров."""
    train, features, _ = generate_synthetic_benchmark(seed=BENCHMARK_SEED)
    ranker = CartRanker(model_type="time_decay", sizing_strategy="fixed_k", fixed_k=DRAFT_LIMIT)
    ranked = ranker.fit(train).predict_and_size(features)
    catalog = features[["sku"]].drop_duplicates(ignore_index=True).sort_values("sku", ignore_index=True)
    categories = ("Бакалея", "Молочные продукты", "Овощи", "Фрукты")
    catalog["sku_name"] = [f"Товар {number}" for number in range(1, len(catalog) + 1)]
    catalog["category"] = [categories[index % len(categories)] for index in range(len(catalog))]

    return ranked, features, catalog


def _collect_metrics(
    ranked: pd.DataFrame,
    features: pd.DataFrame,
    catalog: pd.DataFrame,
) -> dict[str, int]:
    """Считает причины в каждом блоке после обработки отдельных сессий."""
    explainer = CartExplainer()
    rank_groups = ranked.groupby([ranked[key] for key in SESSION_KEYS], sort=False, dropna=False)
    feature_groups = features.groupby([features[key] for key in SESSION_KEYS], sort=False, dropna=False)
    metrics = {"sessions": rank_groups.ngroups, "candidates": len(ranked)}
    for block in BLOCK_LABELS:
        metrics[f"{block}_total"] = 0
        for reason in REASON_LABELS:
            metrics[f"{block}_reason_{reason}"] = 0

    if ranked.empty:
        explainer.format_cart_output(ranked, features, catalog)

        return metrics

    catalog_by_sku = catalog.set_index("sku", drop=False)
    if not catalog_by_sku.index.is_unique or catalog_by_sku.index.hasnans:
        raise ValueError("В справочнике должны быть уникальные SKU без пропусков.")

    for session_key, predictions in rank_groups:
        session_features = features.iloc[feature_groups.indices.get(session_key, [])]
        session_skus = pd.Index(predictions["sku"].unique())
        session_catalog = catalog_by_sku.loc[session_skus]
        cart = explainer.format_cart_output(predictions, session_features, session_catalog)
        for block in BLOCK_LABELS:
            items = cart[block]
            metrics[f"{block}_total"] += len(items)
            for item in items:
                metrics[f"{block}_reason_{item['reason_tag']}"] += 1

    return metrics


def _write_summary(path: Path, metrics: dict[str, int], synthetic: bool) -> None:
    """Записывает правила, результаты и ограничения эксперимента."""
    if synthetic:
        source = (
            f"Синтетическая выборка U4 с `seed={BENCHMARK_SEED}`. "
            f"Ранжировщик `time_decay` выбирает до {DRAFT_LIMIT} позиций в черновик."
        )
        limitation = (
            "У всех строк синтетической выборки `source_search = 0`. Названия и категории товаров условные. "
        )
    else:
        source = "Входные данные прочитаны из файлов Parquet, переданных в командной строке."
        limitation = ""
    rows = [
        f"| {label} | {metrics[f'draft_reason_{reason}']} | {metrics[f'explore_reason_{reason}']} |"
        for reason, label in REASON_LABELS.items()
    ]
    reason_table = "\n".join(rows)
    summary = f"""# Отчет U3 за второй спринт

## Метод

`CartExplainer` присоединяет признаки по сессии, пользователю и SKU. Название и категория приходят из справочника. Флаг `selected_for_draft` определяет блок, ранг задает порядок. При одинаковых нормализованных названиях и категориях остается позиция из черновика или позиция с лучшим рангом внутри блока. Количество в черновике равно 1.

## Результаты

{source}
Число пар «сессия и пользователь» составило {metrics['sessions']}, входных позиций было {metrics['candidates']}.

| Причина | Черновик | Рекомендации |
| --- | ---: | ---: |
{reason_table}
| Всего | {metrics['draft_total']} | {metrics['explore_total']} |

## Тезисы для слайда

- Поиск имеет приоритет. Далее идут зрелый цикл (от 0,8 до 1,55), привычка, популярность и оценка модели.
- Текст объяснения включает вероятность от U4 (`pred_prob`).
- FastAPI раздает интерфейс на `/`, а профили из файла на `GET /api/personas`. При отсутствии файла ответ содержит демонстрационные профили и `X-Personas-Source: demo`.

## Ограничения и следующий шаг

{limitation}Следующий прогон нужен на витринах U1 и U2. Поиск по каталогу и операции с сессией остаются следующими задачами API.
"""
    path.write_text(summary, encoding="utf-8")


def _write_plot(path: Path, metrics: dict[str, int], synthetic: bool) -> None:
    """Сохраняет распределение причин в черновике и рекомендациях."""
    figure = Figure(figsize=(10, 5), dpi=200, facecolor="#FFFFFF", layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_facecolor("#FFFFFF")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#52525B")
    axis.spines["bottom"].set_color("#52525B")
    source_label = "синтетические данные" if synthetic else "данные из Parquet"
    axis.set_title(f"Причины рекомендаций ({source_label})", fontsize=13, fontweight="bold", color="#1F2328")
    axis.set_xlabel("Причина рекомендации", fontsize=11, color="#52525B")
    axis.set_ylabel("Количество позиций", fontsize=11, color="#52525B")
    axis.tick_params(colors="#52525B", labelsize=10)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E5E7EB", alpha=0.8)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))

    x = np.arange(len(REASON_LABELS))
    width = 0.34
    colors = {"draft": "#2B4C7E", "explore": "#52525B"}
    offsets = {"draft": -width / 2, "explore": width / 2}
    for block, label in BLOCK_LABELS.items():
        counts = [metrics[f"{block}_reason_{reason}"] for reason in REASON_LABELS]
        axis.bar(x + offsets[block], counts, width, color=colors[block], label=label)

    axis.set_xticks(x, list(REASON_LABELS.values()))
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")


def main() -> None:
    """Запускает синтетический прогон или обрабатывает указанные файлы Parquet."""
    parser = argparse.ArgumentParser(description="Формирует отчет U3 о причинах рекомендаций.")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR, help="Каталог отчета.")
    parser.add_argument("--ranked-predictions", type=Path, help="Файл Parquet с ранжированием.")
    parser.add_argument("--features", type=Path, help="Файл Parquet с признаками.")
    parser.add_argument("--catalog", type=Path, help="Файл Parquet со справочником товаров.")
    args = parser.parse_args()
    input_paths = (args.ranked_predictions, args.features, args.catalog)
    synthetic = not any(input_paths)
    if not synthetic and not all(input_paths):
        parser.error("Передайте --ranked-predictions, --features и --catalog вместе.")

    if synthetic:
        ranked, features, catalog = _synthetic_inputs()
        metrics = _collect_metrics(ranked, features, catalog)
    else:
        try:
            ranked, features, catalog = (pd.read_parquet(path) for path in input_paths)
        except (OSError, TypeError, ValueError):
            parser.error("Не удалось прочитать входные файлы Parquet.")
        try:
            metrics = _collect_metrics(ranked, features, catalog)
        except (KeyError, TypeError, ValueError):
            parser.error("Входные таблицы не соответствуют контракту U3.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_summary(args.output_dir / "summary.md", metrics, synthetic)
    _write_plot(args.output_dir / "plot_1.png", metrics, synthetic)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
