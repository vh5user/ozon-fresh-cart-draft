"""Отчет U1. Запуск из корня проекта через python -m experiments.u1_s3.

При наличии витрин U1 обновляется только каталог. Для пересборки из data/raw
с параметрами второго спринта используйте --rebuild.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_and_personas import (
    CatalogSearcher, category_pair_statistics, enrich_catalog,
    interest_before_first_add, run_data_pipeline,
)

BLUE, GRAY, GREEN, RED = "#2B4C7E", "#52525B", "#4A7C59", "#B85D43"
ACTIONS = ("view", "click", "favorite", "search")
LABELS = ["Просмотр", "Клик", "Избранное", "Поиск"]


def format_chart(ax: plt.Axes, title: str, ylabel: str) -> None:
    """Применяет общие настройки иллюстраций спринта."""
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1F2328", pad=12)
    ax.set_ylabel(ylabel, fontsize=11, color=GRAY)
    ax.tick_params(labelsize=9, colors=GRAY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E7EB", alpha=.8)


def plot_pairs(pairs: pd.DataFrame, path: Path) -> dict[str, int | float]:
    """Сравнивает все пары и подгруппы с учетом сходства товаров."""
    metrics = {}
    groups = {"all": pairs, "same": pairs[pairs.same_signature], "different": pairs[~pairs.same_signature]}
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#FFFFFF")
    x = np.arange(len(groups))
    for offset, (relation, label, color) in enumerate([
        ("joint", "Вместе хотя бы раз", BLUE), ("alternating", "Чередование", GREEN),
        ("insufficient", "Только одна смена", GRAY),
    ]):
        values = []
        for key, group in groups.items():
            n = int(group.relation.eq(relation).sum())
            metrics[f"{key}_pairs"] = len(group)
            metrics[f"{key}_{relation}_pairs"] = n
            share = 100 * n / len(group) if len(group) else 0
            metrics[f"{key}_{relation}_pct"] = share
            values.append(share)
        bars = ax.bar(x + (offset - 1) * .24, values, width=.22, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color=GRAY, fontsize=10)
    names = ["Все пары", "Сигнатуры совпадают", "Сигнатуры различаются"]
    ax.set_xticks(x, [f"{name}\n{len(group):,}".replace(",", " ") for name, group in zip(names, groups.values())])
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Число пар товаров внутри категории с учётом пользователя", fontsize=11, color=GRAY, labelpad=10)
    format_chart(ax, "Как пользователь добавляет два товара одной категории", "Доля пар в группе, %")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.text(.51, -.085, "Чередование — возврат к первому товару после второго без совместных добавлений.",
             ha="center", color=GRAY, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return metrics


def plot_interest(first: pd.DataFrame, path: Path) -> dict[str, int | float]:
    """Показывает охват первых добавлений и кратность сигналов прошлых визитов."""
    metrics = {"first_adds": len(first)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), facecolor="#FFFFFF")
    fig.subplots_adjust(bottom=.24, top=.79, wspace=.28)
    x = np.arange(len(ACTIONS))
    for shift, suffix, name, color in [(-.18, "count", "Прошлые визиты", BLUE),
                                       (.18, "same_session_count", "Визит добавления", GRAY)]:
        counts = first[[f"{a}_{suffix}" for a in ACTIONS]]
        values = counts.gt(0).mean().to_numpy() * 100
        metrics[f"any_{suffix}_pct"] = float(counts.gt(0).any(axis=1).mean() * 100)
        for column, value in zip(counts, values):
            metrics[column] = int(counts[column].sum())
            metrics[f"{column}_positive"] = int(counts[column].gt(0).sum())
            metrics[f"{column}_pct"] = float(value)
        bars = left.bar(x + shift, values, width=.34, color=color, label=name)
        left.bar_label(bars, labels=[f"{v:.2f}" if v < 1 else f"{v:.1f}" for v in values],
                       padding=3, fontsize=8, color=GRAY)
    bottom = np.zeros(len(x))
    history = first[[f"{a}_count" for a in ACTIONS]]
    positive = history.gt(0).sum().clip(lower=1)
    for label, mask, color, key in [
        ("1", history.eq(1), BLUE, "one"), ("2–3", history.ge(2) & history.le(3), GRAY, "two_three"),
        ("4 и более", history.ge(4), GREEN, "four_plus"),
    ]:
        values = (100 * mask.sum() / positive).to_numpy()
        for action, count in zip(ACTIONS, mask.sum()):
            metrics[f"{action}_{key}_pairs"] = int(count)
        bars = right.bar(x, values, bottom=bottom, color=color, width=.62, label=label)
        right.bar_label(bars, labels=[f"{v:.0f}%" if v >= 7 else "" for v in values],
                        label_type="center", color="white", fontsize=9)
        bottom += values
    for axis in (left, right):
        axis.set_xticks(x, LABELS, rotation=12, ha="right")
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=3, fontsize=9)
    left.set_ylim(0, 105)
    format_chart(left, "Когда возник интерес", "Доля первых добавлений, %")
    format_chart(right, "События в прошлых визитах", "Доля среди пар с этим сигналом, %")
    fig.suptitle("Интерес к товару до первого добавления в корзину", fontsize=13,
                 color="#1F2328", fontweight="bold")
    fig.text(.5, -.01, "Поиск без кода товара связан по тексту запроса. Один запрос может подходить нескольким товарам.",
             ha="center", fontsize=9, color=GRAY)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return metrics


def summary(m: dict[str, int | float]) -> str:
    """Формирует краткую записку с результатами текущего прогона."""
    return f"""# U1. Товары одной категории и интерес до первого добавления

## 1. Задача и метод

На обучающей выборке сравниваем два SKU одной категории у одного пользователя.
Совместное добавление имеет приоритет. Для чередования нужен возврат к первому товару
после второго без общих корзин. Сигнатура учитывает категорию, тип и название
без указанного бренда, включая сорт, состав и фасовку.

## 2. Результаты

| Показатель | Значение |
|---|---:|
| Визиты на обучении | {m['train_sessions']} |
| Товары в поиске / семантические группы | {m['catalog_skus']} / {m['semantic_groups']} |
| Пары с учётом пользователя | {m['all_pairs']} |
| Вместе / чередуются / одна смена | {m['all_joint_pairs']} / {m['all_alternating_pairs']} / {m['all_insufficient_pairs']} |
| Первые добавления SKU пользователем | {m['first_adds']} |

## 3. Три тезиса для слайда

1. В {m['all_joint_pct']:.1f}% пар оба товара встречались вместе. Ограничение «один товар на категорию» потеряет часть таких позиций.
2. Из {m['same_pairs']} пар с одинаковой сигнатурой {m['same_joint_pairs']} встречались вместе. Ещё {m['same_alternating_pairs']} чередовались и могут быть заменами.
3. Для {m['any_count_pct']:.1f}% первых добавлений виден интерес в прошлых визитах. Для {m['any_same_session_count_pct']:.1f}% он виден внутри целевого визита до добавления. Эти группы пересекаются.

## 4. Ограничения и следующий шаг

Логи фиксируют добавления без подтверждения оплаты. Поиск без SKU связываем по всем фрагментам запроса, возможны неоднозначные совпадения. На старте визита доступны только прошлые сигналы.
Совпадение сигнатур и чередование не доказывают заменяемость. Далее проверим пары на более длинной истории и сравним с графом совместных добавлений.
"""


def run_experiment(data: Path, report: Path, rebuild: bool = False) -> None:
    """Обновляет каталог и рассчитывает отчет на реальных витринах U1."""
    catalog_path = data / "sku_catalog_clean.parquet"
    if rebuild or not catalog_path.exists():
        run_data_pipeline(str(ROOT / "data/raw"), str(data), sample_mod=100, sample_rem=17)
        catalog = pd.read_parquet(catalog_path)
    else:
        catalog = enrich_catalog(pd.read_parquet(catalog_path))
    sessions = pd.read_parquet(data / "sessions_meta.parquet")
    targets = pd.read_parquet(data / "session_targets.parquet")
    events = pd.read_parquet(data / "events_sessionized.parquet",
                             columns=["user_client_id", "session_id", "timestamp", "action_type",
                                      "is_cart_add", "sku", "search_query"])
    searcher = CatalogSearcher(catalog)
    metrics = {"catalog_skus": len(catalog), "semantic_groups": int(catalog.semantic_group.nunique()),
               "train_sessions": int(sessions.split.eq("train").sum())}
    for query in ("молоко", "ЯЙЦА С1", "мед", "сыр"):
        result = searcher.search(query, limit=20)
        if not result:
            raise ValueError(f"Нет результатов поиска для {query}")
        metrics[f"search_{query.lower().replace(' ', '_')}"] = len(result)
    pairs = category_pair_statistics(sessions, targets, catalog)
    first = interest_before_first_add(events, sessions, searcher)
    if pairs.empty or first.empty:
        raise ValueError("Для отчета недостаточно наблюдений на train.")
    report.mkdir(parents=True, exist_ok=True)
    metrics.update(plot_pairs(pairs, report / "plot_1.png"))
    metrics.update(plot_interest(first, report / "plot_2.png"))
    (report / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    (report / "summary.md").write_text(summary(metrics), encoding="utf-8")
    if not rebuild:
        catalog.to_parquet(catalog_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/s3/u1")
    parser.add_argument("--rebuild", action="store_true", help="Заново собрать витрины по user_id %% 100 == 17")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.report_dir, args.rebuild)
