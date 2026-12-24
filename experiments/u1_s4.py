"""Итоговый отчет U1. Запуск: python -m experiments.u1_s4.

По умолчанию используются готовые витрины. --rebuild пересобирает выборку;
--sample-mod 1 --sample-rem 0 позволяет использовать все исходные данные
при наличии достаточной памяти.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_and_personas import (
    KEYS, build_item_to_item, item_to_item_index, run_data_pipeline, select_personas,
)

ROOT = Path(__file__).resolve().parents[1]
BLUE, GRAY, GREEN, RED = "#2B4C7E", "#52525B", "#4A7C59", "#B85D43"


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Единый стиль иллюстраций."""
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1F2328")
    ax.set_xlabel(xlabel, fontsize=11, color=GRAY)
    ax.set_ylabel(ylabel, fontsize=11, color=GRAY)
    ax.tick_params(labelsize=9, colors=GRAY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", alpha=.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, path: Path) -> None:
    """Экспортирует иллюстрацию для презентации."""
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def plot_graph(graph: pd.DataFrame, catalog: pd.DataFrame, path: Path) -> None:
    """Распределение cosine и наиболее частые пары (по support)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.4), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=.28, bottom=.16, top=.88, left=.08)
    bins = np.linspace(0, 1, 11)
    left.hist(graph["cosine"], bins=bins, color=BLUE, edgecolor="white", weights=np.ones(len(graph)) * 100 / max(len(graph), 1))
    style(left, "Сила связей после отсечения шума", "Косинусная близость", "Доля пар, %")
    top = graph.sort_values(["support", "cosine", "sku_a", "sku_b"], ascending=[False, False, True, True]).head(5).iloc[::-1]
    names = catalog.set_index("sku")["sku_name"]
    labels = [textwrap.shorten(str(names[a]), width=30, placeholder="…") + " + " +
              textwrap.shorten(str(names[b]), width=30, placeholder="…")
              for a, b in zip(top.sku_a, top.sku_b)]
    bars = right.barh(range(len(top)), top.support, height=.42, color=GREEN)
    right.set_yticks([])
    for y, label in enumerate(labels):
        right.text(0, y + .25, label, fontsize=8, color=GRAY, va="bottom")
    right.set_ylim(-.45, len(top) - .25)
    right.bar_label(bars, padding=4, fontsize=9, color=GRAY)
    right.set_xlim(0, max(1, graph.support.max()) * 1.18 if len(graph) else 1)
    style(right, "Наиболее частые пары", "Общие визиты", "")
    right.grid(axis="y", visible=False)
    save(fig, path)


def plot_profiles(sessions: pd.DataFrame, targets: pd.DataFrame, profiles: list[dict], path: Path) -> None:
    """Итоговая структура витрин и глубина наблюдаемой истории."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.4), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=.28, bottom=.23, top=.88)
    splits = ["train", "val", "test"]
    counts = sessions["split"].value_counts().reindex(splits, fill_value=0)
    adds = targets.merge(sessions[[*KEYS, "split"]], on=KEYS).split.value_counts().reindex(splits, fill_value=0)
    x = np.arange(3)
    for offset, values, label, color in [(-.18, counts, "Визиты", BLUE), (.18, adds, "Добавленные SKU", GRAY)]:
        bars = left.bar(x + offset, values, width=.33, label=label, color=color)
        left.bar_label(bars, labels=[f"{n:,}".replace(",", " ") for n in values], padding=3, fontsize=9)
    left.set_xticks(x, ["Обучение", "Валидация", "Тест"])
    left.set_ylim(0, max(counts.max(), adds.max()) * 1.24)
    left.legend(frameon=False, loc="upper right")
    style(left, "Готовые витрины", "", "Число строк")
    train_end = sessions.loc[sessions.split.eq("train"), "session_start_ts"].max()
    train_counts = [sum(pd.Timestamp(v["timestamp"]) <= train_end for v in p["visits"]) for p in profiles]
    later = [len(p["visits"]) - n for p, n in zip(profiles, train_counts)]
    x = np.arange(len(profiles))
    right.bar(x, train_counts, color=BLUE, label="Обучение")
    right.bar(x, later, bottom=train_counts, color=GREEN, label="Валидация и тест")
    right.set_xticks(x, ["\n".join(textwrap.wrap(p["title"], width=14)) for p in profiles])
    right.legend(frameon=False, loc="upper right")
    right.set_ylim(0, max(len(p["visits"]) for p in profiles) * 1.25)
    style(right, "Реальные профили", "", "Визиты")
    right.tick_params(axis="x", labelsize=8)
    presets = profiles[0]["demo_presets"]
    fig.text(.5, .035, f"Быстрые пресеты ({len(presets)}): " + " · ".join(textwrap.shorten(p["title"], width=36, placeholder="…") for p in presets),
             ha="center", color=GRAY, fontsize=10)
    save(fig, path)


def run(data: Path, report: Path) -> None:
    """Строит граф и обновляет библиотеку профилей из локальных витрин U1."""
    sessions = pd.read_parquet(data / "sessions_meta.parquet")
    targets = pd.read_parquet(data / "session_targets.parquet")
    catalog = pd.read_parquet(data / "sku_catalog_clean.parquet")
    train = sessions.loc[sessions.split.eq("train"), KEYS]
    train_targets = targets.merge(train, on=KEYS, validate="many_to_one")
    graph = build_item_to_item(train_targets, catalog)
    index = item_to_item_index(graph)
    profiles = select_personas(sessions, targets, catalog)
    metrics = {
        "events": len(pd.read_parquet(data / "events_sessionized.parquet", columns=["session_id"])),
        "users": int(sessions.user_client_id.nunique()), "sessions": len(sessions),
        "targets": len(targets), "train_sessions": len(train),
        "train_users": int(train.user_client_id.nunique()), "train_targets": len(train_targets),
        "catalog_skus": len(catalog), "min_support": 2, "top_k": 15,
        "edges": len(graph), "linked_skus": len(index),
        "median_cosine": float(graph.cosine.median()) if len(graph) else 0.0,
        "max_support": int(graph.support.max()) if len(graph) else 0,
        "personas": len(profiles), "presets": len(profiles[0]["demo_presets"]),
    }
    for split in ("train", "val", "test"):
        metrics[f"{split}_sessions"] = int(sessions.split.eq(split).sum())
    for i, profile in enumerate(profiles, 1):
        metrics[f"profile_{i}_visits"] = len(profile["visits"])
    report.mkdir(parents=True, exist_ok=True)
    plot_graph(graph, catalog, report / "plot_1.png")
    plot_profiles(sessions, targets, profiles, report / "plot_2.png")
    graph.to_parquet(data / "item_to_item.parquet", index=False)
    (data / "personas_presets.json").write_text(json.dumps(profiles, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (report / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = f"""# U1. Граф совместных добавлений и демонстрационные профили

## 1. Задача и метод
Строим бинарную разреженную матрицу визит–SKU на train. Произведение транспонированной матрицы на исходную дает число совместных визитов. Косинус равен support / sqrt(n_A · n_B), где n_A и n_B — частоты SKU по визитам. Удаляем диагональ и пары с support < 2. Для U2 доступен индекс до 15 соседей на SKU по убыванию cosine.

## 2. Результаты
| Показатель | Значение |
|---|---:|
| Визиты train / все | {metrics['train_sessions']} / {metrics['sessions']} |
| SKU каталога / связанных SKU | {metrics['catalog_skus']} / {metrics['linked_skus']} |
| Уникальные неупорядоченные связи | {metrics['edges']} |
| Медиана cosine | {metrics['median_cosine']:.4f} |
| Максимум совместных визитов | {metrics['max_support']} |
| Реальные профили / пресеты | {metrics['personas']} / {metrics['presets']} |

## 3. Три тезиса для слайда
1. Граф дополняет историю пользователя товарами, которые другие пользователи добавляли вместе с его привычными SKU.
2. Отсечение support < 2 уменьшает влияние единичных совпадений; cosine нормирует частоты товаров.
3. Профили отобраны на train, карточки содержат названия и категории. Пресеты запускают пустую историю и сравнивают одинаковую базу с разными добавками.

## 4. Ограничения и дальнейшая проверка
Граф построен на локальной обучающей витрине (группа user_id % 100 == 17 при стандартной пересборке). Все товары каталога доступны поиску, связи есть только для наблюдаемых пар. Добавления не подтверждают оплату. Для оценки ранних визитов требуется срез истории до даты прогноза. Эффект коллаборативного источника на качество проверяют U2 и U4; изменение черновика зависит от модели.
"""
    (report / "summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/s4/u1")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--sample-mod", type=int, default=100)
    parser.add_argument("--sample-rem", type=int, default=17)
    args = parser.parse_args()
    if args.rebuild:
        run_data_pipeline(str(ROOT / "data/raw"), str(args.data_dir),
                          sample_mod=args.sample_mod, sample_rem=args.sample_rem)
    run(args.data_dir, args.report_dir)
