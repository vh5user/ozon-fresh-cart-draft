"""Отчет U1 на реальных данных: python -m experiments.u1_s2 --help.

По умолчанию сохраняется полная история группы user_id % 100 == 17 за все даты.
Для всех пользователей: --sample-mod 1 --sample-rem 0 (выборка должна помещаться в RAM).
Профили выбраны по train; при воспроизведении текущая и будущие корзины не являются историей.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_and_personas import (
    CatalogSearcher, build_tables, load_raw_data, save_artifacts, select_personas, sessionize_events, regular_cycles,
)

COLORS = ["#52525B", "#2B4C7E", "#4A7C59", "#B85D43"]


def _style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1F2328")
    ax.set_xlabel(xlabel, fontsize=11, color="#52525B")
    ax.set_ylabel(ylabel, fontsize=11, color="#52525B")
    ax.tick_params(labelsize=9, colors="#52525B")
    ax.grid(axis="y", color="#E5E7EB", alpha=.8)
    ax.set_axisbelow(True)


def _save_plot(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def compare_thresholds(events: pd.DataFrame, val_start: str, report_dir: Path) -> dict[str, int | float]:
    """Сравнивает пороги только на завершенных train-визитах; метрики не объявляются мерой точности."""
    train_events = events.loc[events["timestamp"].lt(pd.Timestamp(val_start))]
    metrics: dict[str, int | float] = {}
    distributions = []
    for threshold in (15, 30, 60, 120):
        data = sessionize_events(train_events, threshold)
        stats = data.groupby("session_id")["timestamp"].agg(["min", "max", "size"])
        # Одинаковое внутреннее окно для всех порогов: исключаем крайние 120 минут.
        margin = pd.Timedelta(minutes=120)
        safe = stats["min"].ge(events["timestamp"].min().normalize() + margin)
        safe &= (stats["max"] + margin).lt(pd.Timestamp(val_start))
        stats = stats.loc[safe]
        stats["duration"] = (stats["max"] - stats["min"]).dt.total_seconds() / 60
        counts = data.loc[data["is_cart_add"].eq(1)].groupby("session_id")["sku"].nunique()
        stats["cart"] = counts.reindex(stats.index, fill_value=0)
        carts = stats.loc[stats["cart"].gt(0), "cart"]
        prefix = f"gap_{threshold}"
        metrics.update({f"{prefix}_train_sessions": len(stats),
                        f"{prefix}_duration_p90_minutes": float(stats["duration"].quantile(.9)),
                        f"{prefix}_over_two_hours_pct": float(stats["duration"].gt(120).mean() * 100),
                        f"{prefix}_empty_pct": float(stats["cart"].eq(0).mean() * 100),
                        f"{prefix}_cart_median": float(carts.median()),
                        f"{prefix}_cart_p90": float(carts.quantile(.9))})
        distributions.append(stats[["duration", "cart"]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor="#FFFFFF")
    fig.subplots_adjust(bottom=.24, top=.86, wspace=.30)
    bins = [[-1, 0, 5, 15, 30, 60, 120, np.inf], [-1, 0, 1, 3, 5, 10, 20, np.inf]]
    labels = [["0", "0–5", "5–15", "15–30", "30–60", "60–120", ">120"],
              ["0", "1", "2–3", "4–5", "6–10", "11–20", ">20"]]
    for panel, column in enumerate(["duration", "cart"]):
        for index, (threshold, stats) in enumerate(zip((15, 30, 60, 120), distributions)):
            shares = pd.cut(stats[column], bins[panel]).value_counts(sort=False, normalize=True) * 100
            axes[panel].bar(np.arange(7) + (index - 1.5) * .19, shares, width=.19,
                            color=COLORS[index], label=f"{threshold} мин")
        axes[panel].set_xticks(range(7), labels[panel], rotation=35, ha="right")
        _style_axis(axes[panel], ["Длительность визитов", "Размер фактических корзин"][panel],
                    ["Длительность, минуты", "Уникальные товары, шт."][panel], "Доля визитов, %")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Сравнение порогов на обучающем периоде", fontsize=13, fontweight="bold", color="#1F2328")
    _save_plot(fig, report_dir / "plot_1.png")
    return metrics


def analyze_baskets(
    tables: dict[str, pd.DataFrame], personas: list[dict], report_dir: Path, val_start: str,
) -> dict[str, int | float]:
    """Считает повтор только относительно предыдущих визитов и рисует хронологию профилей."""
    carts = tables["session_targets"].merge(tables["sessions_meta"], on=["session_id", "user_client_id"], validate="many_to_one")
    carts = carts.sort_values(["user_client_id", "session_start_ts", "sku"])
    carts["repeat"] = carts.duplicated(["user_client_id", "sku"])
    metrics: dict[str, int | float] = {"repeat_target_rows": int(carts["repeat"].sum()),
                                      "new_target_rows": int((~carts["repeat"]).sum())}
    fractions = carts.groupby("split")["repeat"].mean().reindex(["train", "val", "test"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor="#FFFFFF")
    fig.subplots_adjust(bottom=.22, top=.83, wspace=.35)
    axes[0].bar(range(3), fractions, color=COLORS[0], label="Повторные")
    axes[0].bar(range(3), 100 - fractions, bottom=fractions, color=COLORS[1], label="Впервые в данных")
    axes[0].set_xticks(range(3), ["Обучение", "Валидация", "Тест"])
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.11), fontsize=9)
    _style_axis(axes[0], "Состав корзин", "Временная выборка", "Доля товарных позиций, %")
    for i, persona in enumerate(personas):
        user = persona["user_client_id"]
        user_rows = carts.loc[carts["user_client_id"].eq(user)]
        train = user_rows.loc[user_rows["split"].eq("train")]
        frequency = train.groupby("sku").size().sort_values(ascending=False, kind="stable")
        sku = int(frequency.index[0])
        # Для регулярного профиля рисуем именно SKU, по которому он отобран.
        if persona["title"] == "Регулярное повторение товара":
            cycles = regular_cycles(carts.loc[carts["split"].eq("train")])
            sku = int(cycles.loc[user].index[0])
        dates = user_rows.loc[user_rows["sku"].eq(sku), "session_start_ts"]
        axes[1].plot(dates, np.full(len(dates), i), marker="o", markersize=4, color=COLORS[i % 4], linewidth=1)
        intervals = train.loc[train["sku"].eq(sku), "session_start_ts"].diff().dt.total_seconds().div(86400).dropna()
        metrics.update({f"persona_{i + 1}_user_id": int(user), f"persona_{i + 1}_trace_sku": sku,
                        f"persona_{i + 1}_train_cart_visits": int(train["session_id"].nunique()),
                        f"persona_{i + 1}_all_visits": len(persona["visits"]),
                        f"persona_{i + 1}_train_median_days": float(intervals.median()) if len(intervals) else 0.0})
    axes[1].axvline(pd.Timestamp(val_start), color="#B85D43", linestyle="--", linewidth=1)
    axes[1].set_yticks(range(len(personas)), [f"Профиль {i + 1}" for i in range(len(personas))])
    axes[1].set_ylim(-.5, len(personas) - .5)
    ticks = pd.date_range(carts["session_start_ts"].min().normalize(), carts["session_start_ts"].max(), freq="15D")
    axes[1].set_xticks(ticks, [d.strftime("%d.%m") for d in ticks], rotation=35, ha="right")
    _style_axis(axes[1], "Повторы выбранного товара", "Дата 2024 года\nПунктир — начало валидации", "Реальные профили")
    fig.suptitle("Повторные добавления и история демонстрационных профилей", fontsize=13, fontweight="bold", color="#1F2328")
    _save_plot(fig, report_dir / "plot_2.png")
    for split in ("train", "val", "test"):
        metrics[f"{split}_repeat_pct"] = float(fractions[split])
    return metrics


def run_u1_experiments(args: argparse.Namespace) -> None:
    """Перестраивает пять артефактов данных и четыре файла отчета без синтетической подмены."""
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    print("Чтение и очистка реальных событий...", flush=True)
    events, catalog, inventory = load_raw_data(args.raw_dir, args.sample_mod, args.sample_rem)
    tables = build_tables(events, catalog, val_start=args.val_start, test_start=args.test_start,
                          observation_start=inventory["date"].min(), observation_end=inventory["date"].max() + pd.Timedelta(days=1))
    meta = tables["sessions_meta"]
    if set(meta["split"]) != {"train", "val", "test"}:
        raise ValueError("Для отчета нужны непустые train, val и test; проверьте границы и выборку.")
    personas = select_personas(meta, tables["session_targets"], catalog)
    save_artifacts(tables, personas, args.processed_dir)
    metrics: dict[str, int | float] = {
        "raw_files": len(inventory), "raw_rows": int(inventory["rows"].sum()),
        "raw_days": int(inventory["date"].nunique()), "sample_mod": args.sample_mod, "sample_rem": args.sample_rem,
        "sampled_raw_rows": events.attrs["sampled_raw_rows"], "invalid_sample_rows": events.attrs["removed_invalid_rows"],
        "clean_events": len(events), "processed_events": len(tables["events_sessionized"]),
        "users": int(events["user_client_id"].nunique()), "sessions": len(meta),
        "target_rows": len(tables["session_targets"]), "catalog_skus": len(catalog), "personas": len(personas),
        "gap_minutes": 60, "excluded_boundary_sessions": meta.attrs["excluded_boundary_sessions"],
        "cart_add_catalog_coverage_pct": float(events.loc[events["is_cart_add"].eq(1), "sku"].isin(catalog["sku"]).mean() * 100),
    }
    for action, count in events["action_type"].value_counts().items():
        metrics[f"events_{action}"] = int(count)
    for split in ("train", "val", "test"):
        metrics[f"{split}_sessions"] = int(meta["split"].eq(split).sum())
    print("Проверка поиска и построение графиков...", flush=True)
    search = CatalogSearcher(catalog)
    for query in ("молоко", "ХЛЕБ", "сыр", "мед"):
        result = search.search(query, limit=20)
        if not result:
            raise ValueError(f"Поиск не нашел контрольный запрос {query!r}.")
        metrics[f"search_{query.casefold()}_results"] = len(result)
    metrics.update(compare_thresholds(events, args.val_start, report_dir))
    metrics.update(analyze_baskets(tables, personas, report_dir, args.val_start))
    (report_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    descriptions = "\n".join(
        f"- Профиль {i + 1}, {p['user_client_id']}: {p['title'].lower()}, "
        f"корзин на train: {metrics[f'persona_{i + 1}_train_cart_visits']}."
        for i, p in enumerate(personas))
    summary = f"""# U1 — данные и профили, спринт 2

## 1. Задача и метод
Очистка логов, сессионизация, временное разбиение, поиск SKU. Группа user_id % {args.sample_mod} == {args.sample_rem}. Пороги 15/30/60/120 сравнены на train; 60 минут — рабочая гипотеза. При 60/120 мин: визитов >2 ч — {metrics['gap_60_over_two_hours_pct']:.2f}/{metrics['gap_120_over_two_hours_pct']:.2f}%, медиана корзины — {metrics['gap_60_cart_median']:.0f}/{metrics['gap_120_cart_median']:.0f} SKU.

## 2. Параметры и результаты
| Показатель | Значение |
|---|---:|
| Исходные события / дни | {metrics['raw_rows']} / {metrics['raw_days']} |
| Очищенные события / пользователи | {len(events)} / {metrics['users']} |
| Сессии train / val / test | {metrics['train_sessions']} / {metrics['val_sessions']} / {metrics['test_sessions']} |
| Исключенные пограничные сессии | {metrics['excluded_boundary_sessions']} |
| Начало val / test | {args.val_start} / {args.test_start} |
| Каталог: SKU / покрытие добавлений | {len(catalog)} / {metrics['cart_add_catalog_coverage_pct']:.2f}% |

{descriptions}

## 3. Три тезиса для слайда
1. Временные границы учитывают завершение целого визита и таймаут.
2. Профили отобраны по train, без будущих корзин.
3. Повторы относительно прошлых визитов, train/val/test: {metrics['train_repeat_pct']:.1f}/{metrics['val_repeat_pct']:.1f}/{metrics['test_repeat_pct']:.1f}%.

## 4. Ограничения и следующий шаг
Наблюдаем добавления; qty=1 означает присутствие SKU. Для прогноза визита i использовать visits[:i-1]. Профили иллюстративные. История до марта неизвестна. Выборка размещается в RAM. Далее: проверить порог на других группах, согласовать часовой пояс.
"""
    if len(summary.split()) > 250:
        raise ValueError(f"Отчет превышает 250 слов: {len(summary.split())}.")
    (report_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"Готово: {len(events):,} событий, {len(meta):,} сессий, {len(personas)} профиля; отчет {report_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    """Читает параметры воспроизводимого запуска из командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports/s2/u1")
    parser.add_argument("--sample-mod", type=int, default=100)
    parser.add_argument("--sample-rem", type=int, default=17)
    parser.add_argument("--val-start", default="2024-05-01")
    parser.add_argument("--test-start", default="2024-05-16")
    return parser.parse_args()


if __name__ == "__main__":
    run_u1_experiments(parse_args())
