"""Проверка объяснений и фильтра замен U3 на синтетических визитах U4."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from platform import python_version

import pandas as pd
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from src.contracts import generate_synthetic_benchmark
from src.explainer import CartExplainer
from src.modeling_and_eval import CartRanker


Metrics = dict[str, int | float]
Item = tuple[int, int, int]
VISIT = ["session_id", "user_client_id"]
ITEM = ["sku", "feat_sku_category_id", "feat_sku_semantic_group"]
MIN_SUPPORT = 2
REASONS = {
    "habit": "История\nпокупок",
    "cycle": "Цикл\nпокупки",
    "search": "Поиск",
    "view": "Просмотр",
    "collab": "Покупают\nвместе",
    "popular": "Часто\nпокупают",
    "click": "Переход",
    "favorite": "Избранное",
    "model_score": "Прогноз",
}


def with_item_links(train: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Отмечает новинки, которые добавляли вместе со знакомыми товарами в train."""
    # Один и тот же номер SKU в разных визитах генератора может означать разные товары.
    bought = train.loc[train["target"].eq(1), VISIT + ITEM]
    support: Counter[tuple[Item, Item]] = Counter()
    for _, basket in bought.groupby(VISIT, sort=False):
        items = set(basket[ITEM].itertuples(index=False, name=None))
        support.update(combinations(sorted(items), 2))

    neighbors: dict[Item, set[Item]] = defaultdict(set)
    for (first, second), count in support.items():
        if count >= MIN_SUPPORT:
            neighbors[first].add(second)
            neighbors[second].add(first)

    result = features.assign(source_collab=0).reset_index(drop=True)
    for _, visit in result.groupby(VISIT, sort=False):
        history = visit.loc[visit["source_habit"].eq(1) & visit["is_new_item"].eq(0), ITEM]
        related: set[Item] = set()
        for item in history.itertuples(index=False, name=None):
            related.update(neighbors[item])
        new = visit.loc[visit["is_new_item"].eq(1), ITEM]
        linked = [i for i, item in zip(new.index, new.itertuples(index=False, name=None)) if item in related]
        result.loc[linked, ["source_collab", "source_cold"]] = [1, 0]
    return result


def measure_predictions(ranked: pd.DataFrame, features: pd.DataFrame) -> Metrics:
    """Считает причины в готовых карточках и проверяет входные пары по визитам."""
    counts: Counter[str] = Counter(substitute_pairs=0, substitute_filtered=0)
    explainer = CartExplainer()
    visits = features.groupby(VISIT, sort=False)
    for key, predictions in ranked.groupby(VISIT, sort=False):
        visit = visits.get_group(key)
        catalog = visit[["sku"]].assign(
            sku_name="Товар " + visit["sku"].astype(str),
            category=visit["feat_sku_category_id"].astype(str),
        )
        cart = explainer.format_cart_output(predictions, visit, catalog)
        for block, cards in cart.items():
            counts[f"{block}_cards"] += len(cards)
            counts.update(f"{block}_reason_{card['reason_tag']}" for card in cards)

        # В категории 0 генератор U4 задает пару замен (две марки яиц).
        selected = predictions.loc[predictions["selected_for_draft"].eq(1)].sort_values(["rank", "sku"])
        pair = visit.loc[
            visit["feat_sku_category_id"].eq(0)
            & visit["sku"].isin(selected["sku"])
            & visit["is_new_item"].eq(0)
            & visit["feat_u2s_category_cooccurrence"].between(0, 0.15, inclusive="left")
        ]
        if len(pair) == 2 and pair["feat_sku_semantic_group"].nunique() == 1:
            leader = selected.loc[selected["sku"].isin(pair["sku"]), "sku"].iloc[0]
            kept = {card["sku"] for card in cart["draft"]}
            counts["substitute_pairs"] += 1
            counts["substitute_filtered"] += int(kept.intersection(pair["sku"]) == {leader})

    metrics: Metrics = dict(counts)
    if counts["substitute_pairs"]:
        metrics["substitute_filter_rate"] = counts["substitute_filtered"] / counts["substitute_pairs"]
    for block in ("draft", "explore"):
        total = counts[f"{block}_cards"]
        for reason in REASONS:
            name = f"{block}_reason_{reason}"
            metrics[name] = counts[name]
            metrics[f"{name}_share"] = counts[name] / total if total else 0
    return metrics


def run_experiment(n_train: int = 420, n_test: int = 240, seed: int = 42) -> Metrics:
    """Сравнивает выдачу с фильтром U4 и контроль по давности и частоте покупок."""
    train, test, _ = generate_synthetic_benchmark(n_train, n_test, seed=seed)
    features = with_item_links(train, test.drop(columns="target"))
    standard = CartRanker(resolve_substitutes=True, include_exploration=True).fit(train)
    control = CartRanker(
        model_type="time_decay", sizing_strategy="fixed_k", fixed_k=6, resolve_substitutes=False
    ).fit(train)
    metrics: Metrics = {
        "train_sessions": n_train, "test_sessions": n_test, "seed": seed, "min_support": MIN_SUPPORT,
    }
    metrics.update(measure_predictions(standard.predict_and_size(features), features))
    baseline = measure_predictions(control.predict_and_size(features), features)
    metrics.update({f"control_{k}": value for k, value in baseline.items() if k.startswith("substitute_")})
    return metrics


def _percent(share: float) -> str:
    """Форматирует долю с десятичной запятой."""
    return f"{share:.1%}".replace(".", ",")


def _filter_result(m: Metrics, prefix: str = "") -> str:
    """При нулевом знаменателе оставляет долю неопределенной."""
    pairs = m[f"{prefix}substitute_pairs"]
    if not pairs:
        return "на входе U3 нет полных пар замен"
    filtered = m[f"{prefix}substitute_filtered"]
    rate = _percent(m[f"{prefix}substitute_filter_rate"])
    return f"U3 оставил только лидера в {filtered} из {pairs} пар замен ({rate})"


def _summary(m: Metrics) -> str:
    """Сводит доли по блокам и отдельно показывает контроль фильтра замен."""
    libraries = ("pandas", "numpy", "scikit-learn", "matplotlib")
    environment = ", ".join(f"{name} {version(name)}" for name in libraries)
    rows: list[str] = []
    for reason in REASONS:
        cells = []
        for block in ("draft", "explore"):
            name = f"{block}_reason_{reason}"
            cells.append(f"{m[name]} ({_percent(m[f'{name}_share'])})")
        rows.append(f"| `{reason}` | {cells[0]} | {cells[1]} |")
    table = "\n".join(rows)
    return f"""# U3. Причины рекомендаций и фильтр замен

## 1. Задача и метод

На синтетических данных U4 (seed={m['seed']}) обучаем CartRanker на {m['train_sessions']} визитах, проверяем CartExplainer на {m['test_sessions']} других.
Для Item-to-Item ищем новинку и товар из истории минимум в {m['min_support']} общих обучающих корзинах.
Сверяем SKU, категорию и группу.

## 2. Результаты

| Причина | Черновик ({m['draft_cards']}) | Рекомендации ({m['explore_cards']}) |
|---|---:|---:|
{table}

Считаем карточки после фильтра U3, пары замен только при наличии обоих товаров в исходном черновике.
В основной выдаче {_filter_result(m)}.

## 3. Три тезиса для слайда

1. Цикл покупки объясняет {_percent(m['draft_reason_cycle_share'])} карточек черновика.
2. Совместные покупки объясняют {_percent(m['explore_reason_collab_share'])} рекомендаций и {_percent(m['draft_reason_collab_share'])} черновика.
3. В контроле без фильтра U4 (топ-6 по частоте и давности) {_filter_result(m, 'control_')}.

## 4. Ограничения и следующий шаг

Связи влияют только на объяснения. Дальше проверим фильтр на реальных размеченных корзинах.

Python {python_version()}, {environment}.
Запуск из корня проекта `OMP_NUM_THREADS=1 python -m experiments.u3_s4`.
"""


def _plot(m: Metrics, path: Path) -> None:
    """Показывает причины на общей шкале и результат проверки замен."""
    blue, gray, green, orange = "#2B4C7E", "#52525B", "#4A7C59", "#B85D43"
    fig = Figure(figsize=(14.5, 5.4), facecolor="#FFFFFF")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.86, bottom=0.28, wspace=0.28)
    tags = [reason for reason in REASONS if m[f"draft_reason_{reason}"] or m[f"explore_reason_{reason}"]]
    for ax, block, title, color in (
        (left, "draft", "Черновик", blue),
        (right, "explore", "Рекомендации", green),
    ):
        total = m[f"{block}_cards"]
        ax.set_title(f"{title} ({block}), {total} карточек", fontsize=13, fontweight="bold", color="#1F2328", pad=15)
        ax.set_ylabel("Доля карточек, %", fontsize=11, color=gray)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(gray)
        ax.tick_params(colors=gray, labelsize=11, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7EB", alpha=0.8)
        ax.set_ylim(0, 70)
        ax.set_xticks(range(len(tags)), [REASONS[tag] for tag in tags])
        ax.set_xlim(-0.55, len(tags) - 0.45)

        for x, reason in enumerate(tags):
            key = f"{block}_reason_{reason}"
            share = m[f"{key}_share"]
            shade = orange if reason == "collab" else color
            ax.bar(x, share * 100, width=0.65, color=shade)
            label = f"{_percent(share)}\n{m[key]}" if m[key] else "0"
            ax.text(
                x, share * 100 + 1.1, label, ha="center", color=shade if m[key] else gray,
                fontsize=10, fontweight="bold" if m[key] else "normal",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
            )

    fig.text(
        0.055, 0.104, f"В контроле без фильтра U4 (топ-6 по частоте и давности) "
        f"{_filter_result(m, 'control_')}.", fontsize=11, fontweight="bold", color=blue,
    )
    fig.text(
        0.055, 0.042, f"В основной выдаче с фильтром U4 {_filter_result(m)}. "
        f"Расчет на {m['test_sessions']} синтетических визитах.", fontsize=10, color=gray,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")


def write_report(metrics: Metrics, directory: Path) -> None:
    """Записывает таблицу, плоский JSON и график в каталог U3."""
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(metrics, indent=2, allow_nan=False, sort_keys=True)
    (directory / "metrics.json").write_text(data + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(_summary(metrics), encoding="utf-8")
    _plot(metrics, directory / "plot_1.png")


if __name__ == "__main__":
    write_report(run_experiment(), ROOT / "reports" / "s4" / "u3")
