"""Проверка фильтра U3 и причин рекомендаций на синтетических данных U4."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from src.contracts import generate_synthetic_benchmark
from src.explainer import CartExplainer
from src.modeling_and_eval import CartRanker


Metrics = dict[str, int | float]
INTEREST = {"search", "view", "click", "favorite"}
REASON_LABELS = {
    "habit": "История\nпокупок",
    "cycle": "Цикл\nпокупок",
    "popular": "Часто\nпокупают",
    "search": "Поиск",
    "view": "Просмотр",
    "click": "Переход",
    "favorite": "Избранное",
    "model_score": "Прогноз",
}


def count_pairs(ranked: pd.DataFrame, features: pd.DataFrame, kept: set[int]) -> Counter[str]:
    """Сравнивает входные пары генератора с итоговым черновиком одного визита."""
    selected = ranked.loc[ranked["selected_for_draft"] == 1].sort_values(["rank", "sku"])
    category = features.set_index("sku")["feat_sku_category_id"].to_dict()
    substitutes = [sku for sku in selected["sku"] if category[sku] == 0]
    complements = [sku for sku in selected["sku"] if category[sku] == 1]

    counts: Counter[str] = Counter(
        substitute_pairs=0, substitute_leaders=0, complement_pairs=0, complements_kept=0
    )
    if len(substitutes) == 2:
        counts["substitute_pairs"] = 1
        counts["substitute_leaders"] = int(kept.intersection(substitutes) == {substitutes[0]})
    if len(complements) == 2:
        counts["complement_pairs"] = 1
        counts["complements_kept"] = int(kept.issuperset(complements))
    return counts


def measure_predictions(ranked: pd.DataFrame, features: pd.DataFrame, *, reasons: bool = True) -> Metrics:
    """Проверяет пары в черновике и при необходимости считает причины в обоих блоках."""
    counts: Counter[str] = Counter()
    explainer = CartExplainer()
    keys = ["session_id", "user_client_id"]
    visits = features.groupby(keys, sort=False)
    for key, predictions in ranked.groupby(keys, sort=False):
        visit = visits.get_group(key)
        # Один SKU в разных визитах генератора может относиться к разным категориям.
        catalog = visit[["sku"]].assign(
            sku_name="Товар " + visit["sku"].astype(str),
            category=visit["feat_sku_category_id"].astype(str),
        )
        cart = explainer.format_cart_output(predictions, visit, catalog)
        kept = {int(card["sku"]) for card in cart["draft"]}
        counts.update(count_pairs(predictions, visit, kept))
        if reasons:
            new_search = set(visit.loc[(visit["is_new_item"] == 1) & (visit["source_search"] == 1), "sku"])
            for block, cards in cart.items():
                tags = [str(card["reason_tag"]) for card in cards]
                counts[f"{block}_cards"] += len(tags)
                counts[f"{block}_interest_reasons"] += sum(tag in INTEREST for tag in tags)
                counts[f"{block}_new_search"] += sum(card["sku"] in new_search for card in cards)
                counts.update(f"reason_{tag}" for tag in tags)

    metrics: Metrics = dict(counts)
    if counts["substitute_pairs"]:
        metrics["substitute_suppression_rate"] = counts["substitute_leaders"] / counts["substitute_pairs"]
    if counts["complement_pairs"]:
        metrics["complement_retention_rate"] = counts["complements_kept"] / counts["complement_pairs"]
    total = counts["draft_cards"] + counts["explore_cards"]
    if total:
        by_interest = counts["draft_interest_reasons"] + counts["explore_interest_reasons"]
        metrics["interest_reason_share"] = by_interest / total
    return metrics


def run_experiment(n_train: int = 420, n_test: int = 240, seed: int = 42) -> Metrics:
    """Сравнивает этап 2 без фильтра U4 и обычную выдачу этапа 6 на тех же визитах."""
    train, test, _ = generate_synthetic_benchmark(n_train, n_test, seed=seed)
    features = test.drop(columns="target")
    control = CartRanker(
        model_type="time_decay", sizing_strategy="fixed_k", fixed_k=6, resolve_substitutes=False
    ).fit(train)
    standard = CartRanker(
        model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True, include_exploration=True
    ).fit(train)
    metrics: Metrics = {"train_sessions": n_train, "test_sessions": n_test, "seed": seed}
    for stage, ranker in (("control", control), ("s6", standard)):
        measurements = measure_predictions(ranker.predict_and_size(features), features, reasons=stage == "s6")
        metrics.update({f"{stage}_{key}": value for key, value in measurements.items()})
    return metrics


def _percent(share: float) -> str:
    """Форматирует долю с десятичной запятой."""
    return f"{share * 100:.1f}".replace(".", ",") + " %"


def _summary(m: Metrics) -> str:
    """Описывает контроль и основную выдачу с явными знаменателями."""

    def result(hits: float, pairs: float) -> str:
        """Не приписывает фильтру успех, когда проверять нечего."""
        return f"{hits} из {pairs} ({_percent(hits / pairs)})" if pairs else "нет входных пар"

    control_sub = result(m["control_substitute_leaders"], m["control_substitute_pairs"])
    control_comp = result(m["control_complements_kept"], m["control_complement_pairs"])
    s6_sub = result(m["s6_substitute_leaders"], m["s6_substitute_pairs"])
    s6_comp = result(m["s6_complements_kept"], m["s6_complement_pairs"])
    total = m["s6_draft_cards"] + m["s6_explore_cards"]
    interest = m["s6_draft_interest_reasons"] + m["s6_explore_interest_reasons"]
    s6_note = (
        f"На этапе 6 для проверки осталось {m['s6_substitute_pairs']} пар."
        if m["s6_substitute_pairs"]
        else "На этапе 6 в черновик до обработки U3 не попало ни одной полной пары субститутов."
    )
    return f"""# U3. Фильтр замен и причины рекомендаций

## 1. Задача и метод

Проверяем, убирает ли CartExplainer дубли и сохраняет ли товары, которые покупают вместе.
На синтетических данных U4 (seed={m['seed']}) используем {m['train_sessions']} визитов для обучения и {m['test_sessions']} для проверки.
В контроле (этап 2) U4 выбирает до шести товаров по давности и частоте покупок без фильтрации дублей.
На этапе 6 U4 сам фильтрует замены и учитывает интерес (Exploration).

## 2. Результаты

Учитываем пару, только если оба товара вошли в черновик до обработки U3.

| Результат U3 | Контроль | Этап 6 |
|---|---:|---:|
| Из пары субститутов остался только лидер по рангу | {control_sub} | {s6_sub} |
| Сохранились оба комплемента | {control_comp} | {s6_comp} |

## 3. Три тезиса для слайда

1. В контроле U3 убрал {m['control_substitute_leaders']} дублей. {s6_note}
2. На этапе 6 поиск и просмотр объясняют {interest} из {total} карточек ({_percent(m['s6_interest_reason_share'])}).
   Поиск объясняет {m.get('s6_reason_search', 0)} карточек, просмотр без поиска еще {m.get('s6_reason_view', 0)}.
3. Новые товары с сигналом интереса (is_new_item=1 и source_search=1) считаем отдельно.
   В черновике их {m['s6_draft_new_search']} из {m['s6_draft_cards']}, в рекомендациях {m['s6_explore_new_search']} из {m['s6_explore_cards']}.

## 4. Ограничения и следующий шаг

В генераторе нет переходов и добавлений в избранное. Для проверки этих объяснений и фильтра
нужны реальные визиты с разметкой замен и совместных покупок.
"""


def _plot(m: Metrics, path: Path) -> None:
    """Слева сравнивает пары в контроле, справа показывает причины в выдаче этапа 6."""
    blue, gray, green = "#2B4C7E", "#52525B", "#4A7C59"
    fig = Figure(figsize=(10, 5), facecolor="#FFFFFF")
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.62))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.28, wspace=0.32)

    for ax, title, ylabel in (
        (left, "Проверка фильтра U3", "Доля входных пар, %"),
        (right, "Причины показа на этапе 6", "Доля всех карточек, %"),
    ):
        ax.set_title(title, fontsize=13, fontweight="bold", color="#1F2328", pad=15)
        ax.set_ylabel(ylabel, fontsize=11, color=gray)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(gray)
        ax.tick_params(colors=gray, labelsize=10, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7EB", alpha=0.8)

    pairs = [
        (m["control_substitute_leaders"], m["control_substitute_pairs"]),
        (m["control_complements_kept"], m["control_complement_pairs"]),
    ]
    left.set_ylim(0, 120)
    left.set_yticks([0, 25, 50, 75, 100])
    left.set_xticks([0, 1], ["Только лидер\nиз пары замен", "Сохранены оба\nкомплемента"])
    for x, (hits, total) in enumerate(pairs):
        share = hits / total if total else 0
        label = f"{_percent(share)}\n{hits} из {total}" if total else "Нет пар"
        left.bar(x, share * 100, width=0.56, color=blue)
        left.text(x, share * 100 + 3, label, ha="center", color=blue, fontsize=10, fontweight="bold")

    total = m["s6_draft_cards"] + m["s6_explore_cards"]
    tags = [tag for tag in REASON_LABELS if m.get(f"s6_reason_{tag}", 0)]
    shares = [m[f"s6_reason_{tag}"] / total for tag in tags]
    right.set_ylim(0, 125 * max(shares))
    right.set_xticks(range(len(tags)), [REASON_LABELS[tag] for tag in tags])
    for x, (tag, share) in enumerate(zip(tags, shares)):
        color = green if tag in INTEREST else gray
        label = f"{_percent(share)}\n{m[f's6_reason_{tag}']}"
        right.bar(x, share * 100, width=0.65, color=color)
        right.text(
            x, share * 100 + 1.3, label, ha="center", color=color, fontsize=10,
            fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )

    fig.text(0.01, 0.095, "Контроль на этапе 2 без фильтра U4.", fontsize=10, color=blue, fontweight="bold")
    fig.text(0.01, 0.04, f"Синтетические данные U4, {m['test_sessions']} визитов.", fontsize=10, color=gray)
    fig.text(
        0.45, 0.095, f"Поиск и просмотр объясняют {_percent(m['s6_interest_reason_share'])} карточек.",
        fontsize=10, color=green, fontweight="bold",
    )
    fig.text(
        0.45, 0.04, f"Новинок по интересам в черновике {m['s6_draft_new_search']}, в рекомендациях {m['s6_explore_new_search']}.",
        fontsize=10, color=gray,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")


def write_report(metrics: Metrics, directory: Path) -> None:
    """Записывает численные результаты, выводы и график в каталог отчета U3."""
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    (directory / "metrics.json").write_text(data + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(_summary(metrics), encoding="utf-8")
    _plot(metrics, directory / "plot_1.png")


if __name__ == "__main__":
    write_report(run_experiment(), Path(__file__).resolve().parents[1] / "reports" / "s3" / "u3")
