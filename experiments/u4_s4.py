"""
Финальный воспроизводимый скрипт экспериментов U4 для Спринта 4.
Генерирует в reports/s4/u4/:
  - plot_1.png: полная 8-этапная эволюция качества моделей (Этапы 1–8).
  - plot_2.png: калибровочная кривая градиентного бустинга и разрез метрик по когортам Cold/Warm/Heavy.
  - metrics.json: плоский словарь всех численных показателей.
  - summary.md: структурированный отчёт до 250 слов.
Также сохраняет обученную модель в data/processed/cart_ranker.pkl.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.contracts import generate_synthetic_benchmark
from src.modeling_and_eval import (
    CartRanker,
    compute_calibration_stats,
    evaluate_by_cohort,
    evaluate_predictions,
)

COLOR_PRIMARY = "#2B4C7E"    # глубокий сине-стальной
COLOR_NEUTRAL = "#52525B"    # нейтральный графитовый
COLOR_OPTIMUM = "#4A7C59"    # приглушенный шалфейно-зеленый
COLOR_ACCENT = "#B85D43"     # приглушенный терракотовый
COLOR_TEXT = "#1F2328"       # угольный
COLOR_GRID = "#E5E7EB"       # светло-серый


def _style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_NEUTRAL)
    ax.spines["bottom"].set_color(COLOR_NEUTRAL)
    ax.set_title(title, fontsize=12, fontweight="bold", color=COLOR_TEXT, pad=14)
    ax.set_xlabel(xlabel, fontsize=10.5, color=COLOR_NEUTRAL, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10.5, color=COLOR_NEUTRAL, labelpad=8)
    ax.tick_params(colors=COLOR_NEUTRAL, labelsize=8.8)
    ax.grid(axis="y", color=COLOR_GRID, alpha=0.85, linestyle="-", linewidth=0.8)


def run_u4_s4_experiments() -> None:
    project_root = Path(__file__).resolve().parents[1]
    report_dir = project_root / "reports" / "s4" / "u4"
    report_dir.mkdir(parents=True, exist_ok=True)

    train_full_df, test_df, test_targets = generate_synthetic_benchmark(
        n_train_sessions=640,
        n_test_sessions=300,
        seed=42,
    )
    uniq_s = sorted(train_full_df["session_id"].unique())
    cut = int(len(uniq_s) * 0.75)
    train_df = train_full_df[train_full_df["session_id"].isin(set(uniq_s[:cut]))].copy()
    val_df = train_full_df[train_full_df["session_id"].isin(set(uniq_s[cut:]))].copy()

    stages = [
        ("s1_last_cart", "Э1\nПовтор\nкорзины", dict(model_type="last_cart", sizing_strategy="fixed_k", fixed_k=6)),
        ("s2_time_decay", "Э2\nTime-\nDecay", dict(model_type="time_decay", sizing_strategy="fixed_k", fixed_k=6)),
        ("s3_boost_cycles", "Э3\nБустинг\n(Циклы)", dict(model_type="ml_boosting", sizing_strategy="fixed_k", fixed_k=6)),
        ("s4_boost_dyn_k", "Э4\nДинам.\nразмер", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility")),
        ("s5_boost_subst", "Э5\nФильтр\nдублей", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True)),
        ("s6_boost_explore", "Э6\nПоиск/\nПросм.", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True, include_exploration=True)),
        ("s7_boost_collab", "Э7\nItem2\nItem", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True, include_exploration=True, include_collab=True)),
        ("s8_boost_calib_cohort", "Э8\nКалибр.\nКогорты", dict(model_type="ml_boosting", sizing_strategy="dynamic_utility", resolve_substitutes=True, include_exploration=True, include_collab=True, use_calibration=True, use_cohort_thresholds=True)),
    ]

    records: list[dict[str, float | str]] = []
    flat_metrics: dict[str, float] = {}
    final_ranker: CartRanker | None = None
    final_preds: pd.DataFrame | None = None
    uncalib_preds: pd.DataFrame | None = None

    for key, label, kw in stages:
        ranker = CartRanker(**kw).fit(train_df, val_df)
        preds = ranker.predict_and_size(test_df)
        m = evaluate_predictions(preds, test_targets, test_df)
        records.append({"key": key, "label": label, **m})
        for mk, mv in m.items():
            flat_metrics[f"{key}_{mk}"] = mv
        if key == "s8_boost_calib_cohort":
            final_ranker = ranker
            final_preds = preds
            uncalib_preds = ranker.predict_and_size(test_df, apply_calibrator=False)

    assert final_ranker is not None and final_preds is not None and uncalib_preds is not None
    final_ranker.save(project_root / "data" / "processed" / "cart_ranker.pkl")

    stages_df = pd.DataFrame(records)

    # plot_1.png: Полная 8-этапная лестница
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.25)
    x = np.arange(len(stages_df))
    w = 0.36

    b_acc = axes[0].bar(x - w / 2, stages_df["acceptance_rate"] * 100, w, color=COLOR_PRIMARY, label="Acceptance Rate (%)")
    axes[0].bar(x + w / 2, stages_df["rejection_rate"] * 100, w, color=COLOR_ACCENT, label="Rejection Rate (%)")
    _style_axis(axes[0], "Точность (Acceptance) и доля лишнего (Rejection)", "Этап разработки модели", "Доля черновика (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages_df["label"], fontsize=8.3)
    axes[0].set_ylim(0, 96)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2)

    for b in b_acc:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.3, f"{b.get_height():.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=COLOR_PRIMARY)

    sav_colors = [COLOR_NEUTRAL, COLOR_NEUTRAL, COLOR_PRIMARY, COLOR_PRIMARY, COLOR_PRIMARY, COLOR_PRIMARY, COLOR_OPTIMUM, COLOR_OPTIMUM]
    b_sav = axes[1].bar(x, stages_df["net_saved_actions"], width=0.46, color=sav_colors)
    _style_axis(axes[1], "Чистая экономия действий (Этапы 1–8)", "Этап разработки модели", "Сэкономлено действий на визит (3·Hit − 1·Reject)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stages_df["label"], fontsize=8.3)
    axes[1].set_ylim(0, max(stages_df["net_saved_actions"]) * 1.24)
    for b in b_sav:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"+{b.get_height():.2f}", ha="center", fontsize=8.1, fontweight="bold", color=COLOR_TEXT)

    fig.savefig(report_dir / "plot_1.png", dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # plot_2.png: Калибровка вероятностей и метрики по когортам Cold/Warm/Heavy
    cal_before = compute_calibration_stats(uncalib_preds, test_df, n_bins=8)
    cal_after = compute_calibration_stats(final_preds, test_df, n_bins=8)
    cohort_df = evaluate_by_cohort(final_preds, test_targets, test_df)

    flat_metrics["brier_before_calibration"] = cal_before["brier"]
    flat_metrics["brier_after_calibration"] = cal_after["brier"]
    for row in cohort_df.itertuples(index=False):
        c_tag = row.cohort.split()[0].lower()
        flat_metrics[f"cohort_{c_tag}_acceptance"] = float(row.acceptance_rate)
        flat_metrics[f"cohort_{c_tag}_recall"] = float(row.recall)
        flat_metrics[f"cohort_{c_tag}_saved_actions"] = float(row.net_saved_actions)

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.28)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color=COLOR_GRID, linewidth=1.6, label="Идеальная калибровка")
    axes[0].plot(cal_before["prob_pred"], cal_before["prob_true"], marker="s", color=COLOR_NEUTRAL, linewidth=2.0, label=f"До калибровки (Brier = {cal_before['brier']:.4f})")
    axes[0].plot(cal_after["prob_pred"], cal_after["prob_true"], marker="o", color=COLOR_PRIMARY, linewidth=2.2, label=f"После изотонич. (Brier = {cal_after['brier']:.4f})")
    _style_axis(axes[0], "Калибровка вероятностей градиентного бустинга", "Предсказанная вероятность", "Фактическая доля добавлений")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=9.0, loc="upper left")

    cx = np.arange(len(cohort_df))
    cw = 0.26
    bc1 = axes[1].bar(cx - cw, cohort_df["acceptance_rate"] * 100, cw, color=COLOR_PRIMARY, label="Acceptance (%)")
    bc2 = axes[1].bar(cx, cohort_df["recall"] * 100, cw, color=COLOR_OPTIMUM, label="Cart Recall (%)")
    bc3 = axes[1].bar(cx + cw, cohort_df["rejection_rate"] * 100, cw, color=COLOR_ACCENT, label="Rejection (%)")
    _style_axis(axes[1], "Метрики по когортам активности (Этап 8)", "Когорта пользователя (история визитов)", "Доля (%)")
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cohort_df["cohort"].tolist(), fontsize=9.8)
    axes[1].set_ylim(0, 102)
    axes[1].legend(frameon=False, fontsize=8.8, loc="upper center", ncol=3)
    for bars_grp in (bc1, bc2):
        for b in bars_grp:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=COLOR_TEXT)

    fig.savefig(report_dir / "plot_2.png", dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    (report_dir / "metrics.json").write_text(json.dumps(flat_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    s1, s6, s7, s8 = records[0], records[5], records[6], records[7]
    summary_md = f"""# Отчёт U4 — Спринт 4: 8 этапов эволюции модели, калибровка и когорты

## 1. Задача и метод
Завершена 8-этапная эволюция градиентного бустинга (`HistGradientBoostingClassifier`) на контрольной выборке (`seed=42`, строгое разделение `train`/`val`/`test`): добавлен коллаборативный признак `Item-to-Item` (`feat_u2s_collab_score`, Этап 7), изотоническая калибровка вероятностей и когортная адаптация порогов для `Cold`, `Warm` и `Heavy` (Этап 8).

## 2. Итоговые показатели (Этапы 1, 6–8)
| Этап | Acceptance | Rejection | Дубли-субст. | Exploration Hit | Cart Recall | Экономия |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Э1. Повтор корзины | {s1['acceptance_rate']:.1%} | {s1['rejection_rate']:.1%} | {s1['substitute_dup_rate']:.1%} | {s1['exploration_hit_rate']:.1%} | {s1['recall']:.1%} | +{s1['net_saved_actions']:.2f} |
| Э6. + Поиск/Просм. | {s6['acceptance_rate']:.1%} | {s6['rejection_rate']:.1%} | {s6['substitute_dup_rate']:.1%} | {s6['exploration_hit_rate']:.1%} | {s6['recall']:.1%} | +{s6['net_saved_actions']:.2f} |
| Э7. + Item-to-Item | {s7['acceptance_rate']:.1%} | {s7['rejection_rate']:.1%} | {s7['substitute_dup_rate']:.1%} | {s7['exploration_hit_rate']:.1%} | {s7['recall']:.1%} | +{s7['net_saved_actions']:.2f} |
| **Э8. + Калибр. и когорты** | **{s8['acceptance_rate']:.1%}** | **{s8['rejection_rate']:.1%}** | **{s8['substitute_dup_rate']:.1%}** | **{s8['exploration_hit_rate']:.1%}** | **{s8['recall']:.1%}** | **+{s8['net_saved_actions']:.2f}** |

## 3. Ключевые выводы
1. **Эффект Item-to-Item (Этап 7):** экономия действий выросла с +{s6['net_saved_actions']:.2f} до **+{s7['net_saved_actions']:.2f}**, полнота корзины — до **{s7['recall']:.1%}**.
2. **Калибровка (Этап 8):** `Brier Score` составил **{cal_before['brier']:.4f}** до и **{cal_after['brier']:.4f}** после изотонической калибровки на `val`.
3. **Когортная адаптация:** строгий порог для `Cold` и расширенный лимит для `Heavy` довели итоговую точность до **{s8['acceptance_rate']:.1%}** при экономии **+{s8['net_saved_actions']:.2f}** кликов.

## 4. Ограничения
Расчёт выполнен на контрольной синтетической выборке для воспроизводимой проверки этапов 1–8; финальная онлайн-оценка требует A/B-теста на реальном трафике Ozon Fresh.
"""
    wc = len(summary_md.split())
    if wc > 250:
        raise ValueError(f"summary.md превысил 250 слов: {wc}")
    (report_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(f"Готово! Артефакты U4 сохранены в {report_dir} (слов в summary: {wc})")


if __name__ == "__main__":
    run_u4_s4_experiments()
