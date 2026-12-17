"""Проверки эксперимента U3 на контрольных парах и синтетических визитах."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image

from experiments.u3_s3 import count_pairs, measure_predictions, run_experiment, write_report
from src.contracts import CONTRACT_SCHEMAS, generate_synthetic_benchmark


class ExperimentTest(unittest.TestCase):
    """Проверяет состав знаменателей, результат фильтра и причины на карточках."""

    def setUp(self) -> None:
        """У пары 10 и 11 лидер идет вторым. Категория 2 не участвует в проверке пар."""
        self.features = pd.DataFrame(
            [(1, 42, sku, 1, 0, 0, 0, 0.5, 0) for sku in range(10, 16)],
            columns=CONTRACT_SCHEMAS["features_df"],
        ).assign(
            feat_sku_category_id=[0, 0, 1, 1, 2, 2],
            feat_sku_semantic_group=[1, 1, 2, 3, 4, 5],
            feat_u2s_category_cooccurrence=[0.02, 0.01, 0.8, 0.9, 0.4, 0.5],
            feat_u2s_search_hits=[1, 0, 0, 0, 1, 0],
            feat_u2s_favorite_count=[0, 1, 0, 0, 0, 0],
        )
        self.ranked = self.features[["session_id", "user_client_id", "sku", "is_new_item"]].assign(
            rank=[2, 1, 3, 4, 5, 6],
            pred_prob=[0.8, 0.9, 0.7, 0.6, 0.5, 0.4],
            selected_for_draft=[1, 1, 1, 1, 0, 0],
        )

    def test_only_the_leader_and_both_complements_count_as_success(self) -> None:
        """Две оставшиеся замены, проигравший или потерянный комплемент снижают результат."""
        for kept, leaders, complements in (
            ({11, 12, 13}, 1, 1),
            ({10, 12, 13}, 0, 1),
            ({10, 11, 12}, 0, 0),
            (set(), 0, 0),
        ):
            with self.subTest(kept=kept):
                counts = count_pairs(self.ranked.assign(selected_for_draft=1), self.features, kept)
                self.assertEqual(counts["substitute_pairs"], 1)
                self.assertEqual(counts["complement_pairs"], 1)
                self.assertEqual(counts["substitute_leaders"], leaders)
                self.assertEqual(counts["complements_kept"], complements)

    def test_counts_only_returned_cards_in_both_blocks(self) -> None:
        """Из двух поисковых карточек остается одна, в черновике есть избранное."""
        metrics = measure_predictions(self.ranked, self.features)
        self.assertEqual(metrics["substitute_suppression_rate"], 1.0)
        self.assertEqual(metrics["complement_retention_rate"], 1.0)
        self.assertEqual(metrics["draft_cards"], 3)
        self.assertEqual(metrics["explore_cards"], 2)
        self.assertEqual(metrics["reason_search"], 1)
        self.assertEqual(metrics["reason_favorite"], 1)
        self.assertEqual(metrics["reason_habit"], 3)
        self.assertEqual(metrics["draft_interest_reasons"], 1)
        self.assertEqual(metrics["explore_interest_reasons"], 1)
        self.assertAlmostEqual(metrics["interest_reason_share"], 2 / 5)

    def test_partial_pairs_have_no_rate(self) -> None:
        """Одиночные товары на входе не позволяют оценить фильтр."""
        ranked = self.ranked.assign(selected_for_draft=[1, 0, 0, 1, 1, 1])
        metrics = measure_predictions(ranked, self.features)
        self.assertEqual(metrics["substitute_pairs"], 0)
        self.assertEqual(metrics["complement_pairs"], 0)
        self.assertNotIn("substitute_suppression_rate", metrics)
        self.assertNotIn("complement_retention_rate", metrics)

    def test_new_items_with_search_are_separate_from_reason_tags(self) -> None:
        """Поиск знакомого товара и фоновый просмотр не входят в число новинок с поиском."""
        new_items = [0, 0, 1, 0, 1, 1]
        features = self.features.assign(
            is_new_item=new_items,
            source_search=[0, 0, 1, 1, 1, 0],
            feat_u2s_search_hits=[0, 0, 1, 1, 1, 0],
            feat_u2s_view_count=[0, 0, 5, 0, 4, 1],
            feat_u2s_favorite_count=0,
        )
        metrics = measure_predictions(self.ranked.assign(is_new_item=new_items), features)
        self.assertEqual(metrics["reason_search"], 3)
        self.assertEqual(metrics["reason_view"], 1)
        self.assertEqual(metrics["draft_new_search"], 1)
        self.assertEqual(metrics["explore_new_search"], 1)

    def test_same_sku_in_different_categories_across_visits(self) -> None:
        """Во втором визите другая категория разделяет пару 10 и 11."""
        second = self.features.assign(session_id=2, feat_sku_category_id=[0, 3, 1, 1, 2, 2])
        metrics = measure_predictions(
            pd.concat([self.ranked, self.ranked.assign(session_id=2)]),
            pd.concat([self.features, second]),
        )
        self.assertEqual(metrics["substitute_pairs"], 1)
        self.assertEqual(metrics["complement_pairs"], 2)
        self.assertEqual(metrics["draft_cards"], 7)

    def test_rates_fall_when_the_filter_is_wrong(self) -> None:
        """Перестановка признаков во втором визите дает по одной ошибке каждого типа."""
        second = self.features.assign(
            session_id=2,
            feat_sku_semantic_group=[1, 2, 3, 3, 4, 5],
            feat_u2s_category_cooccurrence=0.01,
        )
        metrics = measure_predictions(
            pd.concat([self.ranked, self.ranked.assign(session_id=2)]),
            pd.concat([self.features, second]),
        )
        self.assertEqual(metrics["substitute_suppression_rate"], 0.5)
        self.assertEqual(metrics["complement_retention_rate"], 0.5)

    def test_metrics_are_reproducible_flat_and_finite(self) -> None:
        """Проверяет два запуска U4 и U3 на одной небольшой выборке."""
        metrics = run_experiment(35, 8, seed=42)
        self.assertEqual(metrics, run_experiment(35, 8, seed=42))
        for key, value in metrics.items():
            with self.subTest(key=key):
                self.assertIn(type(value), (int, float))
                self.assertTrue(math.isfinite(value))
        self.assertEqual(json.loads(json.dumps(metrics, allow_nan=False)), metrics)
        _, test, _ = generate_synthetic_benchmark(35, 8, seed=42)
        self.assertGreater(metrics["control_substitute_pairs"], 0)
        total = metrics["s6_draft_cards"] + metrics["s6_explore_cards"]
        self.assertEqual(total + metrics["s6_substitute_leaders"], len(test))
        self.assertEqual(sum(v for key, v in metrics.items() if key.startswith("s6_reason_")), total)

    def test_report_contains_three_reproducible_files(self) -> None:
        """Проверяет запись чисел, ограничение объема и читаемость иллюстрации."""
        metrics = run_experiment(35, 8, seed=42)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_report(metrics, path)
            files = {f.name: f.read_bytes() for f in path.iterdir()}
            self.assertEqual(files.keys(), {"metrics.json", "summary.md", "plot_1.png"})
            self.assertEqual(json.loads(files["metrics.json"]), metrics)
            self.assertLessEqual(len(files["summary.md"].decode().split()), 250)
            with Image.open(path / "plot_1.png") as plot:
                self.assertEqual(plot.format, "PNG")
                self.assertAlmostEqual(plot.info["dpi"][0], 200, places=1)
                plot.verify()
            write_report(metrics, path)
            self.assertEqual(files, {f.name: f.read_bytes() for f in path.iterdir()})
