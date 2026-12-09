import json
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.contracts import CONTRACT_SCHEMAS
from src.explainer import CartExplainer


class CartExplainerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.explainer = CartExplainer()
        self.ranked = pd.DataFrame(
            [(11, 42, 101, 0.84, 1, 0, 1)],
            columns=CONTRACT_SCHEMAS["ranked_predictions_df"],
        )
        self.features = pd.DataFrame(
            [(11, 42, 101, 0, 0, 0, 0, 0.50, 0)],
            columns=CONTRACT_SCHEMAS["features_df"],
        )
        self.catalog = pd.DataFrame(
            [(101, "Молоко", "Молочные продукты")],
            columns=CONTRACT_SCHEMAS["sku_catalog_clean"],
        )

    def test_orders_and_deduplicates_output_with_reason_priority(self) -> None:
        ranked = pd.DataFrame(
            [
                (11, 42, 105, 0.65, 2, 0, 1),
                (11, 42, 108, 0.93, 1, 1, 0),
                (11, 42, 104, 0.32, 3, 1, 0),
                (11, 42, 102, 0.57, 3, 0, 1),
                (11, 42, 101, 0.84, 2, 0, 1),
                (11, 42, 109, 0.10, 5, 1, 0),
                (11, 42, 103, 0.46, 2, 0, 0),
                (11, 42, 106, 0.16, 4, 1, 0),
            ],
            columns=CONTRACT_SCHEMAS["ranked_predictions_df"],
        )
        features = pd.DataFrame(
            [
                (103, 0, 0, 1, 0.40, 1),
                (105, 1, 0, 1, 1.55, 1),
                (101, 1, 1, 1, 1.00, 1),
                (102, 0, 0, 0, 0.40, 0),
                (109, 0, 0, 0, 0.40, 0),
                (106, 0, 0, 0, 1.56, 0),
                (104, 0, 0, 1, 0.79, 0),
                (108, 0, 0, 0, 0.40, 0),
            ],
            columns=[
                "sku", "source_habit", "source_search", "source_cold",
                "feat_cycle_maturity",
                "feat_u2s_last_cart",
            ],
        ).assign(session_id=11, user_client_id=42, source_collab=0, candidate_raw_score=0.5, is_new_item=0)
        catalog = pd.DataFrame(
            [
                (103, "Молоко пастеризованное", "Напитки"),
                (101, "Молоко пастеризованное", "Молочные продукты"),
                (102, "  МОЛОКО   пастеризованное ", "молочные продукты"),
                (104, "Яблоко", "Фрукты"),
                (108, "Молоко\tпастеризованное", "  МОЛОЧНЫЕ ПРОДУКТЫ "),
                (105, "Творог", "Молочные продукты"),
                (109, " хлеб ", "Выпечка"),
                (106, "Хлеб", "Выпечка"),
            ],
            columns=CONTRACT_SCHEMAS["sku_catalog_clean"],
        )
        snapshots = [frame.copy(deep=True) for frame in (ranked, features, catalog)]

        result = self.explainer.format_cart_output(ranked, features, catalog)

        fields = ("sku", "sku_name", "category", "pred_prob", "reason_tag")
        expected = {
            "draft": [
                (101, "Молоко пастеризованное", "Молочные продукты", 0.84, "search"),
                (105, "Творог", "Молочные продукты", 0.65, "cycle"),
            ],
            "explore": [
                (103, "Молоко пастеризованное", "Напитки", 0.46, "habit"),
                (104, "Яблоко", "Фрукты", 0.32, "popular"),
                (106, "Хлеб", "Выпечка", 0.16, "model_score"),
            ],
        }
        self.assertEqual(set(result), set(expected))
        for block, rows in expected.items():
            self.assertEqual([tuple(item[field] for field in fields) for item in result[block]], rows)
            keys = set(fields) | {"reason_text"}
            if block == "draft":
                keys.add("recommended_qty")
            for item, (_, _, _, probability, _) in zip(result[block], rows):
                self.assertEqual(set(item), keys)
                self.assertIn(f"{probability:.0%}", str(item["reason_text"]))
                if block == "draft":
                    self.assertEqual(item["recommended_qty"], 1)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        for frame, snapshot in zip((ranked, features, catalog), snapshots):
            assert_frame_equal(frame, snapshot)

    def test_uses_all_join_keys_and_supports_large_sku_with_named_index(self) -> None:
        sku = 9_007_199_254_740_993
        ranked = self.ranked.assign(sku=sku).rename_axis("sku")
        features = pd.concat(
            [
                self.features.assign(sku=sku, user_client_id=99, source_search=1),
                self.features.assign(sku=sku, session_id=22, source_search=1),
                self.features.assign(sku=sku, source_habit=1),
            ],
            ignore_index=True,
        ).rename_axis("session_id")

        result = self.explainer.format_cart_output(ranked, features, self.catalog.assign(sku=sku))

        self.assertEqual(result["draft"][0]["sku"], sku)
        self.assertEqual(result["draft"][0]["reason_tag"], "habit")

    def test_uses_model_score_without_matching_feature_row(self) -> None:
        features = self.features.assign(user_client_id=99, source_search=1)

        result = self.explainer.format_cart_output(self.ranked, features, self.catalog)

        self.assertEqual(result["draft"][0]["reason_tag"], "model_score")

    def test_uses_lower_cycle_boundary_and_skips_missing_optional_values(self) -> None:
        missing = pd.Series([pd.NA], dtype="Float32")
        features = self.features.assign(feat_cycle_maturity=0.8, feat_u2s_last_cart=missing)
        with_cycle = self.explainer.format_cart_output(self.ranked, features, self.catalog)

        features = features.assign(feat_cycle_maturity=missing, source_cold=1)
        without_cycle = self.explainer.format_cart_output(self.ranked, features, self.catalog)

        self.assertEqual(with_cycle["draft"][0]["reason_tag"], "cycle")
        self.assertEqual(without_cycle["draft"][0]["reason_tag"], "popular")

    def test_returns_two_empty_blocks_without_predictions(self) -> None:
        result = self.explainer.format_cart_output(
            pd.DataFrame(columns=self.ranked.columns),
            pd.DataFrame(columns=self.features.columns),
            pd.DataFrame(columns=self.catalog.columns),
        )

        self.assertEqual(result, {"draft": [], "explore": []})

    def test_rejects_multiple_session_user_pairs(self) -> None:
        for change in ({"user_client_id": 99}, {"session_id": 22}):
            with self.subTest(change=change):
                ranked = pd.concat([self.ranked, self.ranked.assign(**change)])
                with self.assertRaisesRegex(ValueError, "одной сессии"):
                    self.explainer.format_cart_output(ranked, self.features, self.catalog)

    def test_rejects_missing_catalog_row(self) -> None:
        with self.assertRaisesRegex(ValueError, "каталог"):
            self.explainer.format_cart_output(self.ranked, self.features, self.catalog.assign(sku=99))

    def test_rejects_invalid_catalog_metadata_without_echoing_values(self) -> None:
        for column, value in (("sku_name", " \t"), ("category", float("nan")), ("sku_name", 123456)):
            with self.subTest(column=column, value=value):
                catalog = self.catalog.assign(**{column: value}, private_column="private-data")
                with self.assertRaisesRegex(ValueError, column) as error:
                    self.explainer.format_cart_output(self.ranked, self.features, catalog)
                self.assertNotIn("123456", str(error.exception))
                self.assertNotIn("private-data", str(error.exception))

    def test_rejects_invalid_pred_prob_without_echoing_values(self) -> None:
        invalid_probabilities = [
            pd.Series([pd.NA], dtype="Float32"),
            pd.Series([float("nan")]),
            pd.Series([float("inf")]),
            pd.Series([-0.01]),
            pd.Series([1.01]),
            pd.Series(["private-data"]),
        ]
        for probability in invalid_probabilities:
            with self.subTest(probability=probability):
                ranked = self.ranked.assign(pred_prob=probability)
                with self.assertRaisesRegex(ValueError, "pred_prob") as error:
                    self.explainer.format_cart_output(ranked, self.features, self.catalog)
                self.assertNotIn("private-data", str(error.exception))

    def test_rejects_nonunique_join_keys(self) -> None:
        for table in ("ranked_predictions_df", "features_df", "sku_catalog_df"):
            with self.subTest(table=table):
                inputs = {
                    "ranked_predictions_df": self.ranked,
                    "features_df": self.features,
                    "sku_catalog_df": self.catalog,
                }
                inputs[table] = pd.concat([inputs[table], inputs[table]], ignore_index=True)
                with self.assertRaises(ValueError):
                    self.explainer.format_cart_output(**inputs)

    def test_rejects_fractional_sku(self) -> None:
        with self.assertRaisesRegex(ValueError, "sku"):
            self.explainer.format_cart_output(self.ranked.assign(sku=101.5), self.features, self.catalog)

    def test_ignores_invalid_metadata_of_unranked_product(self) -> None:
        catalog = pd.concat([self.catalog, self.catalog.assign(sku=102, sku_name="")])

        result = self.explainer.format_cart_output(self.ranked, self.features, catalog)

        self.assertEqual(result["draft"][0]["sku"], 101)
