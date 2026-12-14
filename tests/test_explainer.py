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

    def _milk_pair(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Две марки одного продукта, лидер по рангу идет во второй строке."""
        ranked = pd.concat([self.ranked.assign(rank=2), self.ranked.assign(sku=102)], ignore_index=True)
        features = pd.concat([self.features, self.features.assign(sku=102)], ignore_index=True).assign(
            feat_sku_semantic_group=7, feat_u2s_category_cooccurrence=[0.0, 0.149]
        )
        catalog = pd.concat([self.catalog, self.catalog.assign(sku=102)], ignore_index=True).assign(
            sku_name=["Молоко Утро 3,2%", "Молоко Ферма 3,2%"]
        )
        return ranked, features, catalog

    def test_keeps_best_ranked_brand_in_draft_without_changing_inputs(self) -> None:
        ranked, features, catalog = self._milk_pair()
        snapshots = [frame.copy(deep=True) for frame in (ranked, features, catalog)]

        result = self.explainer.format_cart_output(ranked, features, catalog)

        self.assertEqual([item["sku"] for item in result["draft"]], [102])
        self.assertEqual(result["explore"], [])
        for frame, snapshot in zip((ranked, features, catalog), snapshots):
            assert_frame_equal(frame, snapshot)

    def test_uses_catalog_signature_when_semantic_group_is_unavailable(self) -> None:
        ranked, features, catalog = self._milk_pair()
        catalog["semantic_signature"] = "молоко 3.2"
        for signals in (
            features.drop(columns="feat_sku_semantic_group"),
            features.assign(feat_sku_semantic_group=pd.Series([pd.NA, pd.NA], dtype="Int32")),
        ):
            with self.subTest(columns=signals.columns):
                result = self.explainer.format_cart_output(ranked.assign(rank=1), signals, catalog)
                self.assertEqual([item["sku"] for item in result["draft"]], [101])

    def test_requires_a_shared_semantic_value_without_conflicting_evidence(self) -> None:
        ranked, features, catalog = self._milk_pair()
        ranked["rank"] = [1, 2]
        features["feat_u2s_category_cooccurrence"] = [0.0, 0.04]
        for groups, signatures, expected in (
            ([7, pd.NA], ["3.2", "3.2"], [101]),
            ([pd.NA, 7], ["3.2", "3.2"], [101]),
            ([7, 7], ["3.2", pd.NA], [101]),
            ([7, 7], [pd.NA, "3.2"], [101]),
            ([7, pd.NA], [pd.NA, "7"], [101, 102]),
            ([7, 8], ["3.2", "3.2"], [101, 102]),
            ([7, 7], ["3.2", "1.5"], [101, 102]),
        ):
            with self.subTest(groups=groups, signatures=signatures):
                signals = features.assign(feat_sku_semantic_group=pd.Series(groups, dtype="Int32"))
                products = catalog.assign(semantic_signature=pd.Series(signatures, dtype="string"))
                result = self.explainer.format_cart_output(ranked, signals, products)
                self.assertEqual([item["sku"] for item in result["draft"]], expected)

    def test_missing_semantic_value_cannot_hide_distinct_products(self) -> None:
        ranked, features, catalog = self._milk_pair()
        ranked = pd.concat([ranked, self.ranked.assign(sku=103)], ignore_index=True)
        features = pd.concat([features, self.features.assign(sku=103)], ignore_index=True)
        catalog = pd.concat([catalog, self.catalog.assign(sku=103)], ignore_index=True)
        for groups, signatures in (
            ([7, 7, 7], [pd.NA, "3.2", "1.5"]),
            ([pd.NA, 7, 8], ["3.2", "3.2", "3.2"]),
        ):
            signals = features.assign(feat_sku_semantic_group=pd.Series(groups, dtype="Int32"))
            products = catalog.assign(semantic_signature=pd.Series(signatures, dtype="string"))
            for ranks, rate, selected, expected in (
                ([1, 2, 3], 0.04, 1, [101, 102, 103]),
                ([3, 1, 2], 0.04, 1, [102, 103, 101]),
                ([1, 2, 3], 0.9, 1, [101, 102, 103]),
                ([1, 2, 3], 0.04, 0, [101, 102]),
            ):
                with self.subTest(groups=groups, ranks=ranks, rate=rate, selected=selected):
                    predictions = ranked.assign(rank=ranks, selected_for_draft=[1, 1, selected])
                    signals["feat_u2s_category_cooccurrence"] = [0.0, 0.04, rate]
                    result = self.explainer.format_cart_output(predictions, signals, products)
                    self.assertEqual([item["sku"] for item in result["draft"]], expected)
                    self.assertEqual([item["sku"] for item in result["explore"]], [] if selected else [103])

    def test_keeps_identically_named_items_without_evidence_of_substitution(self) -> None:
        ranked, features, catalog = self._milk_pair()
        catalog["sku_name"] = "Молоко"
        for rates in ([0.8, 0.8], [0.15, 0.0], [0.0, 0.15], [0.0, pd.NA], [pd.NA, 0.0], [-1, 0.0]):
            with self.subTest(rates=rates):
                signals = features.assign(feat_u2s_category_cooccurrence=rates)
                result = self.explainer.format_cart_output(ranked, signals, catalog)
                self.assertEqual([item["sku"] for item in result["draft"]], [102, 101])

        no_group = features.drop(columns="feat_sku_semantic_group")
        for case, signals, products in (
            ("different category", features, catalog.assign(category=["Напитки", "Молочные продукты"])),
            ("different group", features.assign(feat_sku_semantic_group=[7, 8]), catalog),
            ("different signature", no_group, catalog.assign(semantic_signature=["3.2", "1.5"])),
            ("group too broad", features, catalog.assign(semantic_signature=["3.2", "1.5"])),
            ("missing group", no_group, catalog),
            ("missing frequency", features.drop(columns="feat_u2s_category_cooccurrence"), catalog),
            ("missing signature", no_group, catalog.assign(semantic_signature=" ")),
        ):
            with self.subTest(case=case):
                result = self.explainer.format_cart_output(ranked, signals, products)
                self.assertEqual([item["sku"] for item in result["draft"]], [102, 101])

    def test_does_not_suppress_new_products_or_explore_recommendations(self) -> None:
        ranked, features, catalog = self._milk_pair()
        catalog["sku_name"] = "Молоко"
        for flags, history in (([1, 0], [1, 0]), ([0, 1], [0, 1]), ([0, 0], [0, 1]), ([1, 0], [0, 0])):
            with self.subTest(flags=flags, history=history):
                result = self.explainer.format_cart_output(
                    ranked.assign(is_new_item=flags), features.assign(is_new_item=history), catalog
                )
                self.assertEqual([item["sku"] for item in result["draft"]], [102, 101])

        result = self.explainer.format_cart_output(ranked.assign(selected_for_draft=[0, 1]), features, catalog)
        self.assertEqual([item["sku"] for item in result["draft"]], [102])
        self.assertEqual([item["sku"] for item in result["explore"]], [101])

    def test_explains_explicit_interest_signals_in_both_blocks(self) -> None:
        for favorite, search, click, view, expected, fragment in (
            (1, 1, 1, 3, "favorite", "избранное"),
            (0, 1, 1, 3, "search", "запрос"),
            (0, 0, 1, 3, "click", "переходили"),
            (0, 0, 0, 1, "view", "смотрели"),
        ):
            signals = self.features.assign(
                is_new_item=1,
                source_search=1,
                feat_u2s_favorite_count=favorite,
                feat_u2s_search_hits=search,
                feat_u2s_click_count=click,
                feat_u2s_view_count=view,
            )
            for block, selected in (("draft", 1), ("explore", 0)):
                with self.subTest(block=block, expected=expected):
                    ranked = self.ranked.assign(is_new_item=1, selected_for_draft=selected)
                    result = self.explainer.format_cart_output(ranked, signals, self.catalog)
                    item = result[block][0]
                    self.assertEqual(item["reason_tag"], expected)
                    self.assertIn(fragment, str(item["reason_text"]))
                    self.assertIn("84%", str(item["reason_text"]))

    def test_aggregate_interest_does_not_imply_search_in_new_schema(self) -> None:
        interest = self.features.assign(source_search=1)
        missing = pd.Series([pd.NA], dtype="Int32")
        for signals in (
            interest.assign(feat_sku_semantic_group=7),
            interest.assign(feat_u2s_view_count=0, feat_u2s_search_hits=0),
            interest.assign(feat_u2s_favorite_count=missing, feat_u2s_last_cart=missing),
        ):
            with self.subTest(columns=signals.columns):
                result = self.explainer.format_cart_output(self.ranked, signals, self.catalog)
                self.assertEqual(result["draft"][0]["reason_tag"], "model_score")

    def test_view_explanation_respects_purchase_history_and_interest(self) -> None:
        for views, new, interest, habit, maturity, expected in (
            (1, 1, 0, 0, 0.0, "view"),
            (1, 0, 1, 1, 1.0, "view"),
            (2, 0, 0, 0, 0.0, "view"),
            (1, 0, 0, 0, 0.0, "model_score"),
            (1, 0, 0, 1, 1.0, "cycle"),
            (2, 0, 0, 1, 0.4, "habit"),
        ):
            with self.subTest(views=views, expected=expected):
                signals = self.features.assign(
                    feat_u2s_view_count=views,
                    feat_cycle_maturity=maturity,
                    source_search=interest,
                    source_habit=habit,
                    is_new_item=new,
                )
                ranked = self.ranked.assign(is_new_item=new)
                result = self.explainer.format_cart_output(ranked, signals, self.catalog)
                self.assertEqual(result["draft"][0]["reason_tag"], expected)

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
