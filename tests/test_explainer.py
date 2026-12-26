import json
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.contracts import CONTRACT_SCHEMAS
from src.explainer import CartExplainer, visible_draft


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
        """Из двух замен остается лидер, исходные таблицы не меняются."""
        ranked, features, catalog = self._milk_pair()
        snapshots = [frame.copy(deep=True) for frame in (ranked, features, catalog)]

        result = self.explainer.format_cart_output(ranked, features, catalog)

        self.assertEqual([item["sku"] for item in result["draft"]], [102])
        self.assertEqual(result["explore"], [])
        for frame, snapshot in zip((ranked, features, catalog), snapshots):
            assert_frame_equal(frame, snapshot)

    def test_visible_draft_uses_only_catalog_signatures_when_catalog_is_provided(self) -> None:
        from src.modeling_and_eval import evaluate_predictions

        ranked, features, catalog = self._milk_pair()
        features["semantic_signature"] = ["3.2", "1.5"]
        history = [[{"sku": sku, "qty": 1}] for sku in (101, 102, 101)]
        shown = CartExplainer(history=history).format_cart_output(ranked, features, catalog)
        self.assertEqual([item["sku"] for item in shown["draft"]], [102])
        options = {"sku_catalog_df": catalog, "history_by_session": {(11, 42): history}}
        visible = visible_draft(ranked, features, **options)
        self.assertEqual(visible["sku"].tolist(), [102])
        actual = pd.DataFrame([{"session_id": 11, "user_client_id": 42, "sku": 101, "target": 1}])
        self.assertEqual(evaluate_predictions(ranked, actual, features, **options)["recall"], 0)
        self.assertCountEqual(visible_draft(ranked, features)["sku"], [101, 102])

    def test_uses_catalog_signature_when_semantic_group_is_unavailable(self) -> None:
        """При отсутствии группы сравниваем сигнатуры из каталога."""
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
        """Общий признак объединяет товары только при отсутствии противоречий."""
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
        """Товар с неполным описанием не связывает разные подтипы одной группы."""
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
        """Одного названия для удаления товара из корзины недостаточно."""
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
            ("legacy", no_group.drop(columns="feat_u2s_category_cooccurrence"), catalog),
        ):
            with self.subTest(case=case):
                result = self.explainer.format_cart_output(ranked, signals, products)
                self.assertEqual([item["sku"] for item in result["draft"]], [102, 101])

    def test_does_not_suppress_new_products_or_explore_recommendations(self) -> None:
        """Замены ищем только среди знакомых товаров в черновике."""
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

    def test_requires_alternation_when_both_rates_are_missing(self) -> None:
        """Две смены марки подтверждают чередование, одна смена еще нет."""
        ranked, features, catalog = self._milk_pair()
        features = features.drop(columns=["feat_sku_semantic_group", "feat_u2s_category_cooccurrence"])
        catalog["semantic_signature"] = "молоко 3.2"
        for skus, expected in (
            ([101, 102], [102, 101]),
            ([101, 101, 102, 102], [102, 101]),
            ([101, 102, 101], [102]),
            ([102, 103, 101, 102], [102]),
        ):
            with self.subTest(skus=skus):
                explainer = CartExplainer(history=[[{"sku": sku, "qty": 1}] for sku in skus])
                result = explainer.format_cart_output(ranked, features, catalog)
                self.assertEqual([item["sku"] for item in result["draft"]], expected)

    def test_alternation_respects_semantics_and_available_rates(self) -> None:
        """История не заменяет семантику и не отменяет имеющуюся частоту."""
        ranked, features, catalog = self._milk_pair()
        explainer = CartExplainer(history=[[{"sku": sku, "qty": 1}] for sku in [101, 102, 101]])
        for rates, signatures, expected in (
            ([pd.NA, pd.NA], ["3.2", "3.2"], [102]),
            ([pd.NA, pd.NA], ["3.2", "1.5"], [102, 101]),
            ([0.8, 0.8], ["3.2", "3.2"], [102, 101]),
            ([0.0, pd.NA], ["3.2", "3.2"], [102, 101]),
        ):
            with self.subTest(rates=rates, signatures=signatures):
                signals = features.assign(feat_u2s_category_cooccurrence=pd.Series(rates, dtype="Float32"))
                result = explainer.format_cart_output(ranked, signals, catalog.assign(semantic_signature=signatures))
                self.assertEqual([item["sku"] for item in result["draft"]], expected)

    def test_joint_purchase_overrides_low_or_missing_rates(self) -> None:
        """После совместной покупки сохраняем оба товара даже при чередовании."""
        ranked, features, catalog = self._milk_pair()
        first, second = {"sku": 101, "qty": 1}, {"sku": 102, "qty": 1}
        explainer = CartExplainer(history=[[first], [second], [first], [first, second]])
        for signals in (features, features.drop(columns="feat_u2s_category_cooccurrence")):
            with self.subTest(columns=signals.columns):
                result = explainer.format_cart_output(ranked, signals, catalog)
                self.assertEqual([item["sku"] for item in result["draft"]], [102, 101])

    def test_offline_draft_respects_optional_semantics_and_history(self) -> None:
        ranked, features, catalog = self._milk_pair()
        history = {(11, 42): [[{"sku": sku, "qty": 1}] for sku in (101, 102, 101)]}
        no_group = features.drop(columns="feat_sku_semantic_group")
        no_rates = no_group.drop(columns="feat_u2s_category_cooccurrence")
        same = catalog.assign(semantic_signature=["Молоко  3.2", "молоко 3.2"])
        for signals, products, past, expected in (
            (None, None, None, [101, 102]),
            (features.assign(feat_sku_category_id=[1, 2]), None, None, [101, 102]),
            (features.assign(is_new_item=[1, 0]), None, None, [101, 102]),
            (features, catalog.assign(semantic_signature=["3.2", "1.5"]), None, [101, 102]),
            (no_group, None, None, [101, 102]),
            (no_group, same, None, [102]),
            (no_rates, same, None, [101, 102]),
            (no_rates, same, history, [102]),
        ):
            with self.subTest(expected=expected, history=past):
                draft = visible_draft(ranked, signals, sku_catalog_df=products, history_by_session=past)
                self.assertEqual(sorted(draft["sku"]), expected)

    def test_stronger_alternative_cannot_split_a_joint_purchase(self) -> None:
        """Лидер группы не вытесняет пару, которую покупали вместе."""
        ranked, features, catalog = self._milk_pair()
        predictions = pd.concat([ranked.assign(rank=[3, 2]), self.ranked.assign(sku=103)], ignore_index=True)
        signals = pd.concat([features, features.iloc[:1].assign(sku=103)], ignore_index=True)
        products = pd.concat([catalog, self.catalog.assign(sku=103)], ignore_index=True)
        explainer = CartExplainer(history=[[{"sku": 101, "qty": 1}, {"sku": 102, "qty": 1}]])

        result = explainer.format_cart_output(predictions, signals, products)

        self.assertEqual([item["sku"] for item in result["draft"]], [103, 102, 101])

    def test_last_quantity_is_specific_to_each_sku(self) -> None:
        """Берем количество из последней покупки этой позиции, для новой ставим одно."""
        ranked, features, catalog = self._milk_pair()
        explainer = CartExplainer(history=[
            [{"sku": 101, "qty": 2}], [{"sku": 101, "qty": 5}], [{"sku": 103, "qty": 7}],
        ])
        result = explainer.format_cart_output(
            ranked.assign(is_new_item=[0, 1]), features.assign(is_new_item=[0, 1]), catalog
        )
        self.assertEqual([(i["sku"], i["recommended_qty"]) for i in result["draft"]], [(102, 1), (101, 5)])

    def test_cold_start_without_statistics_does_not_claim_popularity(self) -> None:
        """При отсутствии статистики оставляем только оценку модели."""
        result = CartExplainer(has_popularity=False).format_cart_output(
            self.ranked.assign(selected_for_draft=0), self.features.assign(source_cold=1), self.catalog
        )
        self.assertEqual(result["explore"][0]["reason_tag"], "model_score")
        self.assertNotIn("часто", str(result["explore"][0]["reason_text"]))

    def test_collab_explains_joint_purchases_in_both_blocks(self) -> None:
        """Для нового товара объясняем связь с покупками и показываем прогноз модели."""
        for block, selected in (("draft", 1), ("explore", 0)):
            with self.subTest(block=block):
                ranked = self.ranked.assign(is_new_item=1, selected_for_draft=selected)
                features = self.features.assign(source_collab=1, is_new_item=1, feat_u2s_collab_score=0.36)
                item = self.explainer.format_cart_output(ranked, features, self.catalog)[block][0]
                self.assertEqual(item["reason_tag"], "collab")
                self.assertIn("покупают вместе", str(item["reason_text"]))
                self.assertIn("84%", str(item["reason_text"]))

    def test_joint_purchase_score_disambiguates_popular_items(self) -> None:
        """Двойной флаг требует ненулевой связи, явное действие важнее нее."""
        features = self.features.assign(source_collab=1, source_cold=1, is_new_item=1)
        for score, clicks, expected in ((0.6, 0, "collab"), (0.6, 1, "click"), (0, 0, "popular"),
                                        (None, 0, "popular")):
            with self.subTest(score=score, clicks=clicks):
                signals = features.assign(feat_u2s_collab_score=score, feat_u2s_click_count=clicks)
                result = self.explainer.format_cart_output(self.ranked.assign(is_new_item=1), signals, self.catalog)
                self.assertEqual(result["draft"][0]["reason_tag"], expected)

    def test_collab_respects_personal_signals_and_legacy_cold_start(self) -> None:
        """Явные действия и привычки приоритетны, старый флаг U2 не доказывает связь."""
        features = self.features.assign(source_collab=1)
        for signals, expected in (
            (features.assign(source_search=1), "search"),
            (features.assign(feat_u2s_search_hits=1), "search"),
            (features.assign(feat_u2s_favorite_count=1), "favorite"),
            (features.assign(feat_u2s_click_count=1), "click"),
            (features.assign(feat_u2s_view_count=2), "view"),
            (features.assign(source_habit=1), "habit"),
            (features.assign(feat_u2s_last_cart=1), "habit"),
            (features.assign(source_habit=1, feat_cycle_maturity=1.0), "cycle"),
            (features.assign(source_cold=1), "popular"),
        ):
            with self.subTest(expected=expected, columns=signals.columns):
                result = self.explainer.format_cart_output(self.ranked, signals, self.catalog)
                self.assertEqual(result["draft"][0]["reason_tag"], expected)

    def test_explains_explicit_interest_signals_in_both_blocks(self) -> None:
        """Причины для карточек обоих блоков учитывают приоритет явного действия."""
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
        """Общий признак интереса без истории запросов не подтверждает поиск."""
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
        """Одиночный просмотр знакомого товара не вытесняет привычки покупателя."""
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

    def test_orders_distinct_skus_with_reason_priority(self) -> None:
        """При совпадении названий сохраняем все SKU в порядке ранга и номера."""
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
                (102, "  МОЛОКО   пастеризованное ", "молочные продукты", 0.57, "model_score"),
            ],
            "explore": [
                (108, "Молоко\tпастеризованное", "  МОЛОЧНЫЕ ПРОДУКТЫ ", 0.93, "model_score"),
                (103, "Молоко пастеризованное", "Напитки", 0.46, "habit"),
                (104, "Яблоко", "Фрукты", 0.32, "popular"),
                (106, "Хлеб", "Выпечка", 0.16, "model_score"),
                (109, " хлеб ", "Выпечка", 0.10, "model_score"),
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
