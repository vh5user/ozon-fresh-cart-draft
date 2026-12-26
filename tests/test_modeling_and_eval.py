"""Проверки ранжирования и метрик на уровне визита."""

import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.contracts import CONTRACT_SCHEMAS, generate_synthetic_benchmark
from src.explainer import CartExplainer
from src.feature_store import FeatureStore
from src.modeling_and_eval import (
    CartRanker,
    compute_calibration_stats,
    evaluate_by_cohort,
    evaluate_predictions,
    evaluate_unviewed,
    run_benchmark,
)

INVALID_VISIT_COUNTS = ("нет данных", float("nan"), -1, 2.5, float("inf"))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({
            "session_id": [1, 1], "user_client_id": [7, 7], "sku": [10, 20],
            "source_habit": 1, "source_cold": 0, "source_collab": 0, "source_search": 0,
            "is_new_item": 0, "candidate_raw_score": [0.6, 0.9],
            "feat_u2s_buy_rate": [0.25, 0.9], "feat_u2s_last_cart": [1, 0],
        })

    def test_time_decay_uses_elapsed_time_for_repeat_purchases(self):
        ranker = CartRanker(model_type="time_decay")
        # Один постоянный товар и второй, который берут через раз.
        basket = self.features.assign(
            feat_u2s_buy_rate=[1.0, 0.5], feat_u2s_time_decay=[1.0, 0.5],
            feat_cycle_avg_interval=[2.0, 14.0], feat_user_avg_cart_size=2.0,
        )
        for days, expected in ((1, [10]), (7, [10, 20])):
            with self.subTest(days=days):
                result = ranker.predict_and_size(basket.assign(feat_cycle_days_since_last=float(days)))
                self.assertEqual(result.loc[result.selected_for_draft.eq(1), "sku"].tolist(), expected)

    def test_benchmark_time_decay_uses_serving_draft_size(self):
        train, test, _ = generate_synthetic_benchmark(40, 4)
        basket = test.iloc[:10].copy().assign(
            feat_u2s_buy_rate=1.0, feat_u2s_time_decay=1.0, is_new_item=0,
            feat_user_avg_cart_size=10, feat_sku_semantic_group=range(10), target=1,
        )
        targets = basket[CONTRACT_SCHEMAS["session_targets"]]
        served = CartRanker.time_decay().predict_and_size(basket)
        self.assertEqual(10, served["selected_for_draft"].sum())
        with patch("src.modeling_and_eval.generate_synthetic_benchmark", return_value=(train, basket, targets)):
            baseline = run_benchmark().set_index("stage").loc[2]
        self.assertEqual(baseline["mean_draft_size"], 10)
        self.assertEqual(baseline["recall"], 1)

    def test_last_cart_excludes_frequent_products_from_older_visits(self):
        ranker = CartRanker(model_type="last_cart", sizing_strategy="fixed_k")
        result = ranker.predict_and_size(self.features)
        self.assertEqual(result["selected_for_draft"].tolist(), [1, 0])
        self.assertEqual(result["pred_prob"].iloc[1], 0)

    def test_rank_and_substitutes_are_local_to_each_user(self):
        first = self.features.iloc[:1].assign(feat_sku_semantic_group=5)
        features = pd.concat([first, first.assign(user_client_id=8)], ignore_index=True)
        ranker = CartRanker(model_type="time_decay", sizing_strategy="fixed_k", fixed_k=1,
                            resolve_substitutes=True)
        result = ranker.predict_and_size(features)
        self.assertEqual(result["rank"].tolist(), [1, 1])
        self.assertEqual(result["selected_for_draft"].tolist(), [1, 1])
        self.assertEqual(result["pred_prob"].nunique(), 1)

    def test_substitute_penalty_affects_the_draft_but_not_calibration(self):
        features = self.features.assign(feat_sku_semantic_group=5, target=[1, 0])
        ranker = CartRanker(model_type="time_decay", sizing_strategy="threshold", resolve_substitutes=True)
        predictions = ranker.predict_and_size(features, include_model_prob=True)
        self.assertEqual(predictions.loc[predictions["selected_for_draft"].eq(1), "sku"].tolist(), [20])
        # Модель дала купленному товару 0,6 и лишнему 0,9 до штрафа за замену.
        self.assertAlmostEqual(compute_calibration_stats(predictions, features)["brier"], 0.485)

    def test_boosting_keeps_model_probability_before_new_item_and_substitute_penalties(self):
        features = self.features.assign(
            source_habit=[0, 1], source_collab=[1, 0], is_new_item=[1, 0],
            feat_sku_semantic_group=5, target=[1, 0],
        )
        for exploration, multiplier in ((False, 0.20), (True, 0.22)):
            with self.subTest(include_exploration=exploration):
                ranker = CartRanker(include_exploration=exploration, resolve_substitutes=True).fit(features)
                matrix = features[ranker.feature_cols_].to_numpy(dtype="float32")
                probability = ranker.model_.predict_proba(matrix)[0, 1]
                result = ranker.predict_and_size(features, include_model_prob=True).set_index("sku")
                self.assertAlmostEqual(result.at[10, "model_prob"], probability)
                self.assertAlmostEqual(result.at[10, "pred_prob"], probability * multiplier * 0.12)
                self.assertEqual(result.loc[[10, 20], "selected_for_draft"].tolist(), [0, 1])

    def test_calibrator_sees_the_same_unpenalized_scores_at_fit_and_predict(self):
        examples = self.features.assign(target=[0, 1], is_new_item=[1, 0], source_habit=[0, 1])
        validation = pd.concat([examples.assign(session_id=i) for i in range(2, 12)], ignore_index=True)
        ranker = CartRanker(use_calibration=True).fit(examples, validation)
        # При двух строках обучения бустинг дает 0,5 обоим товарам.
        result = ranker.predict_and_size(examples, include_model_prob=True).set_index("sku")
        self.assertEqual(result["model_prob"].tolist(), [0.5, 0.5])
        self.assertEqual(result["pred_prob"].astype(float).round(3).to_dict(), {10: 0.1, 20: 0.5})

    def test_internal_calibration_splits_visits_with_local_session_ids(self):
        items = pd.concat([self.features.iloc[:1]] * 10, ignore_index=True).assign(sku=range(10))
        # У обоих пользователей пять визитов. В пятом куплено девять товаров, в остальных один.
        train = pd.concat([
            items.assign(session_id=visit, user_client_id=user, target=(items["sku"] < (9 if visit == 5 else 1)))
            for user in (7, 8) for visit in range(1, 6)
        ], ignore_index=True)
        ranker = CartRanker(use_calibration=True).fit(train)
        example = items.iloc[:1]
        raw = ranker.predict_and_size(example, apply_calibrator=False)
        calibrated = ranker.predict_and_size(example, include_model_prob=True)
        self.assertAlmostEqual(raw["pred_prob"].iloc[0], 0.1)
        self.assertAlmostEqual(calibrated["pred_prob"].iloc[0], 0.9)
        self.assertAlmostEqual(calibrated["model_prob"].iloc[0], 0.9)

    def test_load_warns_once_and_preserves_legacy_boosting_predictions(self):
        ranker = CartRanker().fit(self.features.assign(target=[1, 0]))
        vars(ranker).pop("feature_schema_version_", None)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cart_ranker.pkl"
            ranker.save(path)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = CartRanker.load(path)
            self.assertEqual(len(caught), 1)
            self.assertRegex(str(caught[0].message), "[Пп]ереобучите.*FeatureStore")
            pd.testing.assert_frame_equal(loaded.predict_and_size(self.features), ranker.predict_and_size(self.features))

    def test_load_current_boosting_and_time_decay_without_warnings(self):
        trained = CartRanker().fit(self.features.assign(target=[1, 0]))
        self.assertIsNotNone(getattr(trained, "feature_schema_version_", None))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cart_ranker.pkl"
            for ranker in (trained, CartRanker(model_type="time_decay")):
                with self.subTest(model=ranker.model_type), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    ranker.save(path)
                    CartRanker.load(path)

    def test_cohort_thresholds_require_visit_counts(self):
        ranker = CartRanker(model_type="time_decay", use_cohort_thresholds=True)
        with self.assertRaisesRegex(ValueError, "feat_user_history_visits"):
            ranker.predict_and_size(self.features)

    def test_cohort_thresholds_reject_invalid_visit_counts(self):
        ranker = CartRanker(model_type="time_decay", use_cohort_thresholds=True)
        for value in INVALID_VISIT_COUNTS:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "feat_user_history_visits"):
                ranker.predict_and_size(self.features.assign(feat_user_history_visits=value))

    def test_boosting_counts_the_first_visit_without_collab_candidates(self):
        catalog = pd.DataFrame({"sku": [10], "sku_name": ["Хлеб"], "category": ["Еда"]})
        events = pd.DataFrame(columns=CONTRACT_SCHEMAS["events_sessionized"])
        sessions = pd.DataFrame({
            "session_id": [2], "user_client_id": [8], "session_start_ts": ["2026-02-01"],
            "feat_user_history_visits": [0],
        })
        targets = sessions[["session_id", "user_client_id"]].assign(sku=10, target=1)
        store = FeatureStore().fit(events, catalog)
        features = store.build_offline_dataset(sessions, events, catalog, sources={"collab"})
        self.assertTrue(features.empty)

        ranker = CartRanker(include_collab=True, use_cohort_thresholds=True).fit(self.features.assign(target=[1, 0]))
        predictions = ranker.predict_and_size(features)
        self.assertTrue(predictions.empty)
        self.assertEqual(list(predictions), CONTRACT_SCHEMAS["ranked_predictions_df"])
        metrics = evaluate_predictions(predictions, targets, features, sessions_df=sessions)
        self.assertEqual(metrics["recall"], 0.0)
        cohorts = evaluate_by_cohort(predictions, targets, features, sessions_df=sessions)
        self.assertEqual(cohorts["sessions"].tolist(), [1])
        self.assertEqual(cohorts["recall"].tolist(), [0.0])

    def test_synthetic_first_visit_has_no_item_links(self):
        train, test, _ = generate_synthetic_benchmark(40, 40, seed=42)
        data = pd.concat([train, test])
        first = data.loc[data["feat_user_history_visits"].eq(0)]
        self.assertFalse(first.empty)
        self.assertTrue(first["source_collab"].eq(0).all())
        self.assertTrue(first["feat_u2s_collab_score"].eq(0).all())
        self.assertTrue(data["source_collab"].eq(1).any())
        self.assertTrue(data["source_collab"].eq(data["feat_u2s_collab_score"].gt(0)).all())


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame({
            "session_id": [1], "user_client_id": [7], "sku": [10], "pred_prob": [0.9],
            "rank": 1, "is_new_item": 0, "selected_for_draft": 1,
        })
        self.targets = pd.DataFrame({"session_id": [1, 2], "user_client_id": 7, "sku": [10, 20], "target": 1})
        self.sessions = pd.DataFrame({"session_id": [1, 2, 3], "user_client_id": 7, "feat_user_history_visits": 3})

    def test_purchase_of_hidden_brand_is_a_miss_in_overall_and_cohort_metrics(self):
        baskets = [[10, 30], [20, 40], [10, 50], [20, 60]]
        catalog = pd.DataFrame({
            "sku": [10, 20, 30, 40, 50, 60],
            "sku_name": ["Яйца куриные С0 А", "Яйца куриные С0 Б", "Яблоки", "Груши", "Хлеб", "Курица"],
            "category": ["Яйца", "Яйца", "Фрукты", "Фрукты", "Хлеб", "Мясо"],
        })
        events = pd.DataFrame([
            (7, f"2026-01-0{day}", "cart", "add", None, sku, day, 1)
            for day, basket in enumerate(baskets, 1) for sku in basket
        ], columns=CONTRACT_SCHEMAS["events_sessionized"])
        session = pd.DataFrame({"session_id": [5], "user_client_id": [7], "session_start_ts": ["2026-01-05"]})
        features = FeatureStore().fit(events, catalog).build_offline_dataset(session, events, catalog)
        predictions = CartRanker(model_type="time_decay").predict_and_size(features)
        history = [[{"sku": sku, "qty": 1} for sku in basket] for basket in baskets]
        cart = CartExplainer(history=history).format_cart_output(predictions, features, catalog)
        self.assertEqual(predictions.loc[predictions["selected_for_draft"].eq(1), "sku"].tolist(), [20, 10])
        self.assertEqual([item["sku"] for item in cart["draft"]], [20])

        targets = self.targets.iloc[:1].assign(session_id=5)
        overall = evaluate_predictions(predictions, targets, features)
        cohort = evaluate_by_cohort(predictions, targets, features).iloc[0]
        for name, result in (("overall", overall), ("cohort", cohort)):
            with self.subTest(metrics=name):
                self.assertEqual(result["recall"], 0.0)
                self.assertEqual(result["acceptance_rate"], 0.0)
                self.assertEqual(result["rejection_rate"], 1.0)
                self.assertEqual(result["mean_draft_size"], 1.0)
                self.assertEqual(result["utility_size"], 0.0)
                self.assertEqual(result["net_saved_actions"], -1.0)
                self.assertEqual(result["substitute_dup_rate"], 0.0)

    def test_shared_session_id_keeps_joint_purchases_only_for_their_owner(self):
        pair = pd.concat([self.predictions.assign(rank=2), self.predictions.assign(sku=20)])
        predictions = pd.concat([pair, pair.assign(user_client_id=8)])
        features = predictions.assign(
            feat_user_history_visits=[4, 4, 10, 10],
            feat_sku_semantic_group=5, feat_u2s_category_cooccurrence=0.1,
        )
        targets = self.targets.assign(session_id=1, user_client_id=[7, 8], sku=10)
        history = {(1, 8): [[{"sku": 10, "qty": 1}, {"sku": 20, "qty": 1}]]}
        metrics = evaluate_predictions(predictions, targets, features, history_by_session=history)
        cohorts = evaluate_by_cohort(predictions, targets, features, history_by_session=history)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["mean_draft_size"], 1.5)
        self.assertEqual(cohorts["recall"].tolist(), [0.0, 1.0])

    def test_benchmark_counts_hidden_purchase_as_missed_and_visible_brand_as_extra(self):
        train, test, _ = generate_synthetic_benchmark(40, 4)
        pair = test.iloc[:2].copy().assign(
            feat_u2s_last_cart=1, feat_u2s_buy_rate=[0.6, 0.9], is_new_item=0,
            feat_sku_semantic_group=5, feat_u2s_category_cooccurrence=0.0, target=[1, 0],
        )
        targets = pair.iloc[:1][CONTRACT_SCHEMAS["session_targets"]]
        with patch("src.modeling_and_eval.generate_synthetic_benchmark", return_value=(train, pair, targets)):
            result = run_benchmark().iloc[0]
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["extra"], 1)
        self.assertEqual(result["mean_draft_size"], 1)
        self.assertEqual(result["recall"], 0)

    def test_missing_candidates_count_as_missed_purchases(self):
        metrics = evaluate_predictions(self.predictions, self.targets)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["user_coverage"], 0.5)
        self.assertEqual(metrics["net_saved_actions"], 1.5)
        self.assertEqual(metrics["acceptance_rate"], 1.0)

    def test_cohorts_require_a_registry_for_purchases_without_features(self):
        with self.assertRaisesRegex(ValueError, "sessions_df"):
            evaluate_by_cohort(self.predictions, self.targets, self.sessions.iloc[:1])

    def test_cohorts_require_a_registry_for_predictions_without_features(self):
        predictions = self.predictions.assign(user_client_id=8)
        with self.assertRaisesRegex(ValueError, "sessions_df"):
            evaluate_by_cohort(predictions, self.targets, self.sessions)

    def test_cohorts_reject_invalid_visit_counts_in_the_registry(self):
        for value in INVALID_VISIT_COUNTS:
            registry = self.sessions.assign(feat_user_history_visits=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "feat_user_history_visits"):
                evaluate_by_cohort(self.predictions, self.targets, self.sessions, sessions_df=registry)

    def test_incomplete_registry_cannot_exclude_visits_from_evaluation(self):
        registry = self.sessions.iloc[:1]
        for evaluate in (evaluate_predictions, evaluate_by_cohort):
            for missing, predictions, targets, features in (
                ("target", self.predictions, self.targets, registry),
                ("prediction", self.predictions.assign(user_client_id=8), self.targets.iloc[:1], registry),
                ("features", self.predictions, self.targets.iloc[:1], self.sessions),
            ):
                with self.subTest(evaluation=evaluate.__name__, missing=missing):
                    with self.assertRaisesRegex(ValueError, "sessions_df"):
                        evaluate(predictions, targets, features, sessions_df=registry)

    def test_calibration_matches_product_keys_instead_of_row_order(self):
        predictions = pd.concat([self.predictions, self.predictions.assign(sku=20, pred_prob=0.2)])
        labels = self.targets.assign(session_id=1, target=[1, 0]).iloc[::-1]
        stats = compute_calibration_stats(predictions, labels)
        self.assertAlmostEqual(stats["brier"], 0.025)
        self.assertEqual(stats["prob_true"], [0.0, 1.0])

    def test_unviewed_recall_weights_visits_and_hit_rate_weights_products(self):
        items = pd.DataFrame({
            "session_id": [1, 1, 1, 2, 3, 4, 5, 6], "user_client_id": 7, "sku": range(8),
            "is_new_item": [1, 1, 1, 1, 1, 1, 1, 0],
            "feat_u2s_view_count": [0, 0, 0, 0, 0, 1, 0, 0],
            "feat_u2s_search_hits": [0, 0, 0, 0, 0, 0, 1, 0],
            "target": [1, 1, 1, 1, 0, 1, 1, 1],
        })
        predictions = items[["session_id", "user_client_id", "sku", "is_new_item"]].assign(
            pred_prob=0.8, rank=[1, 2, 3, 1, 1, 1, 1, 1], selected_for_draft=[1, 1, 1, 0, 1, 1, 1, 1],
        )
        targets = items[["session_id", "user_client_id", "sku", "target"]]
        metrics = evaluate_unviewed(predictions, targets, items.drop(columns="target"))
        # В первом визите угаданы три покупки из трех, во втором ноль из одной.
        self.assertEqual(metrics["unviewed_recall"], 0.5)
        self.assertEqual(metrics["unviewed_hit_rate"], 0.75)

    def test_unviewed_recall_counts_purchases_outside_top_k(self):
        predictions = pd.concat([self.predictions, self.predictions.assign(user_client_id=8)]).assign(is_new_item=1)
        targets = self.targets.assign(session_id=1, user_client_id=[7, 8])
        history = pd.DataFrame({
            "session_id": 1, "user_client_id": [7, 8, 8], "sku": [10, 10, 20],
            "is_new_item": 1, "feat_u2s_view_count": 0, "feat_u2s_search_hits": 0,
        })
        metrics = evaluate_unviewed(predictions, targets, history)
        self.assertEqual(metrics["unviewed_recall"], 0.5)
        self.assertEqual(metrics["unviewed_hit_rate"], 0.5)

    def test_unviewed_requires_history_for_purchases_and_draft_items(self):
        predictions = self.predictions.assign(is_new_item=1)
        targets = self.targets.iloc[1:].assign(session_id=1)
        history = self.targets.drop(columns="target").assign(
            session_id=1,
            is_new_item=1, feat_u2s_view_count=0, feat_u2s_search_hits=0,
        )
        for incomplete in (
            history.iloc[:1], history.iloc[1:], history.drop(columns="feat_u2s_search_hits"),
            history.assign(feat_u2s_view_count=[0, float("nan")]),
            pd.concat([history, history.iloc[:1].assign(is_new_item=0)]),
        ):
            with self.subTest(history=incomplete), self.assertRaisesRegex(ValueError, "features_df"):
                evaluate_unviewed(predictions, targets, incomplete)

    def test_visit_without_purchases_or_candidates_counts_in_coverage(self):
        metrics = evaluate_predictions(self.predictions, self.targets, sessions_df=self.sessions)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["user_coverage"], 0.3333)
        self.assertEqual(metrics["net_saved_actions"], 1.0)
        cohorts = evaluate_by_cohort(self.predictions, self.targets, self.sessions.iloc[:1],
                                     sessions_df=self.sessions)
        self.assertEqual(cohorts.iloc[0]["sessions"], 3)
        self.assertEqual(cohorts.iloc[0]["recall"], 0.5)
        self.assertEqual(cohorts.iloc[0]["user_coverage"], 0.3333)

    def test_no_drafts_means_no_rejections(self):
        metrics = evaluate_predictions(self.predictions.iloc[:0], self.targets, sessions_df=self.sessions)
        for key in ("rejection_rate", "user_coverage", "acceptance_rate", "recall"):
            self.assertEqual(metrics[key], 0.0)
