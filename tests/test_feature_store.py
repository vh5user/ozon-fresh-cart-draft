import unittest
import pandas as pd
import numpy as np
from src.feature_store import FeatureStore
from src.data_and_personas import sessionize_events
from src.modeling_and_eval import CartRanker

class IntervalTests(unittest.TestCase):
    def test_candidates_are_limited_to_current_catalog(self):
        catalog = pd.DataFrame({'sku':[1,2], 'sku_name':['молоко','хлеб'], 'category':['food','food']})
        train = pd.DataFrame([('u','s',1,'2026-01-01','add',None,1)], columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='cart')
        store = FeatureStore().fit(train,catalog)
        available = catalog.loc[catalog['sku'].eq(2)]
        result = store.build_online_features(pd.DataFrame(),pd.Timestamp('2026-02-01'),available)
        self.assertTrue(set(result['sku']).issubset({2}))
        additions = pd.DataFrame([('x','a',1,'2026-01-01','add',None,1),('x','a',2,'2026-01-01','add',None,1),('y','b',1,'2026-01-02','add',None,1),('y','b',2,'2026-01-02','add',None,1)], columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='cart')
        store.fit(additions,catalog)
        history = pd.DataFrame([('u','c',1,'2026-01-03','add',None,1),('u','d',pd.NA,'2026-01-04','search','хлеб',0)], columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='cart')
        result = store.build_online_features(history,pd.Timestamp('2026-02-01'),catalog.loc[catalog['sku'].eq(1)])
        self.assertEqual(result['sku'].tolist(),[1])

    def test_semantics_and_joint_distinct_purchases(self):
        catalog=pd.DataFrame({'sku':[1,2,3,4], 'sku_name':['Яйца Ферма С0','Яйца Поле С0','Фарш свиной','Фарш говяжий'], 'brand':['Ферма','Поле','',''], 'category':['eggs','eggs','meat','meat']})
        rows=[('u','a',1,'2026-01-01'),('u','b',2,'2026-01-08'),('u','c',3,'2026-01-15'),('u','c',4,'2026-01-15')]
        events=pd.DataFrame(rows,columns=['user_client_id','session_id','sku','timestamp']).assign(action_type='add',action_family='cart',search_query='',is_cart_add=1)
        fs=FeatureStore().fit(events,catalog)
        out=fs.build_offline_dataset(pd.DataFrame([{'session_id':'t','user_client_id':'u','session_start_ts':'2026-02-01'}]),events,catalog,top_k=10).set_index('sku')
        self.assertEqual(out.loc[1,'feat_sku_semantic_group'],out.loc[2,'feat_sku_semantic_group'])
        self.assertNotEqual(out.loc[3,'feat_sku_semantic_group'],out.loc[4,'feat_sku_semantic_group'])
        self.assertEqual(out.loc[1,'feat_u2s_category_cooccurrence'],0)
        self.assertEqual(out.loc[3,'feat_u2s_category_cooccurrence'],1)
        plain = catalog.drop(columns='brand')
        fs2=FeatureStore().fit(events,plain)
        self.assertEqual(fs2.semantic_ids_.loc[1],fs2.semantic_ids_.loc[2])
        self.assertNotEqual(fs2.semantic_ids_.loc[3],fs2.semantic_ids_.loc[4])

    def test_future_history_does_not_change_any_feature(self):
        catalog=pd.DataFrame({'sku':[1,2], 'sku_name':['молоко','хлеб'], 'category':['еда','еда']})
        events=pd.DataFrame([('u','s',1,'2026-01-01','add',1)],columns=['user_client_id','session_id','sku','timestamp','action_type','is_cart_add']).assign(action_family='cart',search_query='')
        fs=FeatureStore().fit(events,catalog)
        future=pd.DataFrame([('u','future',2,'2026-02-01','view',0)],columns=['user_client_id','session_id','sku','timestamp','action_type','is_cart_add']).assign(action_family='view',search_query='')
        sessions=pd.DataFrame([{'session_id':'t','user_client_id':'u','session_start_ts':'2026-02-01'}])
        one=fs.build_offline_dataset(sessions,events,catalog,top_k=10)
        two=fs.build_offline_dataset(sessions,pd.concat([events,future],ignore_index=True),catalog,top_k=10)
        pd.testing.assert_frame_equal(one,two)

    def test_ranker_parity_and_large_ids(self):
        sku=9007199254740993
        catalog=pd.DataFrame({'sku':pd.Series([sku,sku+1],dtype='int64'), 'sku_name':['хлеб','сыр'], 'category':['food','food']})
        events=pd.DataFrame([('u','s1',sku,'2026-01-01T10:00:00Z','add',None,1),('u','s2',sku+1,'2026-01-02 10:00:00','view','',0)],columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='cart')
        fs=FeatureStore().fit(events,catalog)
        now=pd.Timestamp('2026-01-05T00:00:00Z')
        target=pd.DataFrame([{'session_id':'t','user_client_id':'u','sku':sku,'target':1}])
        offline=fs.build_offline_dataset(pd.DataFrame([{'session_id':'t','user_client_id':'u','session_start_ts':now}]),events,catalog,target,top_k=10)
        online=fs.build_online_features(events,now,catalog,top_k=10)
        self.assertIn(sku,online['sku'].tolist())
        cols=[col for col in offline if col.startswith('feat_') or col.startswith('source_') or col in ['sku','is_new_item','candidate_raw_score']]
        pd.testing.assert_frame_equal(offline[cols].sort_values('sku').reset_index(drop=True),online[cols].sort_values('sku').reset_index(drop=True))
        train=pd.concat([offline]*30,ignore_index=True)
        ranker=CartRanker(resolve_substitutes=True,include_exploration=True).fit(train)
        self.assertFalse(ranker.predict_and_size(online).empty)

    def test_collab_and_distinct_category_count(self):
        catalog = pd.DataFrame({'sku':[1,2,3], 'sku_name':['яйца А с0','яйца Б с0','хлеб'], 'brand':['А','Б',''], 'category':['eggs','eggs','bread']})
        rows = [
            ('x','a',1,'2026-01-01'),('x','a',3,'2026-01-01'),
            ('y','b',1,'2026-01-02'),('y','b',3,'2026-01-02'),
            ('u','c',1,'2026-01-03'),('u','c',1,'2026-01-03'),
        ]
        events=pd.DataFrame(rows,columns=['user_client_id','session_id','sku','timestamp']).assign(action_type='add',action_family='cart',search_query='',is_cart_add=1)
        fs=FeatureStore().fit(events[events.user_client_id.isin(['x','y'])],catalog)
        out=fs.build_offline_dataset(pd.DataFrame([{'session_id':'t','user_client_id':'u','session_start_ts':'2026-02-01'}]),events,catalog,top_k=10).set_index('sku')
        self.assertEqual(out.loc[3,'source_collab'],1)
        self.assertEqual(out.loc[3,'is_new_item'],1)
        self.assertGreater(out.loc[3,'feat_u2s_collab_score'],0)
        self.assertEqual(out.loc[1,'feat_u2s_category_cooccurrence'],0)

    def test_empty_and_zero(self):
        catalog=pd.DataFrame({'sku':[1], 'sku_name':['хлеб'], 'category':['food']})
        train=pd.DataFrame(columns=['user_client_id','session_id','sku','timestamp','action_type','action_family','search_query','is_cart_add'])
        fs=FeatureStore().fit(train,catalog)
        online=fs.build_online_features(pd.DataFrame(),pd.Timestamp('2026-02-01'),catalog,top_k=10)
        self.assertEqual(len(online),1)
        self.assertEqual(online.iloc[0]['source_collab'],0)
        self.assertTrue(fs.build_online_features(pd.DataFrame(),pd.Timestamp('2026-02-01'),catalog,top_k=0).empty)

    def test_interest_and_search(self):
        catalog = pd.DataFrame({'sku':[1,2], 'sku_name':['Молоко свежее','Хлеб ржаной'], 'category':['dairy','bread']})
        train = pd.DataFrame([('a','s1',1,'2026-01-01','add',None,1)], columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='cart')
        history = pd.concat([train, pd.DataFrame([
            ('a','s2',1,'2026-01-02','view','',0),
            ('a','s3',pd.NA,'2026-01-03','search','хлеб',0),
            ('a','future',2,'2026-02-01','view',None,0),
        ], columns=['user_client_id','session_id','sku','timestamp','action_type','search_query','is_cart_add']).assign(action_family='view')], ignore_index=True)
        fs = FeatureStore().fit(train,catalog)
        sessions = pd.DataFrame([{'session_id':'t','user_client_id':'a','session_start_ts':'2026-01-10'}])
        out = fs.build_offline_dataset(sessions,history,catalog,top_k=10).set_index('sku')
        self.assertEqual((out.loc[1,'source_habit'],out.loc[1,'source_search'],out.loc[1,'feat_u2s_view_count']), (1,1,1))
        self.assertEqual((out.loc[2,'source_habit'],out.loc[2,'source_search'],out.loc[2,'feat_u2s_search_hits']), (0,1,1))
        self.assertEqual(out.loc[2,'feat_u2s_view_count'],0)
        online = fs.build_online_features(history,pd.Timestamp('2026-01-10'),catalog,top_k=10).set_index('sku')
        self.assertEqual(online.loc[2,'feat_u2s_search_hits'],out.loc[2,'feat_u2s_search_hits'])

    def test_multiword_search_with_nullable_large_skus(self):
        big = 9007199254740993
        catalog = pd.DataFrame({'sku':pd.Series([big,big+2],dtype='int64'), 'sku_name':['клубника лесная','хлеб ржаной'], 'category':['ягоды','хлеб']})
        events = pd.DataFrame({'user_client_id':['u','u'],'session_id':['s1','s2'],'timestamp':['2026-01-01','2026-01-02'],'sku':pd.Series([big,pd.NA],dtype='Int64'),'is_cart_add':[1,0],'action_type':['to_cart','search'],'action_family':['cart','search'],'search_query':[pd.NA,'хлеб ржаной']})
        fs = FeatureStore().fit(events.iloc[:1],catalog)
        out = fs.build_online_features(events,pd.Timestamp('2026-01-10'),catalog).set_index('sku')
        self.assertIn(big, out.index)
        self.assertEqual(out.loc[big+2,'source_search'],1)
        self.assertEqual(out.loc[big+2,'feat_u2s_search_hits'],1)

    def test_hierarchy_and_future(self):
        catalog = pd.DataFrame({'sku':[1,2,3,4], 'sku_name':['a','b','c','d'], 'category':['x','x','x','z']})
        rows = [
          ('train','a',1,'2026-01-01'),('train','b',1,'2026-01-11'),
          ('other','c',2,'2026-01-01'),('other','d',2,'2026-01-21'),
          ('u','u1',1,'2026-02-01'),('u','u2',1,'2026-02-05'),('u','future',1,'2026-03-01'),
        ]
        events = pd.DataFrame(rows,columns=['user_client_id','session_id','sku','timestamp'])
        events=events.assign(action_family='cart',action_type='add',search_query='',is_cart_add=1)
        train=events[events.user_client_id.isin(['train','other'])]
        fs=FeatureStore().fit(train,catalog)
        sessions=pd.DataFrame([{'session_id':'target','user_client_id':'u','session_start_ts':'2026-02-10'}])
        out=fs.build_offline_dataset(sessions,events,catalog,top_k=10).set_index('sku')
        self.assertAlmostEqual(out.loc[1,'feat_cycle_avg_interval'],4)
        self.assertAlmostEqual(out.loc[2,'feat_cycle_avg_interval'],20)
        self.assertAlmostEqual(fs.category_intervals_['x'],15)
        self.assertEqual(fs.default_interval_days,14)
        self.assertEqual(out.loc[1,'feat_cycle_days_since_last'],5)
        fs.fit(train.iloc[:1],catalog)
        self.assertTrue(fs.sku_intervals_.empty)

class CandidateTests(unittest.TestCase):
    def setUp(self):
        skus = list(range(1, 28))
        self.catalog = pd.DataFrame({"sku": skus, "sku_name": [f"Товар {sku}" for sku in skus], "category": "Еда"})
        self.sessions = pd.DataFrame({"session_id": ["target"], "user_client_id": [7],
                                      "session_start_ts": [pd.Timestamp("2026-02-01")]})

    @staticmethod
    def basket(user, visit, skus, date="2026-01-01"):
        return pd.DataFrame({"user_client_id": user, "session_id": visit, "sku": list(skus),
                             "timestamp": pd.Timestamp(date), "action_type": "to_cart", "is_cart_add": 1,
                             "search_query": "", "action_family": "cart"})

    def test_visit_count_includes_interest_without_a_purchase(self):
        adds = self.basket(7, "a", [1, 1, 2])
        view = self.basket(7, "b", [3]).assign(action_type="view", is_cart_add=0)
        history = pd.concat([adds, view, self.basket(9, "c", [3]), self.basket(7, "d", [4], "2026-02-01")])
        fs = FeatureStore().fit(adds, self.catalog)
        result = fs.build_offline_dataset(self.sessions, history, self.catalog)
        self.assertTrue(result["feat_user_history_visits"].eq(2).all())
        first = fs.build_online_features(pd.DataFrame(), pd.Timestamp("2026-02-01"), self.catalog)
        self.assertTrue(first["feat_user_history_visits"].eq(0).all())

    def test_categorical_visit_ids_match_plain_ids(self):
        view = self.basket(9, "b", [3]).assign(action_type="view", is_cart_add=0)
        history = pd.concat([self.basket(7, "a", [1, 2]), view, self.basket(9, "c", [4], "2026-01-08"),
                             self.basket(7, "d", [1], "2026-01-11")], ignore_index=True)
        sessions = pd.concat([self.sessions, self.sessions.assign(session_id="other", user_client_id=9)])
        fs = FeatureStore().fit(history, self.catalog)
        now = pd.Timestamp("2026-02-01")
        categorical = history.astype({"session_id": "category"})
        refit = FeatureStore().fit(categorical, self.catalog)
        pd.testing.assert_series_equal(refit.sku_intervals_, fs.sku_intervals_)
        targets = sessions.astype({"session_id": "category", "user_client_id": "category"})
        pd.testing.assert_frame_equal(
            fs.build_offline_dataset(targets, history, self.catalog),
            fs.build_offline_dataset(sessions, history, self.catalog),
        )
        for name, build in (
            ("offline", lambda events: fs.build_offline_dataset(sessions, events, self.catalog)),
            # В категориях остаются номера визитов другого пользователя.
            ("online", lambda events: fs.build_online_features(
                events.loc[events["user_client_id"].eq(7)], now, self.catalog)),
        ):
            with self.subTest(mode=name):
                pd.testing.assert_frame_equal(build(categorical), build(history))

    def test_repeated_additions_match_the_profile_basket(self):
        profile = self.basket(7, "a", [1, 2])
        raw = self.basket(7, "a", [1, 1, 2])
        raw["timestamp"] += pd.to_timedelta([0, 1, 2], unit="m")
        fs = FeatureStore().fit(raw, self.catalog)
        offline = fs.build_offline_dataset(self.sessions, raw, self.catalog)
        online = fs.build_online_features(profile, pd.Timestamp("2026-02-01"), self.catalog)
        cols = ["sku", "feat_u2s_time_decay", "feat_cycle_days_since_last", "candidate_raw_score"]
        pd.testing.assert_frame_equal(offline[cols], online[cols])

    def test_fit_cannot_learn_from_the_target_visit(self):
        past = pd.concat([self.basket(7, "a", [1]), self.basket(8, "b", [1, 2])])
        train = pd.concat([past, self.basket(7, "target", [1, 2], "2026-02-01")])
        fs = FeatureStore().fit(train, self.catalog)
        with self.assertRaisesRegex(ValueError, "before"):
            fs.build_offline_dataset(self.sessions, train, self.catalog)
        fs.fit(train, self.catalog, before=self.sessions["session_start_ts"].min())
        actual = fs.build_offline_dataset(self.sessions, train, self.catalog)
        expected = FeatureStore().fit(past, self.catalog).build_offline_dataset(self.sessions, past, self.catalog)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(actual["source_collab"].sum(), 0)

    def test_fit_uses_only_complete_visits_before_cutoff(self):
        complete = self.basket(7, "a", [1, 2])
        ongoing = self.basket(8, "a", [1, 2, 3], "2026-01-31 23:50")
        ongoing["timestamp"] += pd.to_timedelta([0, 5, 15], unit="m")
        start = self.sessions["session_start_ts"].min()
        for rows in (ongoing, ongoing.iloc[:2]):
            fs = FeatureStore().fit(pd.concat([complete, rows]), self.catalog, before=start)
            self.assertEqual(len(fs.item_neighbors_), 0)
            assert fs.sku_popularity_ is not None
            self.assertEqual(fs.sku_popularity_["sku"].tolist(), [1, 2])
            fs.fit(pd.concat([complete, rows]), self.catalog, before=start + pd.Timedelta(hours=2))
            self.assertEqual(len(fs.item_neighbors_), 2)

    def test_fit_respects_the_configured_visit_timeout(self):
        start = self.sessions["session_start_ts"].min()
        for minutes, age, closed in [(90, 75, False), (30, 45, True)]:
            with self.subTest(gap_minutes=minutes):
                recent = self.basket(8, "recent", [1, 2], start - pd.Timedelta(minutes=age))
                train = sessionize_events(pd.concat([self.basket(7, "old", [1, 2]), recent]), minutes)
                fs = FeatureStore().fit(train, self.catalog, before=start)
                self.assertEqual(len(fs.item_neighbors_), 2 if closed else 0)

    def test_fit_cutoff_cannot_be_later_than_a_prediction_even_with_empty_train(self):
        start = self.sessions["session_start_ts"].min()
        events = self.basket(7, "a", [1], start)
        fs = FeatureStore().fit(events, self.catalog, before=start + pd.Timedelta(minutes=15))
        with self.assertRaisesRegex(ValueError, "before"):
            fs.build_online_features(events, start, self.catalog)

    def test_invalid_cutoff_and_sources_have_clear_errors(self):
        history = self.basket(7, "a", [1])
        with self.assertRaisesRegex(ValueError, "before"):
            FeatureStore().fit(history, self.catalog, before=pd.Timestamp("NaT"))
        fs = FeatureStore().fit(history, self.catalog)
        self.assertRaisesRegex(ValueError, "habit", fs.build_offline_dataset,
                               self.sessions, history, self.catalog, sources=["habit"])

    def test_failed_refit_blocks_predictions_until_fit_succeeds(self):
        future = self.basket(8, "march", [2], "2026-03-05")
        past = self.basket(8, "january", [1], "2026-01-05")
        fs = FeatureStore().fit(future, self.catalog)
        duplicate = pd.concat([self.catalog, self.catalog.iloc[:1]], ignore_index=True)
        start = self.sessions["session_start_ts"].min()
        with self.assertRaises(ValueError):
            fs.fit(past, duplicate, before=start)
        with self.assertRaises(RuntimeError):
            fs.build_online_features(pd.DataFrame(), start, self.catalog)
        fs.fit(past, self.catalog, before=start)
        result = fs.build_online_features(pd.DataFrame(), start, self.catalog)
        self.assertEqual(result["sku"].tolist(), [1])

    def test_only_new_neighbor_survives_in_a_dense_group(self):
        catalog = pd.DataFrame({"sku": range(1, 98), "sku_name": "Товар", "category": "Еда"})
        train = pd.concat([self.basket(i, "a", range(1, 18)) for i in (1, 2)]
                          + [self.basket(i, "b", range(18, 98)) for i in (3, 4, 5)])
        history = self.basket(7, "past", range(1, 17))
        fs = FeatureStore().fit(train, catalog)
        result = fs.build_online_features(history, pd.Timestamp("2026-02-01"), catalog)
        links = result.loc[result["source_collab"].eq(1)]
        self.assertEqual(links["sku"].tolist(), [17])
        self.assertEqual(links["feat_u2s_collab_score"].tolist(), [1.0])
        # При одной знакомой позиции сохраняем и шестнадцатого соседа, доступного в main.
        result = fs.build_online_features(history.iloc[:1], pd.Timestamp("2026-02-01"), catalog)
        self.assertIn(17, result.loc[result["source_collab"].eq(1), "sku"].tolist())

    def test_neighbor_limit_applies_to_available_new_items_per_visit(self):
        train = pd.concat([self.basket(i, "a", range(1, 28)) for i in (8, 9)])
        fs = FeatureStore().fit(train, self.catalog)
        catalog = self.catalog[self.catalog["sku"].gt(4)]
        sessions = pd.concat([self.sessions, self.sessions.assign(user_client_id=6)])
        history = pd.concat([self.basket(7, "past", range(5, 10)), self.basket(6, "past", [27])])
        result = fs.build_offline_dataset(sessions, history, catalog, sources={"collab"})
        self.assertEqual(result.loc[result["user_client_id"].eq(7), "sku"].tolist(), list(range(10, 28)))
        self.assertEqual(result.loc[result["user_client_id"].eq(6), "sku"].tolist(), list(range(5, 25)))

    def test_cold_top_k_preserves_popularity_below_score_floor(self):
        for count in (100, 50_000):
            train = self.basket(8, "past", [3] * count + [2, 2, 1])
            fs = FeatureStore().fit(train, self.catalog)
            for k in (2, 80):
                with self.subTest(count=count, top_k=k):
                    result = fs.build_offline_dataset(self.sessions, pd.DataFrame(), self.catalog,
                                                      top_k=k, sources={"cold"})
                    self.assertEqual(result["sku"].head(2).tolist(), [3, 2])

    def test_collab_top_k_preserves_cosine_order(self):
        train = pd.concat([self.basket(i, "a", [3, 1, 2]) for i in (8, 9)] + [self.basket(10, "a", [1])])
        fs = FeatureStore().fit(train, self.catalog)
        history = self.basket(7, "past", [3])
        for k in (1, 80):
            with self.subTest(top_k=k):
                result = fs.build_offline_dataset(self.sessions, history, self.catalog,
                                                  top_k=k, sources={"collab"})
                self.assertEqual(result["sku"].tolist(), [2, 1][:k])

    def test_collab_ties_use_sku_even_if_second_item_is_more_popular(self):
        baskets = [[3, 1, 2]] * 2 + [[3, 2]] * 2 + [[2]] * 4
        train = pd.concat([self.basket(8, str(i), basket) for i, basket in enumerate(baskets)])
        fs = FeatureStore().fit(train, self.catalog)
        result = fs.build_offline_dataset(self.sessions, self.basket(7, "past", [3]),
                                          self.catalog, sources={"collab"})
        self.assertEqual(result["sku"].tolist(), [1, 2])

    def test_known_items_do_not_use_up_the_neighbor_limit(self):
        train = pd.concat([self.basket(user, str(i), basket) for user in (8, 9)
                           for i, basket in enumerate((range(1, 14), range(14, 26), [1, 26], [14, 27]))])
        fs = FeatureStore().fit(train, self.catalog)
        result = fs.build_offline_dataset(self.sessions, self.basket(7, "a", range(1, 26)), self.catalog)
        links = result.loc[result["source_collab"].eq(1)]
        self.assertEqual(set(links["sku"]), {26, 27})
        self.assertTrue(links["is_new_item"].eq(1).all())

    def test_disabled_sources_do_not_affect_the_top_k(self):
        train = pd.concat([self.basket(i, "a", [1, 2]) for i in (8, 9)] + [self.basket(10, "a", [1])])
        history = pd.concat([self.basket(7, "b", [1]),
                             self.basket(7, "c", [2], "2026-01-31").assign(action_type="view", is_cart_add=0)])
        fs = FeatureStore().fit(train, self.catalog)
        for sources, expected in (({"cold"}, 1), ({"cold", "search"}, 2), ({"cold", "collab"}, 2)):
            with self.subTest(sources=sources):
                result = fs.build_offline_dataset(self.sessions, history, self.catalog, top_k=1, sources=sources)
                self.assertEqual(result["sku"].tolist(), [expected])
                self.assertEqual(result.iloc[0]["is_new_item"], int(expected == 2))
                if expected == 2:
                    # Отключение источника кандидатов не отменяет факт просмотра для метрик.
                    self.assertEqual(result.iloc[0]["feat_u2s_view_count"], 1)
                for source in {"habit", "cold", "collab", "search"} - sources:
                    self.assertEqual(result.iloc[0][f"source_{source}"], 0)


if __name__ == '__main__': unittest.main()
