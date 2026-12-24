import unittest
import pandas as pd
import numpy as np
from src.feature_store import FeatureStore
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

if __name__ == '__main__': unittest.main()
