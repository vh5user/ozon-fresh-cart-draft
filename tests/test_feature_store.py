import unittest
import pandas as pd
import numpy as np
from src.feature_store import FeatureStore
from src.modeling_and_eval import CartRanker

class IntervalTests(unittest.TestCase):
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

if __name__ == "__main__": unittest.main()
