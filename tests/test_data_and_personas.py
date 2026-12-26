"""Проверки очистки, временных границ, профилей и поиска U1."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_and_personas import (
    ACTIONS, CatalogSearcher, build_tables, build_item_to_item, item_neighbor_table, item_to_item_index, category_pair_statistics, clean_events, enrich_catalog,
    inspect_raw_data, interest_before_first_add,
    load_raw_data, run_data_pipeline, select_personas, sessionize_events, regular_cycles,
)


def raw_events(rows: list[tuple]) -> pd.DataFrame:
    """Создает сырые события контрольного примера."""
    result = pd.DataFrame(rows, columns=["user_id", "timestamp", "action_type", "item_id"])
    result["search_query"] = None
    return result


def profile_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Четыре разных паттерна в прошлом и независимые будущие визиты."""
    sessions, targets = [], []
    for user, days in [(1, [1, 8, 15, 22, 29]), (2, [1, 4, 10, 12, 29]),
                       (3, [2, 5, 15, 24]), (4, [3, 10])]:
        for index, day in enumerate(days + [40, 55]):
            session_id = user * 100 + index
            timestamp = pd.Timestamp("2024-03-01 12:00") + pd.Timedelta(days=day)
            sessions.append((session_id, user, timestamp, "train" if day < 31 else "val" if day < 50 else "test"))
            items = [user * 10, user * 10 + 1] if user != 3 else [30 + index]
            for sku in items:
                targets.append((session_id, user, sku, 1))
    meta = pd.DataFrame(sessions, columns=["session_id", "user_client_id", "session_start_ts", "split"])
    target = pd.DataFrame(targets, columns=["session_id", "user_client_id", "sku", "target"]).astype({"target": "int8"})
    catalog = pd.DataFrame({"sku": range(10, 50), "sku_name": [f"Товар {i}" for i in range(10, 50)], "category": "Продукты"})
    return meta, target, catalog


class DataTests(unittest.TestCase):
    def test_complete_item_index_preserves_links_for_personal_filtering(self) -> None:
        catalog = pd.DataFrame({"sku": range(1, 301)})
        first = pd.DataFrame({"session_id": 1, "user_client_id": 1, "sku": range(1, 301)})
        second = pd.DataFrame({"session_id": 2, "user_client_id": 1, "sku": range(280, 301)})
        graph = build_item_to_item(pd.concat([first, second]), catalog)
        limited = item_to_item_index(graph)
        complete = item_neighbor_table(graph)
        self.assertEqual(limited[300], [(i, 1.0) for i in range(280, 295)])
        self.assertEqual(complete.loc[complete.sku_a.eq(300), "sku_b"].tolist(), list(range(280, 300)))
        self.assertEqual(complete.loc[complete.sku_a.eq(280), "sku_b"].iloc[-1], 300)

    def test_item_to_item_binary_counts_support_and_top_k(self) -> None:
        targets = pd.DataFrame([
            (1, 1, 10), (1, 1, 10), (1, 1, 20), (1, 1, 30),
            (2, 1, 10), (2, 1, 20), (2, 1, 30), (3, 1, 10),
            (1, 2, 20), (1, 2, 99),
        ], columns=["session_id", "user_client_id", "sku"])
        catalog = pd.DataFrame({"sku": [10, 20, 30, 40]})
        graph = build_item_to_item(targets, catalog)
        self.assertEqual(list(zip(graph.sku_a, graph.sku_b)), [(10, 20), (10, 30), (20, 30)])
        self.assertEqual(graph.support.tolist(), [2, 2, 2])
        np.testing.assert_allclose(graph.cosine, [2 / 3, 2 / np.sqrt(6), 2 / np.sqrt(6)])
        self.assertEqual(item_to_item_index(graph, 1)[30][0][0], 10)
        self.assertTrue(build_item_to_item(targets, catalog, 3).empty)
        self.assertTrue(build_item_to_item(targets.iloc[:0], catalog).empty)

    def test_pair_patterns_are_personal_and_train_only(self) -> None:
        catalog = enrich_catalog(pd.DataFrame({"sku": [10, 20, 30], "sku_name": ["Сыр", "Сыр", "Чай"],
                                                "category": ["Сыры", "Сыры", "Напитки"]}))
        rows = [(1, 1, 10), (1, 1, 10), (1, 1, 30), (1, 1, 99), (2, 1, 20), (3, 1, 10),
                (4, 1, 10), (4, 1, 20), (5, 2, 10), (5, 2, 20), (6, 2, 20),
                (7, 3, 10), (8, 3, 10), (9, 3, 20), (10, 3, 20)]
        targets = pd.DataFrame(rows, columns=["session_id", "user_client_id", "sku"]).assign(target=1)
        sessions = targets[["session_id", "user_client_id"]].drop_duplicates().copy()
        sessions["session_start_ts"] = pd.date_range("2024-03-01", periods=len(sessions))
        sessions["split"] = np.where(sessions.session_id.eq(4), "val", "train")
        pairs = category_pair_statistics(sessions, targets.sample(frac=1, random_state=4), catalog)
        self.assertEqual(pairs["relation"].tolist(), ["alternating", "joint", "insufficient"])
        self.assertEqual(pairs["cooccurrence"].tolist(), [0, .5, 0])
        self.assertEqual(pairs["either_visits"].tolist(), [3, 2, 4])
        self.assertTrue(pairs["same_signature"].all())

    def test_interest_excludes_future_and_separates_current_visit(self) -> None:
        searcher = CatalogSearcher(pd.DataFrame({"sku": [10, 20], "sku_name": ["Мёд гречишный", "Сыр"],
                                                "category": ["Сладости", "Сыры"]}))
        raw = raw_events([(1, "2024-03-01 10:00", "search", None), (1, "2024-03-01 10:01", "search", None),
                          (1, "2024-03-01 10:02", "view", 10), (1, "2024-03-01 10:03", "view", 10),
                          (1, "2024-03-02 10:00", "favorite", 10), (1, "2024-03-02 10:01", "to_cart", 10),
                          (1, "2024-03-02 10:01", "click", 10), (1, "2024-03-02 10:02", "to_cart", 20),
                          (1, "2024-03-03 10:00", "view", 10), (1, "2024-03-03 10:05", "to_cart", 10),
                          (2, "2024-03-01 10:00", "click", 10), (2, "2024-03-05 10:00", "to_cart", 10)])
        raw.loc[0, "search_query"] = "МЕД греч"
        raw.loc[1, "search_query"] = "мед липовый"
        events = sessionize_events(clean_events(raw))
        meta = events.groupby(["session_id", "user_client_id"], as_index=False).agg(session_start_ts=("timestamp", "min"))
        meta["split"] = np.where(meta["session_start_ts"].lt("2024-03-05"), "train", "test")
        result = interest_before_first_add(events, meta, searcher).set_index("sku")
        self.assertEqual(result.index.tolist(), [10, 20])
        self.assertEqual(result.loc[10, "search_count"], 1)
        self.assertEqual(result.loc[10, "view_count"], 2)
        self.assertEqual(result.loc[10, "favorite_same_session_count"], 1)
        self.assertEqual(result.loc[10, "favorite_count"], 0)
        self.assertEqual(result.loc[10, "click_same_session_count"], 0)
        self.assertEqual(result.filter(like="_count").loc[20].sum(), 0)

    def test_semantics_ignore_brand_but_keep_composition_grade_and_size(self) -> None:
        catalog = pd.DataFrame([
            (1, "Яйцо куриное СО, 10 шт., Ферма", "Ферма", "Яйца"),
            (2, "Яйца Марка куриные C0 10 штук", "Марка", "Яйца"),
            (3, "Яйца куриные С1 10 шт", None, "Яйца"),
            (4, "Молоко 2,5%, 1 л", None, "Молоко"),
            (5, "Молоко 1000мл 2.5 %", None, "Молоко"),
            (6, "Молоко 3,2%, 1 л", None, "Молоко"),
            (7, "Молоко 2,5%, 500 мл", None, "Молоко"),
            (8, "Фарш из индейки", None, "Фарш"),
            (9, "Фарш из говядины", None, "Фарш"),
            (10, "", None, "Фарш"), (11, None, None, "Фарш"),
        ], columns=["sku", "sku_name", "brand", "category"])
        enriched = enrich_catalog(catalog).set_index("sku")
        self.assertEqual(enriched.loc[1, "semantic_signature"], enriched.loc[2, "semantic_signature"])
        self.assertEqual(enriched.loc[4, "semantic_group"], enriched.loc[5, "semantic_group"])
        self.assertEqual(enriched["semantic_group"].nunique(), 9)
        shuffled = enrich_catalog(catalog.iloc[::-1]).set_index("sku").sort_index()
        pd.testing.assert_frame_equal(enriched, shuffled)

    def test_cleaning_preserves_search_unknown_sku_and_repeated_events(self) -> None:
        raw = raw_events([(17, "2024-03-01 10:00", "search", None),
                          (17, "2024-03-01T13:00:00+03:00", "to_cart", 999),
                          (17, "2024-03-01T13:00:00+03:00", "to_cart", 999),
                          (17, "bad", "view", 10), (None, "2024-03-01", "view", 10),
                          (17, "2024-03-01", "to_cart", 1.5), (17, "2024-03-01", "other", 10),
                          (-1, "2024-03-01", "view", 10), (1.5, "2024-03-01", "view", 10)])
        events = clean_events(raw)
        self.assertEqual(len(events), 3)
        self.assertEqual(events.attrs["removed_invalid_rows"], 6)
        self.assertTrue(events.search_query.isna().all())
        self.assertTrue(pd.isna(events.sku.iloc[0]))
        self.assertEqual(events.is_cart_add.tolist(), [0, 1, 1])
        self.assertEqual(str(events.timestamp.dtype), "datetime64[ns]")
        self.assertEqual(str(events.sku.dtype), "Int64")
        self.assertEqual(events.timestamp.nunique(), 1)

    def test_sessions_exact_threshold_midnight_and_user_boundary(self) -> None:
        events = clean_events(raw_events([(17, "2024-03-01 23:30", "view", 10),
                                         (17, "2024-03-02 00:30", "search", None),
                                         (17, "2024-03-02 01:31", "to_cart", 10),
                                         (18, "2024-03-01 23:30", "view", 10)]))
        result = sessionize_events(events.sample(frac=1, random_state=1))
        self.assertEqual(result.session_id.tolist(), [1, 1, 2, 3])
        for threshold in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                sessionize_events(events, threshold)

    def test_split_excludes_crossings_and_unfinished_sessions(self) -> None:
        times = ["2024-03-01 00:30", "2024-03-01 12:00", "2024-03-02 23:10",
                 "2024-03-03 00:05", "2024-03-03 12:00", "2024-03-03 23:30",
                 "2024-03-04 12:00", "2024-03-04 23:30"]
        events = clean_events(raw_events([(1, ts, "to_cart", 10) for ts in times]))
        tables = build_tables(events, profile_fixture()[2], val_start="2024-03-03", test_start="2024-03-04",
                              observation_start=pd.Timestamp("2024-03-01"), observation_end=pd.Timestamp("2024-03-05"))
        meta = tables["sessions_meta"]
        self.assertEqual(meta.split.tolist(), ["train", "val", "test"])
        self.assertEqual(len(tables["session_targets"]), 3)
        self.assertEqual(meta.attrs["excluded_boundary_sessions"], 4)
        for split, bound in [("train", "2024-03-03"), ("val", "2024-03-04"), ("test", "2024-03-05")]:
            end = tables["events_sessionized"].loc[lambda e: e.session_id.isin(meta.loc[meta.split.eq(split), "session_id"]), "timestamp"].max()
            self.assertLess(end + pd.Timedelta(hours=1), pd.Timestamp(bound))

    def test_profiles_are_real_chronological_and_not_selected_by_future(self) -> None:
        meta, targets, catalog = profile_fixture()
        original = select_personas(meta, targets, catalog)
        self.assertEqual(len(original), 4)
        self.assertEqual(len({p["user_client_id"] for p in original}), 4)
        later = targets.session_id.isin(meta.loc[meta.split.ne("train"), "session_id"])
        changed = targets.copy()
        changed.loc[later, "sku"] = 9999
        altered = select_personas(meta, changed, catalog)
        self.assertEqual([(p["persona_id"], p["title"], p["description"]) for p in original],
                         [(p["persona_id"], p["title"], p["description"]) for p in altered])
        for persona in original:
            dates = [pd.Timestamp(v["timestamp"]) for v in persona["visits"]]
            self.assertEqual(dates, sorted(dates))
            self.assertEqual(persona["visits"][0]["days_since_prev"], 0)
            self.assertTrue(all(v["days_since_prev"] > 0 for v in persona["visits"][1:]))
            rows = meta.loc[meta.user_client_id.eq(persona["user_client_id"])].sort_values("session_start_ts")
            for visit, session_id in zip(persona["visits"], rows.session_id):
                actual = set(targets.loc[targets.session_id.eq(session_id), "sku"])
                self.assertEqual({i["sku"] for i in visit["items"]}, actual)
                self.assertTrue(all(i["qty"] == 1 for i in visit["items"]))
        self.assertEqual(original[0]["demo_presets"], altered[0]["demo_presets"])
        presets = original[0]["demo_presets"]
        self.assertEqual([p["preset_id"] for p in presets], ["cold", "addition_1", "addition_2"])
        self.assertEqual(presets[1]["init"], presets[2]["init"])
        self.assertEqual(presets[1]["purchase"]["items"][0], presets[2]["purchase"]["items"][0])
        self.assertNotEqual(presets[1]["purchase"]["items"][1], presets[2]["purchase"]["items"][1])
        self.assertEqual([p["purchase"]["days_passed"] for p in presets[1:]], [7, 7])
        for profile in altered:
            for visit in profile["visits"]:
                for item in visit["items"]:
                    self.assertIn(item["sku"], catalog.sku.tolist())
                    self.assertEqual(item["sku_name"], catalog.set_index("sku").loc[item["sku"], "sku_name"])
        json.dumps(original, allow_nan=False)
        with self.assertRaises(ValueError):
            select_personas(meta.head(1), targets.head(1), catalog)

    def test_cycles_require_sustained_recent_history(self) -> None:
        history = []
        for user, days in [(1, [44, 47, 50, 53, 56]), (2, [28, 35, 42, 49, 56]),
                           (3, [0, 7, 14, 21, 28])]:
            history.extend((user, 100, pd.Timestamp("2024-03-01") + pd.Timedelta(days=day)) for day in days)
        frame = pd.DataFrame(history, columns=["user_client_id", "sku", "session_start_ts"])
        self.assertEqual(regular_cycles(frame).index.tolist(), [(2, 100)])

    def test_search_normalization_literal_queries_and_stable_order(self) -> None:
        catalog = pd.DataFrame({"sku": [3, 2, 1], "sku_name": ["Молоко 2%", "Молоко 3%", "Мёд [цветочный]"],
                                "category": ["Молочное", "Молочное", "Мёд"], "brand": ["Ферма", "Ферма", "Пасека"]})
        search = CatalogSearcher(catalog)
        self.assertEqual([r["sku"] for r in search.search("  МОЛОКО   ферма ")], [2, 3])
        self.assertEqual(search.search("мед [")[0]["sku"], 1)
        self.assertEqual(search.search("3")[0]["sku"], 3)
        self.assertEqual(len(search.search("молоко", 1)), 1)
        self.assertEqual(search.search(""), [])
        self.assertEqual(search.search("молоко", 0), [])
        self.assertEqual(search.search("несуществующий"), [])
        json.dumps(search.search("молоко"), allow_nan=False)
        with self.assertRaises(ValueError):
            search.search("молоко", -1)

    def test_search_equates_egg_grades_without_changing_other_codes(self) -> None:
        catalog = pd.DataFrame({
            "sku": [96996, 130073, 164779, 176313, 200, 201, 202, 203],
            "sku_name": ["Яйца куриные СО 10 шт", "Яйца отборные С0, 10 шт", "Яйца куриные (CO)",
                         "Яйца куриные СВ", "Соус С0 500 мл", "Соус СО 500 мл", "Яйца С1, Сосновка",
                         "Яйца С1, серия С01"],
            "category": ["Яйца"] * 4 + ["Соусы", "Соусы", "Яйца", "Яйца"],
        })
        for storage in ("python", "pyarrow"):
            with self.subTest(storage=storage), pd.option_context("mode.string_storage", storage):
                search = CatalogSearcher(catalog)
                for query in ("яйца СО", "ЯЙЦА с0", "С0 яйца", "яйца C0"):
                    self.assertEqual([item["sku"] for item in search.search(query)], [96996, 130073, 164779])
                self.assertEqual([item["sku"] for item in search.search("яйца С0 10 шт")], [96996, 130073])
                self.assertEqual(search.search("130073")[0]["sku"], 130073)
                self.assertEqual([item["sku"] for item in search.search("яйца С01")], [203])
                self.assertEqual([item["sku"] for item in search.search("соус С0")], [200])
                self.assertEqual(search.search("соус С0 5оо"), [])

    def test_short_egg_queries_preserve_prepositions_and_other_codes(self) -> None:
        catalog = pd.DataFrame({
            "sku": [1, 2, 3, 4, 5, 6],
            "sku_name": ["Яйца куриные СО, Волжанин", "Яйца куриные С0", "Яйца куриные С1 со специями",
                         "Яйца куриные С1, серия С01", "Соус СО", "Соус С0"],
            "category": ["Яйца"] * 4 + ["Соусы"] * 2,
        })
        search = CatalogSearcher(catalog)
        for grade in ("СО", "С0", "CO", "C0", "со"):
            for phrase in ("яйца", "куриные"):
                self.assertEqual([r["sku"] for r in search.search(f"{phrase} {grade}")], [1, 2])
            self.assertEqual([r["sku"] for r in search.search(f"{grade} Волжанин")], [1])
        self.assertEqual([r["sku"] for r in search.search("Яйца куриные СО, Волжанин")], [1])
        self.assertEqual([r["sku"] for r in search.search("соус СО")], [5])
        self.assertEqual([r["sku"] for r in search.search("соус С0")], [6])
        self.assertEqual([r["sku"] for r in search.search("Яйца куриные С1 со специями")], [3])

    def test_measurements_match_complete_values_and_preserve_sku(self) -> None:
        search = CatalogSearcher(pd.DataFrame({
            "sku": [1, 2, 3, 4, 5, 1000],
            "sku_name": ["Молоко 1 л, 3,2%", "Молоко 1000мл 3.2 %", "Молоко 950 мл",
                         "Молоко 11 л", "Молоко 0,1л", "Торт Птичье молоко 13,2%"],
            "category": "Продукты",
        }))
        for unit in ("1 л", "1л", "1000 мл", "1000мл", "3,2%", "3.2%"):
            self.assertCountEqual([row["sku"] for row in search.search("молоко " + unit)], [1, 2], unit)
        self.assertEqual(search.search("1000")[0]["sku"], 1000)

    def test_grade_uses_egg_category_and_excludes_other_products_with_prepositions(self) -> None:
        search = CatalogSearcher(pd.DataFrame({
            "sku": [1, 2], "sku_name": ["Куриные СО 10 шт, Волжанин", "Колбаски куриные со специями, 10 шт"],
            "category": ["Яйца", "Колбаски"],
        }))
        for query in ("куриные СО", "куриные С0", "СО Волжанин", "СО 10 шт"):
            self.assertEqual([row["sku"] for row in search.search(query)], [1], query)
        self.assertEqual([row["sku"] for row in search.search("со специями")], [2])

    def test_interest_uses_full_catalog_matches_only_for_train_visits(self) -> None:
        search = CatalogSearcher(pd.DataFrame({
            "sku": range(1, 23), "sku_name": ["Колбаса Докторская"] * 21 + ["Яйца С1, серия С01"],
            "category": ["Колбасы"] * 21 + ["Яйца"],
        }))
        self.assertEqual(len(search.search("колбасу")), 20)
        raw = raw_events([(1, "2024-03-01 10:00", "search", None), (1, "2024-03-01 10:01", "search", None),
                          (1, "2024-03-01 10:02", "search", None), (1, "2024-03-02 10:00", "search", None),
                          (1, "2024-03-02 10:01", "to_cart", 21), (1, "2024-03-02 10:02", "to_cart", 22),
                          (2, "2024-03-01 10:03", "view", 21), (2, "2024-03-02 10:00", "to_cart", 21)])
        raw.loc[:3, "search_query"] = ["колбасу", "колбасу", "яйца С0", "колбасу"]
        events = clean_events(raw)
        events["session_id"] = events["timestamp"].dt.day
        meta = events.groupby(["session_id", "user_client_id"], as_index=False).agg(session_start_ts=("timestamp", "min"))
        meta["split"] = np.where((meta.user_client_id == 2) & (meta.session_id == 1), "val", "train")
        counts = interest_before_first_add(events, meta, search).set_index(["user_client_id", "sku"])
        self.assertEqual(counts.loc[(1, 21), "search_count"], 2)
        self.assertEqual(counts.loc[(1, 21), "search_same_session_count"], 1)
        self.assertEqual(counts.loc[(1, 22), "search_count"], 0)
        self.assertEqual(counts.loc[(2, 21), "view_count"], 0)

    def test_search_accepts_accusative_when_literal_product_name_is_missing(self) -> None:
        catalog = pd.DataFrame({
            "sku": [1, 2, 3, 4], "sku_name": ["Колбаса Докторская", "Колбаса Салями", "Паста к супу", "Вода"],
            "category": ["Мясо", "Мясо", "Бакалея", "Напитки"],
        })
        for storage in ("python", "pyarrow"):
            with self.subTest(storage=storage), pd.option_context("mode.string_storage", storage):
                search = CatalogSearcher(catalog)
                self.assertEqual([item["sku"] for item in search.search("КОЛБАСУ")], [1, 2])
                self.assertEqual([item["sku"] for item in search.search("колбасу доктор")], [1])
                self.assertEqual(search.search("колбасу сыр"), [])
                self.assertEqual(search.search("0001"), [])
                self.assertEqual(search.search("супу")[0]["sku"], 3)
                self.assertEqual(search.search("воду")[0]["sku"], 4)

    def test_end_to_end_parquet_and_inventory(self) -> None:
        meta, targets, catalog = profile_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, processed = root / "raw", root / "processed"
            (raw / "product_information").mkdir(parents=True)
            catalog.rename(columns={"sku": "item_id", "sku_name": "name", "category": "category_name"}).to_parquet(raw / "product_information/part.parquet")
            joined = targets.merge(meta, on=["session_id", "user_client_id"])
            for day in pd.date_range("2024-03-01", "2024-04-30"):
                subset = joined.loc[joined.session_start_ts.dt.normalize().eq(day)]
                for action in ACTIONS:
                    directory = raw / f"user_actions_3_months/date={day.date()}/action_type={action}"
                    directory.mkdir(parents=True)
                    rows = [(int(r.user_client_id), r.session_start_ts, action, int(r.sku)) for r in subset.itertuples()] if action == "to_cart" else []
                    frame = raw_events(rows).astype({"user_id": "Int64", "item_id": "Int64", "timestamp": "datetime64[ns]", "action_type": "string", "search_query": "string"})
                    frame.to_parquet(directory / "part.parquet", index=False)
            run_data_pipeline(str(raw), str(processed), val_start="2024-04-01", test_start="2024-04-20")
            self.assertEqual(len(list(processed.glob("*.parquet"))), 5)
            products = pd.read_parquet(processed / "sku_catalog_clean.parquet")
            self.assertTrue(products["semantic_signature"].notna().all())
            self.assertEqual(str(products["semantic_group"].dtype), "int64")
            events = pd.read_parquet(processed / "events_sessionized.parquet")
            actual = pd.read_parquet(processed / "session_targets.parquet")
            self.assertEqual(str(events.is_cart_add.dtype), "int8")
            self.assertEqual(str(actual.target.dtype), "int8")
            self.assertEqual(str(actual.sku.dtype), "int64")
            self.assertEqual(len(json.loads((processed / "personas_presets.json").read_text())), 4)
            sampled, _, _ = load_raw_data(raw, sample_mod=2, sample_rem=1)
            self.assertEqual(set(sampled.user_client_id), {1, 3})
            with self.assertRaises(ValueError):
                load_raw_data(raw, sample_mod=0)
            missing = raw / "user_actions_3_months/date=2024-03-01/action_type=search/part.parquet"
            missing.unlink()
            with self.assertRaises(ValueError):
                inspect_raw_data(raw)


if __name__ == "__main__":
    unittest.main()
