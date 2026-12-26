"""HTTP-проверки локального стенда."""

import json
import socket
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import quote

import pandas as pd
import uvicorn

from backend.api import create_app
from src.contracts import generate_synthetic_benchmark, validate_api_session_response
from src.explainer import CartExplainer
from src.feature_store import FeatureStore
from src.modeling_and_eval import CartRanker


MILK = ("Молоко 1 л, 3,2%, ЭкоНива, ультрапастеризованное", "Стерилизованное молоко")
BREAD = ("Хлеб Дарницкий, половинка 350 г, Коломенский, в нарезке", "Темный хлеб")


class DemoApiTests(unittest.TestCase):
    """Запускает сервер на временном порту с изолированными данными."""

    def setUp(self) -> None:
        """Создает минимальный фронтенд и поднимает сервер."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        temp_dir = Path(directory.name)
        frontend = temp_dir / "frontend"
        frontend.mkdir()
        (frontend / "index.html").write_text("<h1>Стенд</h1>", encoding="utf-8")
        (frontend / "app.js").write_text("window.demoLoaded = true;", encoding="utf-8")
        (frontend / "api").mkdir()
        (frontend / "api" / "personas").write_text("Статический файл", encoding="utf-8")
        self.personas_path = temp_dir / "personas_presets.json"

        server = uvicorn.Server(uvicorn.Config(
            create_app(frontend, self.personas_path),
            log_level="error",
            ws="none",
        ))
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        self.port = listener.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        self.addCleanup(self.stop_server, server, thread)
        deadline = time.monotonic() + 5
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                self.fail("HTTP-сервер не запустился")
            time.sleep(0.01)

    def stop_server(self, server: uvicorn.Server, thread: Thread) -> None:
        """Останавливает сервер до закрытия сокета и удаления файлов."""
        server.should_exit = True
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), "HTTP-сервер продолжает работать")

    def request(self, path: str, payload: dict | None = None) -> tuple[int, dict[str, str], str]:
        """Отправляет HTTP-запрос и читает ответ."""
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
            if payload is None:
                connection.request("GET", path)
            else:
                connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            response = connection.getresponse()
            headers = {key.lower(): value for key, value in response.getheaders()}
            body = response.read().decode("utf-8")

            return response.status, headers, body

    def get(self, path: str) -> tuple[int, dict[str, str], str]:
        """Читает ответ на GET."""
        return self.request(path)

    def post(self, endpoint: str, data: dict, expected: int = 200) -> tuple[dict[str, str], dict]:
        """Проверяет HTTP-статус и контракт успешного ответа."""
        status, headers, body = self.request("/api/session/" + endpoint, data)
        self.assertEqual(status, expected, body)
        response = json.loads(body)
        if expected == 200:
            validate_api_session_response(response)
            self.assertEqual(response["model_telemetry"]["draft_size"], len(response["draft"]))
        return headers, response

    def get_personas(self) -> tuple[dict[str, str], list[dict]]:
        """Читает успешный ответ со списком профилей."""
        status, headers, body = self.get("/api/personas")
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("application/json"))
        profiles = json.loads(body)
        self.assertIsInstance(profiles, list)

        return headers, profiles

    def test_serves_index_and_assets(self) -> None:
        """Проверяет раздачу HTML и статических ресурсов."""
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/html"))
        self.assertEqual(body, "<h1>Стенд</h1>")
        status, _, body = self.get("/app.js")
        self.assertEqual(status, 200)
        self.assertEqual(body, "window.demoLoaded = true;")

    def test_search_uses_local_index_and_limit(self) -> None:
        """Находит товары по бренду и сохраняет индекс между запросами."""
        path = self.personas_path.with_name("sku_catalog_clean.parquet")
        catalog = pd.DataFrame({
            "sku": [22, 11],
            "sku_name": ["Сыр", "Молоко"],
            "category": ["Продукты", "Продукты"],
            "brand": ["Ферма", "Ферма"],
        })
        catalog.to_parquet(path)
        url = "/api/catalog/search?q=" + quote("ФЕРМА")
        status, headers, body = self.get(url + "&limit=1")
        self.assertEqual(status, 200)
        self.assertEqual(headers["x-catalog-source"], "parquet")
        self.assertEqual(json.loads(body), [{"sku": 11, "sku_name": "Молоко", "category": "Продукты"}])
        catalog.iloc[:1].to_parquet(path)
        self.assertEqual([row["sku"] for row in json.loads(self.get(url)[2])], [11, 22])
        self.assertEqual(self.get(url + "&limit=-1")[0], 422)

    def test_search_marks_demo_catalog(self) -> None:
        """При отсутствии файла молоко можно найти в демонстрационном каталоге."""
        status, headers, body = self.get("/api/catalog/search?q=" + quote("молоко"))
        self.assertEqual(status, 200)
        self.assertEqual(headers["x-catalog-source"], "demo")
        self.assertIn("молоко", json.loads(body)[0]["sku_name"].lower())
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=xyz")[2]), [])

    def test_starter_products_match_real_catalog_without_profile_files(self) -> None:
        """Карточки первого визита доступны и без файлов, старые заглушки купить нельзя."""
        path = Path(__file__).resolve().parents[1] / "data/processed/personas_presets.json"
        profiles = json.loads(path.read_text(encoding="utf-8"))
        catalog = {item["sku"]: (item["sku_name"], item["category"])
                   for profile in profiles for visit in profile["visits"] for item in visit["items"]}
        _, cold = self.post("init", {})
        self.assertEqual(len(cold["explore"]), 8)
        self.assertEqual(len({item["sku"] for item in cold["explore"]}), 8)
        for card in cold["explore"]:
            self.assertEqual((card["sku_name"], card["category"]), catalog[card["sku"]])
        for sku in (101, 102, 201, 202, 203, 301, 302):
            rows = json.loads(self.get(f"/api/catalog/search?q={sku}")[2])
            self.assertNotIn(sku, [item["sku"] for item in rows])
            self.post("purchase", {"playground_session_id": cold["playground_session_id"],
                                   "days_passed": 1, "items": [{"sku": sku, "qty": 1}]}, 422)

    def test_demo_egg_search_accepts_zero_and_letter_o(self) -> None:
        """Оба написания категории находят те же три карточки из профиля."""
        profile = self.write_profile()
        cards = [
            {"sku": 96996, "sku_name": "Яйца куриные отборные СО 10 шт, Ozon fresh", "category": "Яйца"},
            {"sku": 130073, "sku_name": "Яйца куриные 10 шт, Ozon fresh, отборные СО, коричневые", "category": "Яйца"},
            {"sku": 164779, "sku_name": "Яйца куриные СО, 10 шт, Волжанин", "category": "Яйца"},
        ]
        profile["visits"][0]["items"] = [dict(card, qty=1) for card in cards]
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        for query in ("яйца СО", "яйца С0"):
            status, headers, body = self.get("/api/catalog/search?q=" + quote(query))
            self.assertEqual(status, 200)
            self.assertEqual(headers["x-catalog-source"], "demo")
            self.assertEqual(json.loads(body), cards)
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=96996")[2]), cards[:1])

    def test_demo_search_includes_unique_products_from_all_profiles(self) -> None:
        """Удаленную из корзины позицию можно найти по названию или точному SKU."""
        first = self.write_profile()
        second = self.write_profile(persona_id="q", user_client_id=2)
        second["visits"][2]["items"].append({"sku": 8801, "qty": 1, "sku_name": "Груша", "category": "Фрукты"})
        self.personas_path.write_text(json.dumps([first, second]), encoding="utf-8")
        _, state = self.post("init", {"persona_id": "p", "visit_index": 2})
        card = next(row for row in state["draft"] if row["sku"] == 801)
        for query in (card["sku_name"], "801"):
            status, headers, body = self.get("/api/catalog/search?q=" + quote(query))
            self.assertEqual(status, 200)
            self.assertEqual(headers["x-catalog-source"], "demo")
            matches = json.loads(body)
            self.assertTrue(matches, query)
            self.assertEqual(matches[0], {"sku": 801, "sku_name": "Ананас", "category": "Фрукты"})
            self.assertEqual(sum(row["sku"] == 801 for row in matches), 1)
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=8801")[2]),
                         [{"sku": 8801, "sku_name": "Груша", "category": "Фрукты"}])
        _, cold = self.post("init", {})
        self.assertEqual({row["sku"] for row in cold["explore"]}, {43149, 43157, 50822, 87783, 96996, 133567, 161368, 241182})

    def test_demo_search_falls_back_when_profiles_are_broken(self) -> None:
        """Ошибки файла профилей не ломают поиск и ручную покупку базовых товаров."""
        self.personas_path.write_text("[", encoding="utf-8")
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=43149")[2])[0]["sku_name"], MILK[0])
        _, cold = self.post("init", {})
        self.post("purchase", {"playground_session_id": cold["playground_session_id"], "days_passed": 1,
                               "items": [{"sku": 43149, "qty": 1}]})

    def test_invalid_catalog_does_not_enable_demo(self) -> None:
        """Поврежденный каталог дает ошибку загрузки."""
        self.personas_path.with_name("sku_catalog_clean.parquet").write_bytes(b"bad")
        status, headers, _ = self.get("/api/catalog/search?q=xyz")
        self.assertEqual(status, 500)
        self.assertNotEqual(headers.get("x-catalog-source"), "demo")

    def test_empty_start_and_distinct_sessions(self) -> None:
        """Новый покупатель получает свой ID и выдачу без покупок."""
        headers, first = self.post("init", {})
        _, second = self.post("init", {})
        self.assertTrue(first["playground_session_id"].strip())
        self.assertNotEqual(first["playground_session_id"], second["playground_session_id"])
        self.assertEqual(first["visit_number"], 1)
        self.assertEqual(first["history_summary"], [])
        self.assertEqual(first["draft"], [])
        self.assertEqual(set(first["explore"][0]), {
            "sku", "sku_name", "category", "pred_prob", "reason_tag", "reason_text",
        })
        self.assertEqual(first["model_telemetry"], {
            "model_version": "time_decay", "draft_size": 0,
            "is_cold_start": True, "last_visit_hit_rate": 0.0,
        })
        self.assertEqual(headers["x-catalog-source"], "demo")
        self.assertEqual(headers["x-model-source"], "demo")
        self.assertEqual(headers["x-train-source"], "empty")
        self.assertTrue(all(row["reason_tag"] == "model_score" for row in first["explore"]))
        for item in first["explore"]:
            self.assertEqual(item["pred_prob"], 0)
            self.assertIn("из каталога", item["reason_text"])
            self.assertNotIn("0%", item["reason_text"])

    def test_profile_only_uses_earlier_visits(self) -> None:
        """Оставляет пустые визиты и дробный интервал, скрывает текущую и будущую корзины."""
        visits = [
            {"visit_index": 1, "timestamp": "2026-10-01T10:00:00Z", "days_since_prev": 0, "items": []},
            {"visit_index": 2, "timestamp": "2026-10-01T19:00:00+03:00", "days_since_prev": 0.25,
             "items": [{"sku": 800, "qty": 2}]},
            {"visit_index": 3, "timestamp": "2026-10-02T16:00:00", "days_since_prev": 1,
             "items": [{"sku": 900, "qty": 3}]},
            {"visit_index": 4, "timestamp": "2026-10-03T16:00:00", "days_since_prev": 1,
             "items": [{"sku": 1000, "qty": 1}]},
        ]
        profile = {"persona_id": "p", "user_client_id": "customer", "title": "Профиль",
                   "description": "", "visits": visits}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        _, first = self.post("init", {"persona_id": "p"})
        self.assertEqual(first["visit_number"], 1)
        self.assertTrue(first["model_telemetry"]["is_cold_start"])
        _, empty = self.post("init", {"persona_id": "p", "visit_index": 2})
        self.assertTrue(empty["model_telemetry"]["is_cold_start"])
        headers, third = self.post("init", {"persona_id": "p", "visit_index": 3})
        self.assertEqual(headers["x-history-source"], "purchases")
        self.assertEqual(third["visit_number"], 3)
        self.assertEqual(third["current_virtual_date"], "2026-10-02T16:00:00")
        self.assertEqual(third["history_summary"], [
            {"visit_number": 1, "date": "2026-10-01T10:00:00+00:00", "days_passed": 0.25, "items_count": 0},
            {"visit_number": 2, "date": "2026-10-01T19:00:00+03:00", "days_passed": 1, "items_count": 2},
        ])
        self.assertFalse(third["model_telemetry"]["is_cold_start"])
        self.assertEqual([row["sku"] for row in third["draft"]], [800])
        self.assertEqual(third["draft"][0]["recommended_qty"], 2)
        self.assertIn("800", third["draft"][0]["sku_name"])
        self.assertTrue({row["sku"] for row in third["explore"]}.isdisjoint({900, 1000}))
        _, fresh = self.post("init", {})
        self.assertNotIn(800, [row["sku"] for row in fresh["explore"]])

    def write_profile(self, **fields: object) -> dict:
        """Создает профиль с одним совпадением SKU с демокаталогом и двумя будущими товарами."""
        visits = [
            {"visit_index": 1, "timestamp": "2026-02-01T10:00:00", "days_since_prev": 0, "items": [
                {"sku": 801, "qty": 2, "sku_name": "Ананас", "category": "Фрукты"},
                {"sku": 43149, "qty": 1, "sku_name": "Тыква", "category": "Овощи"},
            ]},
            {"visit_index": 2, "timestamp": "2026-02-02T10:00:00", "days_since_prev": 1, "items": [
                {"sku": 802, "qty": 1, "sku_name": "Батон", "category": "Хлеб"},
            ]},
            {"visit_index": 3, "timestamp": "2026-02-03T10:00:00", "days_since_prev": 1, "items": [
                {"sku": 803, "qty": 1, "sku_name": "Кефир", "category": "Молочное"},
            ]},
        ]
        profile = {"persona_id": "p", "user_client_id": 1, "title": "Профиль",
                   "description": "", "visits": visits, **fields}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        return profile

    def test_profile_metadata_stays_in_known_history(self) -> None:
        """Карточки сохраняют данные профиля после повторной покупки и не меняют общий каталог."""
        self.write_profile()
        _, start = self.post("init", {"persona_id": "p", "visit_index": 2})
        _, later = self.post("purchase", {"playground_session_id": start["playground_session_id"],
                                         "days_passed": 7, "items": [{"sku": 801, "qty": 1}]})
        for state in (start, later):
            cards = {row["sku"]: (row["sku_name"], row["category"]) for row in state["draft"] + state["explore"]}
            self.assertEqual(cards[801], ("Ананас", "Фрукты"))
            self.assertEqual(cards[43149], ("Тыква", "Овощи"))
            self.assertTrue({802, 803}.isdisjoint(cards))
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=43149")[2])[0]["sku_name"], MILK[0])

    def test_profile_hit_rate_uses_the_draft_before_the_last_purchase(self) -> None:
        """На шаге 3 сравниваем прогноз шага 2 с покупкой шага 2 по уникальным SKU."""
        visits = self.write_profile()["visits"]
        visits[1]["items"].append({"sku": 801, "qty": 5})
        self.write_profile(visits=visits)
        _, state = self.post("init", {"persona_id": "p", "visit_index": 3})
        self.assertEqual(state["model_telemetry"]["last_visit_hit_rate"], 0.5)
        self.assertEqual(len(state["history_summary"]), 2)
        self.assertEqual(state["history_summary"][-1]["items_count"], 6)
        _, next_state = self.post("purchase", {"playground_session_id": state["playground_session_id"],
                                               "items": [{"sku": 801, "qty": 1}], "days_passed": 1,
                                               "expected_visit_number": 3})
        self.assertEqual(next_state["model_telemetry"]["last_visit_hit_rate"], 1.0)

    def test_feature_store_fits_the_session_catalog(self) -> None:
        """При одном срезе train разные карточки одного SKU требуют отдельного расчета."""
        first = self.write_profile()
        second = self.write_profile(persona_id="q", user_client_id=2)
        second["visits"][0]["items"][1] = {"sku": 43149, "qty": 1}
        self.personas_path.write_text(json.dumps([first, second]), encoding="utf-8")
        with patch.object(FeatureStore, "fit", autospec=True, side_effect=FeatureStore.fit) as fit:
            for profile in ("p", "q", "p"):
                self.post("init", {"persona_id": profile, "visit_index": 3})

        products = [("Тыква", "Овощи"), MILK]
        # У каждого профиля свой каталог до и после второй покупки.
        self.assertEqual(fit.call_count, 4)
        catalogs = [call.args[2].set_index("sku") for call in fit.call_args_list]
        for product, before, after in zip(products, catalogs[::2], catalogs[1::2]):
            self.assertNotIn(802, before.index)
            self.assertEqual(after.loc[802, "category"], "Хлеб")
            for catalog in (before, after):
                self.assertEqual(tuple(catalog.loc[43149, ["sku_name", "category"]]), product)
                self.assertEqual(catalog.loc[801, "category"], "Фрукты")
                self.assertNotIn(803, catalog.index)

    def test_partial_profile_metadata_does_not_mix_with_demo_products(self) -> None:
        """При совпадении SKU разные товары не обмениваются названием и категорией."""
        visits = self.write_profile()["visits"]
        visits[0]["items"] = [{"sku": 43149, "qty": 1, "category": "Овощи"},
                              {"sku": 43157, "qty": 1, "sku_name": "Чай"}]
        self.write_profile(visits=visits)
        _, state = self.post("init", {"persona_id": "p", "visit_index": 2})
        cards = {row["sku"]: (row["sku_name"], row["category"]) for row in state["draft"]}
        self.assertEqual(cards, {43149: ("Товар 43149", "Овощи"), 43157: ("Чай", "Без категории")})

    def test_catalog_metadata_takes_priority_over_profile(self) -> None:
        """При наличии справочника карточка берется из parquet."""
        self.write_profile()
        catalog = pd.DataFrame({"sku": [801], "sku_name": ["Ананас 1 кг"], "category": ["Тропические"]})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        _, state = self.post("init", {"persona_id": "p", "visit_index": 2})
        self.assertEqual([(row["sku_name"], row["category"]) for row in state["draft"]],
                         [("Ананас 1 кг", "Тропические")])
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=802")[2]), [])
        self.post("purchase", {"playground_session_id": state["playground_session_id"], "days_passed": 1,
                               "items": [{"sku": 802, "qty": 1}]}, 422)

    def get_presets(self) -> dict[str, dict]:
        """Проверяет публичную схему пресетов и уникальность идентификаторов."""
        status, _, body = self.get("/api/presets")
        self.assertEqual(status, 200, body)
        presets = json.loads(body)
        self.assertIsInstance(presets, list)
        for preset in presets:
            self.assertTrue(preset["title"].strip())
            self.assertIsInstance(preset["init"], dict)
            if "purchase" in preset:
                self.assertEqual(set(preset["purchase"]), {"items", "days_passed"})
        result = {preset["preset_id"]: preset for preset in presets}
        self.assertEqual(len(result), len(presets))
        return result

    def test_demo_presets_match_manual_sessions_without_files(self) -> None:
        """Каждая кнопка воспроизводит обычные запросы и открывает свою сессию."""
        presets = self.get_presets()
        self.assertEqual(set(presets), {"cold", "regular", "day_1", "day_7", "addition_1", "addition_2"})
        self.assertEqual(presets["cold"]["init"], {})
        _, cold = self.post("init", {"preset_id": "cold"})
        self.assertEqual(cold["history_summary"], [])
        self.assertTrue(cold["model_telemetry"]["is_cold_start"])
        self.assertEqual(presets["day_1"]["init"], presets["day_7"]["init"])
        self.assertEqual(presets["day_1"]["purchase"]["items"], presets["day_7"]["purchase"]["items"])
        for days in (1, 7):
            self.assertEqual(presets[f"day_{days}"]["purchase"]["days_passed"], days)
        first, second = (presets[key] for key in ("addition_1", "addition_2"))
        self.assertEqual(first["init"], second["init"])
        self.assertEqual(first["purchase"]["days_passed"], second["purchase"]["days_passed"])
        a, b = first["purchase"]["items"], second["purchase"]["items"]
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1]["sku"], b[1]["sku"])
        for name in ("regular", "day_1", "day_7", "addition_1", "addition_2"):
            with self.subTest(preset=name):
                preset = presets[name]
                _, manual = self.post("init", preset["init"])
                self.assertTrue(manual["history_summary"])
                if "purchase" in preset:
                    _, manual = self.post("purchase", {
                        **preset["purchase"], "playground_session_id": manual["playground_session_id"],
                        "expected_visit_number": manual["visit_number"],
                    })
                _, direct = self.post("init", {"preset_id": name})
                self.assertNotEqual(direct.pop("playground_session_id"), manual.pop("playground_session_id"))
                self.assertEqual(direct, manual)

    def profile_additions(self, tea_sku: int = 901) -> list[dict]:
        """Возвращает пару пресетов U1 с названием добавки в заголовке."""
        init = {"persona_id": "p", "visit_index": 2}
        return [
            {"preset_id": f"addition_{i}", "title": f"База + {name}", "init": init, "purchase": {
                "items": [{"sku": 801, "qty": 1}, {"sku": sku, "qty": 1}], "days_passed": 7,
            }} for i, (sku, name) in enumerate(((tea_sku, "Чай"), (902, "Кофе")), 1)
        ]

    def test_profile_presets_recommend_only_purchased_additions(self) -> None:
        """Добавка доступна вручную, в рекомендации она попадает после покупки."""
        additions = self.profile_additions()
        profile = self.write_profile(demo_presets=[
            {"preset_id": "cold", "title": "Новый пользователь", "init": {}}, *additions,
        ])
        presets = self.get_presets()
        self.assertEqual([presets["addition_1"], presets["addition_2"]], additions)
        self.assertEqual(self.get_personas()[1], [profile])
        _, normal = self.post("init", additions[0]["init"])
        _, first = self.post("init", {"preset_id": "addition_1"})
        _, other = self.post("init", {"preset_id": "addition_1"})
        self.assertNotEqual(first["playground_session_id"], other["playground_session_id"])
        self.assertEqual(first["visit_number"], 3)
        self.assertEqual(first["current_virtual_date"], "2026-02-09T10:00:00")
        self.assertEqual(first["history_summary"][:-1], normal["history_summary"])
        self.assertEqual(first["model_telemetry"]["last_visit_hit_rate"], 0.5)
        cards = {row["sku"]: row for row in first["draft"] + first["explore"]}
        self.assertTrue({802, 803, 902}.isdisjoint(cards))
        self.assertEqual((cards[901]["sku_name"], cards[901]["category"]), ("Чай", "Без категории"))
        order = {"playground_session_id": first["playground_session_id"], "expected_visit_number": 3,
                 "days_passed": 1, "items": [{"sku": 901, "qty": 2}]}
        self.post("purchase", {**order, "items": [{"sku": 999, "qty": 1}]}, 422)
        _, manual = self.post("purchase", {**order, "playground_session_id": normal["playground_session_id"],
                                           "expected_visit_number": 2})
        manual_cards = {row["sku"]: row["sku_name"] for row in manual["draft"] + manual["explore"]}
        self.assertEqual(manual_cards[901], "Чай")
        _, after = self.post("purchase", order)
        self.assertEqual(after["visit_number"], 4)
        self.assertEqual(self.post("purchase", order)[1], after)

    def test_manual_demo_purchase_uses_search_metadata(self) -> None:
        """Карточки из будущего визита и пресета сохраняются при ручной покупке."""
        additions = self.profile_additions()
        additions[1]["title"] = "База + Вода газированная Рычал-Су, 1 л"
        self.write_profile(demo_presets=additions)
        _, start = self.post("init", {"persona_id": "p", "visit_index": 2})
        self.assertTrue({803, 901, 902}.isdisjoint(row["sku"] for row in start["draft"] + start["explore"]))
        expected = {803: ("Кефир", "Молочное"), 902: ("Вода газированная Рычал-Су, 1 л", "Газированная")}
        items = []
        for sku, (name, category) in expected.items():
            for query in (name, str(sku)):
                matches = json.loads(self.get("/api/catalog/search?q=" + quote(query))[2])
                self.assertEqual(matches, [{"sku": sku, "sku_name": name, "category": category}])
            items.append({"sku": sku, "qty": 1})
        _, later = self.post("purchase", {"playground_session_id": start["playground_session_id"],
                                          "days_passed": 7, "items": items})
        cards = {row["sku"]: (row["sku_name"], row["category"]) for row in later["draft"] + later["explore"]}
        for sku, product in expected.items():
            self.assertEqual(cards[sku], product)
        self.assertTrue({802, 901}.isdisjoint(cards))

    def test_demo_search_skips_broken_cards_and_invalid_additions(self) -> None:
        """Некорректный Unicode и неполная пара добавок не мешают искать остальные позиции."""
        visits = self.write_profile()["visits"]
        visits[2]["items"][0]["sku_name"] = "\ud800"
        self.write_profile(visits=visits, demo_presets=self.profile_additions()[:1])
        for sku in (901, 803):
            status, _, body = self.get(f"/api/catalog/search?q={sku}")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), [])
        self.assertEqual(json.loads(self.get("/api/catalog/search?q=801")[2]),
                         [{"sku": 801, "sku_name": "Ананас", "category": "Фрукты"}])

    def test_demo_additions_keep_categories_after_purchase(self) -> None:
        """Без parquet подписи двух добавок остаются в пределах их сессий."""
        additions = self.profile_additions()
        additions[0]["title"] = "База + Молоко пастеризованное 2,5% 930 мл"
        additions[1]["title"] = "База + Вода газированная Рычал-Су, 1 л"
        self.write_profile(demo_presets=additions)
        for key, sku, category in (("addition_1", 901, "Пастеризованное молоко"), ("addition_2", 902, "Газированная")):
            with self.subTest(preset=key):
                _, first = self.post("init", {"preset_id": key})
                _, second = self.post("purchase", {"playground_session_id": first["playground_session_id"],
                                                   "days_passed": 1, "items": [{"sku": sku, "qty": 1}]})
                for state in (first, second):
                    cards = {row["sku"]: row["category"] for row in state["draft"] + state["explore"]}
                    self.assertEqual(cards[sku], category)
                    self.assertEqual({901, 902}.intersection(cards), {sku})

    def test_preset_uses_category_from_full_catalog(self) -> None:
        """При наличии справочника заголовок пресета не определяет категорию."""
        additions = self.profile_additions()
        additions[0]["title"] = "База + Молоко пастеризованное 2,5% 930 мл"
        self.write_profile(demo_presets=additions)
        catalog = pd.DataFrame({"sku": [801, 901, 902], "sku_name": ["Ананас", "Молоко", "Кофе"],
                                "category": ["Фрукты", "Молочные продукты", "Напитки"]})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        _, state = self.post("init", {"preset_id": "addition_1"})
        cards = {row["sku"]: row["category"] for row in state["draft"] + state["explore"]}
        self.assertEqual(cards[901], "Молочные продукты")

    def test_preset_addition_does_not_inherit_unrelated_demo_category(self) -> None:
        """Под номером 43157 в пресете U1 чай, в обычной и автоматической покупке хлеб."""
        self.write_profile(demo_presets=self.profile_additions(tea_sku=43157))
        _, tea = self.post("init", {"preset_id": "addition_1"})
        self.write_profile()
        _, automatic = self.post("init", {"preset_id": "addition_1"})
        _, start = self.post("init", {})
        _, manual = self.post("purchase", {"playground_session_id": start["playground_session_id"],
                                          "items": [{"sku": 43157, "qty": 1}], "days_passed": 1})
        for state, expected in ((tea, ("Чай", "Без категории")), (automatic, BREAD), (manual, BREAD)):
            cards = {row["sku"]: (row["sku_name"], row["category"]) for row in state["draft"]}
            self.assertEqual(cards[43157], expected)

    def test_presets_skip_short_profiles(self) -> None:
        """При одном визите нет завершенной истории."""
        profile = self.write_profile()
        self.write_profile(visits=profile["visits"][:1])
        self.assertEqual(set(self.get_presets()), {"cold"})
        self.post("init", {"preset_id": "regular"}, 404)

    def test_presets_with_small_catalog(self) -> None:
        """Одна позиция из справочника подходит для сравнения сроков."""
        self.write_profile()
        catalog = pd.DataFrame({"sku": [801], "sku_name": ["Ананас"], "category": ["Фрукты"]})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        presets = self.get_presets()
        self.assertEqual(set(presets), {"cold", "regular", "day_1", "day_7"})
        for key in presets:
            self.post("init", {"preset_id": key})

    def test_presets_find_profile_with_two_available_additions(self) -> None:
        """Если в первом профиле все уже куплено, второй все еще подходит для сравнения."""
        first = self.write_profile()
        second = self.write_profile(persona_id="other", visits=first["visits"][1:])
        self.personas_path.write_text(json.dumps([first, second]), encoding="utf-8")
        catalog = pd.DataFrame({"sku": [43149, 801, 802], "sku_name": ["Тыква", "Ананас", "Батон"],
                                "category": ["Овощи", "Фрукты", "Хлеб"]})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        presets = self.get_presets()
        self.assertIn("addition_1", presets)
        for key in ("addition_1", "addition_2"):
            self.assertEqual(presets[key]["init"], {"persona_id": "other", "visit_index": 3})
            self.post("init", {"preset_id": key})

    def test_preset_request_requires_one_nonblank_id(self) -> None:
        """Нельзя объединять пресет с полями ручного старта и своей покупкой."""
        self.post("init", {"preset_id": "missing"}, 404)
        for value in (True, 123, " ", "", None):
            self.post("init", {"preset_id": value}, 422)
        for extra in ({"persona_id": None}, {"persona_id": "demo-core"}, {"visit_index": 1}, {"purchase": {}}):
            self.post("init", {"preset_id": "cold", **extra}, 422)

    def test_invalid_preset_configuration_leaves_manual_init_available(self) -> None:
        """Ошибки настройки получают отдельный JSON-ответ без публикации поврежденного сценария."""
        cold = {"preset_id": "cold", "title": "Старт", "init": {}}
        invalid_items = self.profile_additions()
        invalid_items[0]["purchase"]["items"][0] = [["sku", 801], ["qty", 1]]
        for broken in (None, {}, [None], [cold, cold], invalid_items, [{**cold, "title": " "}],
                       [{**cold, "preset_id": "addition_1"}], [{**cold, "purchase": {}}]):
            with self.subTest(config=broken):
                self.write_profile(demo_presets=broken)
                status, _, body = self.get("/api/presets")
                self.assertEqual(status, 500)
                self.assertEqual(set(json.loads(body)), {"detail"})
                self.post("init", {"preset_id": "cold"}, 500)
        self.post("init", {"persona_id": "p", "visit_index": 2})

    def test_profile_keeps_past_interest_and_only_confirmed_purchases(self) -> None:
        """Сдвиг времени не открывает чужие события и продолжение реального профиля."""
        visits = [
            {"visit_index": 1, "timestamp": "2026-02-01T10:00:00+03:00", "days_since_prev": 0,
             "items": [{"sku": 43149, "qty": 2}]},
            {"visit_index": 2, "timestamp": "2026-02-08T10:00:00+03:00", "days_since_prev": 7,
             "items": [{"sku": 133567, "qty": 1}]},
        ]
        profile = {"persona_id": "p", "user_client_id": 7, "title": "Профиль",
                   "description": "", "visits": visits}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        rows = [
            (7, 40, "01-31 06:00", "click", 43157),
            (7, 41, "02-01 07:00", "view", 87783),
            (7, 41, "02-01 07:01", "search", None),
            (7, 41, "02-01 07:02", "favorite", 87783),
            (7, 41, "02-01 07:03", "to_cart", 43149),
            (8, 42, "02-01 07:04", "view", 96996),
            (7, 43, "02-08 07:00", "view", 133567),
            (7, 43, "02-08 07:01", "to_cart", 133567),
            (7, 44, "02-15 07:00", "favorite", 161368),
        ]
        events = pd.DataFrame(rows, columns=["user_client_id", "session_id", "timestamp", "action_type", "sku"])
        events["timestamp"] = pd.to_datetime("2026-" + events["timestamp"], utc=True)
        events["sku"] = events["sku"].astype("Int64")
        events["action_family"] = events["action_type"]
        events["is_cart_add"] = events["action_type"].eq("to_cart").astype("int8")
        events["search_query"] = pd.Series("сыр", index=events.index, dtype="string").where(
            events["action_type"] == "search"
        )
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        meta = events.drop_duplicates("session_id")[["session_id", "user_client_id", "timestamp"]]
        meta = meta.rename(columns={"timestamp": "session_start_ts"})
        meta["split"] = ["train", "val", "val", "test", "test"]
        meta.to_parquet(self.personas_path.with_name("sessions_meta.parquet"))
        with patch.object(FeatureStore, "build_online_features", autospec=True,
                          side_effect=FeatureStore.build_online_features) as online, patch.object(
            FeatureStore, "fit", autospec=True, side_effect=FeatureStore.fit
        ) as fit:
            headers, first = self.post("init", {"persona_id": "p", "visit_index": 2})
            later, _ = self.post("purchase", {
                "playground_session_id": first["playground_session_id"], "days_passed": 8,
                "items": [{"sku": 43157, "qty": 3}],
            })
        self.assertEqual(online.call_count, 3)
        previous = online.call_args_list[0].args[1]
        self.assertEqual(previous["action_type"].tolist(), ["click"])
        self.assertEqual(online.call_args_list[0].args[2], pd.Timestamp("2026-02-01 07:00"))
        for i, call in enumerate(online.call_args_list[1:]):
            history = call.args[1]
            self.assertIsInstance(history["search_query"].dtype, pd.StringDtype)
            interest = history.loc[history["is_cart_add"] == 0]
            self.assertEqual(interest["action_type"].tolist(), ["click", "view", "search", "favorite"])
            self.assertEqual(set(history["user_client_id"]), {7})
            self.assertEqual(history.loc[history["is_cart_add"] == 1, "sku"].tolist(), [43149, 43157][:i + 1])
            search = interest.loc[interest["action_type"] == "search"].iloc[0]
            self.assertTrue(pd.isna(search["sku"]))
            self.assertEqual(search["search_query"], "сыр")
            self.assertEqual(search["timestamp"], pd.Timestamp("2026-02-01 07:01"))
            self.assertEqual(search["session_id"], 1)
        self.assertEqual(fit.call_args.args[1]["session_id"].tolist(), [40])
        self.assertEqual(headers["x-history-source"], "events")
        self.assertEqual(later["x-history-source"], "events")

    def test_interest_without_split_metadata_is_private_to_the_profile(self) -> None:
        """Без разметки train доступны только личные события выбранного пользователя."""
        visit = {"visit_index": 1, "timestamp": "2026-02-01T00:00:00", "days_since_prev": 0, "items": []}
        profile = {"persona_id": "p", "user_client_id": "demo", "title": "Профиль",
                   "description": "", "visits": [visit]}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        events = pd.DataFrame({
            "user_client_id": ["demo", "other"], "session_id": ["a", "b"], "action_family": "search",
            "action_type": "search", "is_cart_add": 0, "sku": pd.Series([None, None], dtype="Int64"),
            "search_query": ["сыр", "хлеб"], "timestamp": pd.Timestamp("2026-01-31"),
        })
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        with patch.object(FeatureStore, "build_online_features", autospec=True,
                          side_effect=FeatureStore.build_online_features) as online:
            headers, first = self.post("init", {"persona_id": "p"})
            self.post("init", {})
        self.assertEqual(online.call_args_list[0].args[1]["search_query"].tolist(), ["сыр"])
        self.assertTrue(online.call_args_list[1].args[1].empty)
        self.assertEqual(headers["x-train-source"], "empty")
        self.assertEqual(headers["x-history-source"], "events")
        self.assertFalse(first["model_telemetry"]["is_cold_start"])

    def test_interest_candidate_ends_cold_start_without_a_purchase(self) -> None:
        """Персональный кандидат от U2 завершает холодный старт даже без прошлых покупок."""
        original = FeatureStore.build_online_features

        def with_interest(
            store: FeatureStore, events: pd.DataFrame, now: pd.Timestamp, catalog: pd.DataFrame
        ) -> pd.DataFrame:
            """Воспроизводит выдачу U2 с кандидатом из истории поиска."""
            features = original(store, events, now, catalog)
            features.loc[features["sku"] == 43149, ["source_cold", "source_search"]] = [0, 1]
            return features

        with patch.object(FeatureStore, "build_online_features", with_interest):
            _, state = self.post("init", {})
        self.assertFalse(state["model_telemetry"]["is_cold_start"])

    def test_popular_product_with_joint_purchases_has_collab_reason(self) -> None:
        """Популярность не отменяет подтвержденную связь с покупкой пользователя."""
        keys = {"session_id": [1, 2], "user_client_id": [10, 20]}
        meta = pd.DataFrame({**keys, "session_start_ts": pd.Timestamp("2026-01-01"), "split": "train"})
        meta.to_parquet(self.personas_path.with_name("sessions_meta.parquet"))
        events = meta[["session_id", "user_client_id"]].merge(pd.DataFrame({"sku": [43149, 43157]}), how="cross")
        events = events.assign(timestamp=pd.Timestamp("2026-01-01"), action_type="to_cart", action_family="to_cart",
                               is_cart_add=1, search_query=None)
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        self.write_profile()
        _, state = self.post("init", {"persona_id": "p", "visit_index": 2})
        reasons = {row["sku"]: row["reason_tag"] for row in state["explore"]}
        self.assertEqual(reasons[43157], "collab")

    def test_profile_distinguishes_favorites_clicks_and_views(self) -> None:
        """Объяснение учитывает действие владельца до визита и не меняется при сдвиге даты."""
        self.write_profile()
        events = pd.DataFrame({
            "user_client_id": [1, 1, 1, 2, 1], "session_id": [1, 1, 1, 2, 3],
            "action_type": ["favorite", "click", "view", "favorite", "favorite"],
            "sku": [87783, 96996, 133567, 96996, 133567], "is_cart_add": 0, "search_query": None,
            "timestamp": pd.to_datetime(["2026-01-31"] * 4 + ["2026-02-01 10:00"], format="mixed"),
        })
        events["action_family"] = events["action_type"]
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        _, first = self.post("init", {"persona_id": "p"})
        _, second = self.post("purchase", {"playground_session_id": first["playground_session_id"],
                                           "days_passed": 7, "items": [{"sku": 43149, "qty": 1}]})
        for state in (first, second):
            tags = {row["sku"]: row["reason_tag"] for row in state["explore"]}
            self.assertEqual([tags[sku] for sku in (87783, 96996, 133567)], ["favorite", "click", "view"])

    def test_collab_ends_cold_start_only_for_personal_candidates(self) -> None:
        """При двойном флаге старого U2 товар остается неперсональным."""
        features = pd.DataFrame([{
            "session_id": 1, "user_client_id": 0, "sku": 43149, "is_new_item": 1,
            "source_habit": 0, "source_search": 0, "source_collab": 1, "candidate_raw_score": 0.1,
        }])
        for cold, score, expected in ((1, None, "model_score"), (0, None, "collab"), (1, 0.6, "collab")):
            signals = features.assign(source_cold=cold)
            if score is not None:
                signals["feat_u2s_collab_score"] = score
            with self.subTest(cold=cold, score=score), patch.object(
                FeatureStore, "build_online_features", return_value=signals
            ):
                _, state = self.post("init", {})
                self.assertEqual(state["model_telemetry"]["is_cold_start"], expected == "model_score")
                self.assertEqual(state["explore"][0]["reason_tag"], expected)

    def test_unserializable_recommendation_does_not_save_purchase(self) -> None:
        """Сбой сериализации не изменяет текущий визит и не раскрывает данные выдачи."""
        _, state = self.post("init", {})
        order = {"playground_session_id": state["playground_session_id"], "days_passed": 1,
                 "items": [{"sku": 43149, "qty": 2}]}
        cart = {"draft": [{"sku": 43149, "pred_prob": float("nan")}], "explore": []}
        with patch.object(CartExplainer, "format_cart_output", return_value=cart):
            status, headers, _ = self.request("/api/session/purchase", order)
        _, later = self.post("purchase", order)
        self.assertEqual(status, 500)
        self.assertEqual(later["visit_number"], 2)
        self.assertTrue(headers["content-type"].startswith("application/json"))

    def test_history_uses_exact_timestamps_when_profile_rounds_days(self) -> None:
        """В истории три часа равны 0.125 суток, исходный профиль хранит один день."""
        visits = [
            {"visit_index": 1, "timestamp": "2026-10-01T10:00:00+03:00", "days_since_prev": 0, "items": []},
            {"visit_index": 2, "timestamp": "2026-10-01T10:00:00Z", "days_since_prev": 1, "items": []},
        ]
        profile = {"persona_id": "p", "user_client_id": 1, "title": "Профиль",
                   "description": "", "visits": visits}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        _, start = self.post("init", {"persona_id": "p", "visit_index": 2})
        self.assertEqual(self.get_personas()[1], [profile])
        self.assertEqual(start["history_summary"][0]["days_passed"], 0.125)

    def test_rejects_missing_or_invalid_profile_step(self) -> None:
        """Нельзя перескочить на неизвестный шаг или профиль."""
        self.post("init", {"persona_id": "unknown"}, 404)
        self.post("init", {"persona_id": "demo-core", "visit_index": 3}, 404)
        self.post("init", {"visit_index": 2}, 422)
        self.post("init", {"persona_id": "demo-core", "visit_index": True}, 422)
        self.post("init", {"persona_id": "demo-core", "visit_index": 0}, 422)
        self.post("init", {"persona_id": 1}, 422)
        self.post("init", {"unknown": 1}, 422)
        self.personas_path.write_bytes(b"bad")
        self.post("init", {"persona_id": "demo-core"}, 500)

    def test_train_events_only(self) -> None:
        """Покупки из val и test не должны влиять на популярность при холодном старте."""
        catalog = pd.DataFrame({"sku": [11, 22, 33], "sku_name": ["Сыр", "Молоко", "Хлеб"],
                                "category": ["Еда"] * 3})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        keys = {"session_id": [1, 2, 3], "user_client_id": [10, 20, 30]}
        times = pd.date_range("2026-01-01", periods=3)
        metadata = pd.DataFrame({**keys, "session_start_ts": times, "split": ["val", "train", "test"]})
        metadata.to_parquet(self.personas_path.with_name("sessions_meta.parquet"))
        events = pd.DataFrame({**keys, "timestamp": times, "action_type": "to_cart", "is_cart_add": 1,
                               "action_family": "to_cart", "search_query": None, "sku": [11, 22, 33]})
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        headers, data = self.post("init", {})
        self.assertEqual(headers["x-catalog-source"], "parquet")
        self.assertEqual(headers["x-train-source"], "train")
        self.assertEqual([row["sku"] for row in data["explore"]], [22])
        self.assertEqual(data["explore"][0]["reason_tag"], "popular")

    def write_daily_train(self) -> None:
        """Записывает по одной покупке SKU 1, 2 и 3 в 08:00 UTC в первые три дня января."""
        catalog = pd.DataFrame({"sku": [1, 2, 3], "sku_name": ["Сыр", "Молоко", "Хлеб"],
                                "category": ["Еда"] * 3})
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        keys = {"session_id": [3, 1, 2], "user_client_id": [1, 5, 1]}
        times = pd.to_datetime(["2026-01-03T08:00:00", "2026-01-01T08:00:00", "2026-01-02T08:00:00"])
        metadata = pd.DataFrame({**keys, "session_start_ts": times, "split": "train"})
        metadata.to_parquet(self.personas_path.with_name("sessions_meta.parquet"))
        events = pd.DataFrame({**keys, "timestamp": times, "action_type": "to_cart", "is_cart_add": 1,
                               "action_family": "to_cart", "search_query": None, "sku": [3, 1, 2]})
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))

    def test_new_customer_freezes_popularity_strictly_before_utc_start(self) -> None:
        """Виртуальная покупка не открывает события с момента старта и позже."""
        self.write_daily_train()
        with patch.object(pd.Timestamp, "now", return_value=pd.Timestamp("2026-01-02T08:00:00Z")):
            _, start = self.post("init", {})
        self.assertEqual([row["sku"] for row in start["explore"]], [1])
        self.assertEqual(start["current_virtual_date"], "2026-01-02T08:00:00")
        _, later = self.post("purchase", {
            "playground_session_id": start["playground_session_id"], "days_passed": 7,
            "items": [{"sku": 1, "qty": 2}],
        })
        self.assertEqual([row["sku"] for row in later["draft"] + later["explore"]], [1])

    def test_reuses_popularity_until_the_next_visit_times_out(self) -> None:
        """Как у U1, ровно через час визит еще открыт, через час и секунду уже закрыт."""
        self.write_daily_train()
        times = pd.date_range("2026-01-02T08:59:59Z", periods=3, freq="s")
        with patch.object(pd.Timestamp, "now", side_effect=times), patch.object(
            FeatureStore, "fit", autospec=True, side_effect=FeatureStore.fit
        ) as fit:
            for expected in ([1], [1], [1, 2]):
                _, start = self.post("init", {})
                self.assertEqual([row["sku"] for row in start["explore"]], expected)
            self.assertEqual(fit.call_count, 2)

    def test_training_cache_respects_timeout_from_parquet(self) -> None:
        self.write_daily_train()
        path = self.personas_path.with_name("events_sessionized.parquet")
        pd.read_parquet(path).assign(session_gap_minutes=90).to_parquet(path)
        with patch.object(pd.Timestamp, "now", return_value=pd.Timestamp("2026-01-02T09:15:00Z")):
            _, start = self.post("init", {})
        self.assertEqual([row["sku"] for row in start["explore"]], [1])

    def test_profile_freezes_popularity_before_the_selected_visit(self) -> None:
        """Даже через общую популярность не видны покупки от выбранного шага и далее."""
        self.write_daily_train()
        visits = [
            {"visit_index": 1, "timestamp": "2026-01-02T10:00:00+02:00", "days_since_prev": 0,
             "items": [{"sku": 2, "qty": 1}]},
            {"visit_index": 2, "timestamp": "2026-01-03T08:00:00", "days_since_prev": 1,
             "items": [{"sku": 3, "qty": 1}]},
        ]
        profile = {"persona_id": "p", "user_client_id": 1, "title": "Профиль",
                   "description": "", "visits": visits}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        _, start = self.post("init", {"persona_id": "p"})
        self.assertEqual([row["sku"] for row in start["explore"]], [1])
        _, later = self.post("purchase", {
            "playground_session_id": start["playground_session_id"], "days_passed": 7,
            "items": [{"sku": 1, "qty": 2}],
        })
        self.assertIn("Оценка модели", later["draft"][0]["reason_text"])
        self.assertEqual([row["sku"] for row in later["draft"] + later["explore"]], [1])
        _, fresh = self.post("init", {})
        self.assertEqual([row["sku"] for row in fresh["explore"]], [1, 2, 3])

    def test_cohort_limits_follow_completed_visits(self) -> None:
        """Для первого заказа лимит равен трем, со второго он зависит от размера корзины."""
        CartRanker(model_type="time_decay", use_cohort_thresholds=True).save(
            self.personas_path.with_name("cart_ranker.pkl")
        )
        _, state = self.post("init", {})
        items = [{"sku": sku, "qty": 1} for sku in (43149, 43157, 87783, 96996)]
        for expected in (3, 4):
            _, state = self.post("purchase", {"playground_session_id": state["playground_session_id"],
                                               "items": items, "days_passed": 1})
            self.assertEqual(len(state["draft"]), expected)

    def test_cohort_counts_profile_history_before_current_step(self) -> None:
        """Лимит для среднего размера 2 растет с двух до трех после шестого визита."""
        CartRanker(model_type="time_decay", use_cohort_thresholds=True).save(
            self.personas_path.with_name("cart_ranker.pkl")
        )
        baskets = [(43149, 43157), (43149, 87783), (43157, 87783)] * 2 + [(96996, 133567)]
        visits = [
            {"visit_index": i, "timestamp": f"2026-02-0{i}T10:00:00", "days_since_prev": int(i > 1),
             "items": [{"sku": sku, "qty": 1} for sku in basket]}
            for i, basket in enumerate(baskets, 1)
        ]
        self.write_profile(visits=visits)
        for step, expected in ((6, 2), (7, 3)):
            _, state = self.post("init", {"persona_id": "p", "visit_index": step})
            self.assertEqual(len(state["draft"]), expected)

    def save_history_ranker(self, selected_visits: set[int]) -> None:
        """Для контрольной модели решение зависит только от глубины истории."""
        train, _, _ = generate_synthetic_benchmark(n_train_sessions=20, n_test_sessions=1)
        train = train.drop(columns=train.filter(regex="^feat_").columns)
        train["feat_user_history_visits"] = train.index % 6
        train["target"] = train["feat_user_history_visits"].isin(selected_visits).astype("int8")
        ranker = CartRanker(include_exploration=True, include_collab=True, use_cohort_thresholds=True)
        ranker.fit(train).save(self.personas_path.with_name("cart_ranker.pkl"))

    def test_saved_boosting_model_gets_actual_history_depth(self) -> None:
        """На этапе 8 число завершенных визитов участвует и в самом прогнозе."""
        self.save_history_ranker({2, 3, 4, 5})
        self.write_profile()
        _, before = self.post("init", {"persona_id": "p", "visit_index": 2})
        headers, after = self.post("init", {"persona_id": "p", "visit_index": 3})
        self.assertFalse(before["draft"])
        self.assertTrue(after["draft"])
        self.assertEqual(headers["x-features-source"], "full")
        # У второго визита нет событий в таблице U2, но в профиле он завершен.
        visits = self.write_profile()["visits"]
        visits[1]["items"] = []
        self.write_profile(visits=visits)
        _, empty_visit = self.post("init", {"persona_id": "p", "visit_index": 3})
        self.assertTrue(empty_visit["draft"])

    def test_model_counts_distinct_visits_before_and_inside_profile(self) -> None:
        """Две ранние сессии, один шаг с покупкой и просмотром, затем пустой шаг."""
        visits = self.write_profile()["visits"]
        visits[1]["items"] = []
        self.write_profile(visits=visits)
        events = pd.DataFrame({
            "user_client_id": 1, "session_id": [40, 40, 41, 42], "action_family": "view",
            "action_type": "view", "sku": 43149, "search_query": "", "is_cart_add": 0,
            "timestamp": pd.to_datetime(["2026-01-30 10:00", "2026-01-30 10:05",
                                         "2026-01-31 10:00", "2026-02-01 10:02"]),
        })
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        self.save_history_ranker({2, 4})

        for step, has_draft in ((1, True), (2, False), (3, True)):
            with self.subTest(step=step):
                _, state = self.post("init", {"persona_id": "p", "visit_index": step})
                self.assertEqual(bool(state["draft"]), has_draft)

    def test_visits_with_only_cart_additions_before_profile_count_once(self) -> None:
        """Ранние добавления учитываются при выборе когорты, но не становятся заказами профиля."""
        self.write_profile()
        events = pd.DataFrame({
            "user_client_id": [1, 1, 1, 1, 2], "session_id": [40, 40, 41, 42, 43],
            "action_family": "cart", "action_type": "to_cart", "sku": 96996,
            "is_cart_add": 1, "search_query": "",
            "timestamp": pd.to_datetime(["2026-01-30 10:00", "2026-01-30 10:03", "2026-01-31 10:00",
                                         "2026-02-01 10:00", "2026-01-31 12:00"]),
        })
        events.to_parquet(self.personas_path.with_name("events_sessionized.parquet"))
        self.save_history_ranker({2})
        _, start = self.post("init", {"persona_id": "p", "visit_index": 1})
        self.assertTrue(start["draft"])
        self.assertEqual(start["history_summary"], [])
        self.assertTrue(start["model_telemetry"]["is_cold_start"])
        _, second = self.post("init", {"persona_id": "p", "visit_index": 2})
        self.assertFalse(second["draft"])
        self.assertEqual(second["model_telemetry"]["last_visit_hit_rate"], 0.5)

    def test_saved_boosting_model_with_incomplete_features(self) -> None:
        """Модель этапа 6 работает с U2 без искусственных сигналов в объяснениях."""
        train, _, _ = generate_synthetic_benchmark(n_train_sessions=5, n_test_sessions=1)
        ranker = CartRanker(include_exploration=True, resolve_substitutes=True).fit(train)
        ranker.save(self.personas_path.with_name("cart_ranker.pkl"))
        original = FeatureStore.build_online_features
        dropped = ["feat_u2s_view_count", "feat_u2s_search_hits", "feat_u2s_days_since_view",
                   "feat_u2s_category_cooccurrence", "feat_ctx_is_weekend"]
        with patch.object(
            FeatureStore,
            "build_online_features",
            lambda store, events, now, catalog: original(store, events, now, catalog).drop(columns=dropped, errors="ignore"),
        ):
            headers, data = self.post("init", {"persona_id": "demo-weekly", "visit_index": 2})
        self.assertEqual(headers["x-model-source"], "cart_ranker.pkl")
        self.assertEqual(headers["x-features-source"], "partial")
        self.assertEqual(set(headers["x-feature-defaults"].split(",")), set(dropped))
        self.assertEqual(data["model_telemetry"]["model_version"], "ml_boosting")
        cards = data["draft"] + data["explore"]
        self.assertTrue(cards)
        self.assertTrue({card["reason_tag"] for card in cards}.isdisjoint({"search", "view"}))

    def test_saved_model_gets_collab_score_only_when_needed(self) -> None:
        """При отсутствии оценки U2 модель получает ноль, при наличии получает реальное значение."""
        train, _, _ = generate_synthetic_benchmark(n_train_sessions=5, n_test_sessions=1)
        column = "feat_u2s_collab_score"
        train[column] = train.index % 2
        train["target"] = (train[column] > 0.5).astype("int8")
        CartRanker(include_exploration=True, include_collab=True).fit(train).save(self.personas_path.with_name("cart_ranker.pkl"))
        features = train.head(2).drop(columns=["target", column]).assign(sku=[43149, 43157])
        with patch.object(FeatureStore, "build_online_features", return_value=features):
            headers, missing = self.post("init", {})
        self.assertIn(column, headers["x-feature-defaults"].split(","))
        self.assertEqual(headers["x-features-source"], "partial")
        self.assertFalse(missing["draft"])
        features[column] = [1, 0]
        with patch.object(FeatureStore, "build_online_features", return_value=features):
            headers, scored = self.post("init", {})
        self.assertNotIn(column, headers.get("x-feature-defaults", ""))
        self.assertEqual([card["sku"] for card in scored["draft"]], [43149])
        with patch.object(FeatureStore, "build_online_features", return_value=features.assign(sku=[900, 901])):
            _, empty = self.post("init", {})
        self.assertFalse(empty["draft"] + empty["explore"])

    def test_unknown_collab_candidate_does_not_affect_ranking_or_cold_start(self) -> None:
        """Без карточки товара кандидат из совместных покупок не участвует в выдаче."""
        features = pd.DataFrame({
            "session_id": 1, "user_client_id": 0, "sku": [999, 43149], "is_new_item": 1,
            "source_habit": 0, "source_search": 0, "source_collab": [1, 0],
            "source_cold": [0, 1], "candidate_raw_score": [0.99, 0.1],
        })
        for count, expected in ((2, [43149]), (1, [])):
            with self.subTest(count=count), patch.object(
                FeatureStore, "build_online_features", return_value=features.head(count)
            ):
                _, state = self.post("init", {})
                self.assertTrue(state["model_telemetry"]["is_cold_start"])
                self.assertEqual(state["draft"], [])
                self.assertEqual([item["sku"] for item in state["explore"]], expected)

    def test_invalid_weights_do_not_enable_demo(self) -> None:
        """Ошибка загрузки модели не переключает сервер на time_decay."""
        self.personas_path.with_name("cart_ranker.pkl").write_bytes(b"bad")
        self.post("init", {}, 500)

    def test_same_name_does_not_hide_two_purchases(self) -> None:
        """Разные SKU с одинаковым названием остаются в рекомендациях и после покупки."""
        catalog = pd.DataFrame({
            "sku": [101, 102], "sku_name": ["Молоко"] * 2,
            "category": ["Молочные продукты"] * 2, "brand": ["Утро", "Ферма"],
        })
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        _, start = self.post("init", {})
        self.assertEqual({row["sku"] for row in start["explore"]}, {101, 102})
        order = {
            "playground_session_id": start["playground_session_id"], "days_passed": 7,
            "items": [{"sku": 101, "qty": 2}, {"sku": 102, "qty": 5}],
        }
        for _ in range(2):
            _, state = self.post("purchase", order)
            self.assertEqual({row["sku"]: row["recommended_qty"] for row in state["draft"]},
                             {101: 2, 102: 5})

    def test_alternating_brands_with_incomplete_features(self) -> None:
        """При неполных признаках чередование марок видно из реальных корзин."""
        catalog = pd.DataFrame({
            "sku": [101, 102, 103, 104, 105, 106],
            "sku_name": ["Молоко А", "Молоко Б", "Рис", "Хлеб", "Сок", "Чай"],
            "category": ["Молоко", "Молоко", "Крупа", "Хлеб", "Сок", "Чай"],
            "semantic_signature": ["молоко 3.2", "молоко 3.2", "рис", "хлеб", "сок", "чай"],
        })
        catalog.to_parquet(self.personas_path.with_name("sku_catalog_clean.parquet"))
        _, state = self.post("init", {})
        for sku in (101, 102, 101, 102):
            _, state = self.post("purchase", {
                "playground_session_id": state["playground_session_id"], "days_passed": 7,
                "items": [{"sku": item, "qty": 1} for item in (sku, 103, 104, 105, 106)],
            })
        self.assertEqual({item["sku"] for item in state["draft"]}, {102, 103, 104, 105, 106})

    def test_only_views_do_not_prove_popularity(self) -> None:
        """Наличие событий train без покупок не подтверждает популярность товара."""
        time = pd.Timestamp("2020-01-01")
        keys = {"session_id": [1], "user_client_id": [42]}
        pd.DataFrame({**keys, "session_start_ts": time, "split": "train"}).to_parquet(
            self.personas_path.with_name("sessions_meta.parquet")
        )
        pd.DataFrame({**keys, "timestamp": time, "action_type": "view", "action_family": "view",
                      "search_query": None, "sku": 43149, "is_cart_add": 0}).to_parquet(
            self.personas_path.with_name("events_sessionized.parquet")
        )
        _, state = self.post("init", {})
        self.assertTrue(state["explore"])
        self.assertNotIn("popular", {row["reason_tag"] for row in state["explore"]})

    def test_purchase_recalculates_edited_cart_and_hit_rate(self) -> None:
        """История учитывает исправления, а доля совпадений считается по SKU."""
        _, initial = self.post("init", {})
        session_id = initial["playground_session_id"]
        first_date = datetime.fromisoformat(initial["current_virtual_date"])
        _, second = self.post("purchase", {
            "playground_session_id": session_id, "days_passed": 7,
            "items": [{"sku": 43149, "qty": 2}, {"sku": 43157, "qty": 3}],
        })
        self.assertEqual(second["playground_session_id"], session_id)
        self.assertEqual(second["visit_number"], 2)
        self.assertEqual(second["current_virtual_date"], (first_date + timedelta(days=7)).isoformat())
        self.assertEqual(second["history_summary"], [
            {"visit_number": 1, "date": first_date.isoformat(), "days_passed": 7, "items_count": 5},
        ])
        self.assertEqual([row["sku"] for row in second["draft"]], [43149, 43157])
        self.assertEqual([row["recommended_qty"] for row in second["draft"]], [2, 3])
        self.assertEqual(set(second["draft"][0]), {
            "sku", "sku_name", "category", "recommended_qty", "pred_prob", "reason_tag", "reason_text",
        })
        self.assertFalse(second["model_telemetry"]["is_cold_start"])
        self.assertEqual(second["model_telemetry"]["last_visit_hit_rate"], 0.0)
        _, third = self.post("purchase", {
            "playground_session_id": session_id, "days_passed": 14,
            "items": [{"sku": 43157, "qty": 1}, {"sku": 87783, "qty": 3}],
        })
        self.assertEqual(third["visit_number"], 3)
        self.assertEqual(third["current_virtual_date"], (first_date + timedelta(days=21)).isoformat())
        self.assertEqual(third["history_summary"], second["history_summary"] + [
            {"visit_number": 2, "date": second["current_virtual_date"], "days_passed": 14, "items_count": 4},
        ])
        self.assertEqual(third["model_telemetry"]["last_visit_hit_rate"], 0.5)
        self.assertEqual([row["sku"] for row in third["draft"]], [43157, 87783])
        self.assertEqual([row["recommended_qty"] for row in third["draft"]], [1, 3])
        self.assertEqual(third["draft"][1]["reason_tag"], "cycle")

    def test_profile_skus_stay_in_their_session(self) -> None:
        """Покупка по номеру из известной истории не открывает его другой сессии."""
        visits = [
            {"visit_index": 1, "timestamp": "2026-01-01T10:00:00Z", "days_since_prev": 0,
             "items": [{"sku": 707, "qty": 1}]},
            {"visit_index": 2, "timestamp": "2026-01-02T10:00:00Z", "days_since_prev": 1,
             "items": [{"sku": 708, "qty": 1}]},
        ]
        profile = {"persona_id": "p", "user_client_id": 1, "title": "Профиль",
                   "description": "", "visits": visits}
        self.personas_path.write_text(json.dumps([profile]), encoding="utf-8")
        _, one = self.post("init", {"persona_id": "p", "visit_index": 2})
        _, two = self.post("init", {})
        order = {"playground_session_id": one["playground_session_id"], "days_passed": 3,
                 "items": [{"sku": 707, "qty": 4}]}
        self.post("purchase", {**order, "items": [{"sku": 708, "qty": 1}]}, 422)
        _, result = self.post("purchase", order)
        self.assertEqual(result["visit_number"], 3)
        self.assertEqual(result["model_telemetry"]["last_visit_hit_rate"], 1.0)
        self.assertEqual(result["current_virtual_date"], "2026-01-05T10:00:00+00:00")
        order["playground_session_id"] = two["playground_session_id"]
        self.post("purchase", order, 422)
        _, other = self.post("purchase", {**order, "items": [{"sku": 43149, "qty": 2}]})
        self.assertEqual(other["visit_number"], 2)
        self.assertEqual([row["sku"] for row in other["draft"]], [43149])

    def test_invalid_purchase_keeps_last_visit(self) -> None:
        """Некорректные запросы и переполнение даты не расходуют визит."""
        _, session = self.post("init", {})
        item = {"sku": 43149, "qty": 1}
        request = {"playground_session_id": session["playground_session_id"], "days_passed": 1, "items": [item]}
        self.post("purchase", {**request, "playground_session_id": "unknown"}, 404)
        self.post("purchase", {**request, "playground_session_id": ""}, 422)
        self.post("purchase", {**request, "playground_session_id": 5}, 422)
        self.post("purchase", {**request, "unknown": 1}, 422)
        self.post("purchase", {**request, "items": [{**item, "unknown": 1}]}, 422)
        for value in (0, -1, 0.5, 1.0, True, "2", None):
            with self.subTest(value=value):
                self.post("purchase", {**request, "days_passed": value}, 422)
                self.post("purchase", {**request, "items": [{**item, "qty": value}]}, 422)
        for items in ([], [item, item], [{"sku": 999, "qty": 1}], [{"sku": True, "qty": 1}]):
            with self.subTest(items=items):
                self.post("purchase", {**request, "items": items}, 422)
        self.post("purchase", {**request, "days_passed": 100000}, 422)
        self.post("purchase", {**request, "days_passed": 10**30}, 422)
        _, result = self.post("purchase", request)
        self.assertEqual(result["visit_number"], 2)
        self.assertEqual(result["history_summary"][0]["date"], session["current_virtual_date"])

    def test_purchase_date_limit_preserves_retry_and_accepts_last_valid_day(self) -> None:
        """За пределами datetime64[ns] сохраняются визит и ответ на прошлую покупку."""
        _, start = self.post("init", {})
        order = {"playground_session_id": start["playground_session_id"], "days_passed": 1,
                 "expected_visit_number": 1, "items": [{"sku": 43149, "qty": 1}]}
        _, first = self.post("purchase", order)
        current = pd.Timestamp(first["current_virtual_date"])
        days = (pd.Timestamp.max - current).days
        next_order = {**order, "expected_visit_number": 2}
        with patch.object(FeatureStore, "build_online_features") as build:
            self.post("purchase", {**next_order, "days_passed": days + 1}, 422)
            self.assertEqual(self.post("purchase", order)[1], first)
            build.assert_not_called()

        _, last = self.post("purchase", {**next_order, "days_passed": days})
        self.assertEqual(last["current_virtual_date"], (current + timedelta(days=days)).isoformat())
        self.assertEqual(last["visit_number"], 3)
        self.assertEqual(len(last["history_summary"]), 2)

    def test_failed_calculation_does_not_save_purchase(self) -> None:
        """После сбоя любого этапа повторный запрос стартует с прежнего состояния."""
        _, session = self.post("init", {})
        order = {"playground_session_id": session["playground_session_id"], "days_passed": 1,
                 "items": [{"sku": 43149, "qty": 3}]}
        stages = [(FeatureStore, "build_online_features"), (CartRanker, "predict_and_size"),
                  (CartExplainer, "format_cart_output")]
        for component, method in stages:
            with self.subTest(method=method), patch.object(component, method, side_effect=ValueError("test")):
                self.post("purchase", order, 500)
        _, result = self.post("purchase", {**order, "items": [{"sku": 87783, "qty": 1}]})
        self.assertEqual(result["visit_number"], 2)
        self.assertEqual(result["history_summary"][0]["items_count"], 1)
        self.assertEqual([row["sku"] for row in result["draft"]], [87783])

    def test_concurrent_purchases_both_advance_session(self) -> None:
        """Обе параллельные покупки сохраняются в общей истории."""
        _, session = self.post("init", {})
        order = {"playground_session_id": session["playground_session_id"], "days_passed": 2,
                 "items": [{"sku": 43149, "qty": 1}]}
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda data: self.post("purchase", data)[1], [order, order]))
        results.sort(key=lambda result: result["visit_number"])
        self.assertEqual([result["visit_number"] for result in results], [2, 3])
        self.assertEqual(len(results[-1]["history_summary"]), 2)

    def test_purchase_retry_returns_last_result_without_recalculation(self) -> None:
        """Перестановка позиций сохраняет покупку, изменение корзины или срока дает конфликт."""
        _, state = self.post("init", {})
        items = [{"sku": 43149, "qty": 2}, {"sku": 43157, "qty": 1}]
        order = {"playground_session_id": state["playground_session_id"], "days_passed": 7,
                 "expected_visit_number": state["visit_number"], "items": items}
        headers, first = self.post("purchase", order)
        self.post("purchase", {**order, "days_passed": 8}, 409)
        self.post("purchase", {**order, "items": items[:1]}, 409)
        self.post("purchase", {**order, "items": [items[0], {"sku": 43157, "qty": 2}]}, 409)
        with patch.object(FeatureStore, "build_online_features", side_effect=ValueError("test")):
            replay_headers, replay = self.post("purchase", {**order, "items": items[::-1]})
        self.assertEqual(replay, first)
        self.assertEqual(replay_headers["x-model-source"], headers["x-model-source"])
        _, second = self.post("purchase", {**order, "expected_visit_number": first["visit_number"]})
        self.assertEqual(second["visit_number"], 3)
        self.assertEqual(len(second["history_summary"]), 2)
        self.post("purchase", order, 409)

    def test_parallel_retries_record_one_purchase_per_session(self) -> None:
        """Одновременные повторы не сдвигают дату дважды и не затрагивают другие сессии."""
        _, first = self.post("init", {})
        _, other = self.post("init", {})
        order = {"playground_session_id": first["playground_session_id"], "days_passed": 2,
                 "expected_visit_number": 1, "items": [{"sku": 43149, "qty": 1}]}
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lambda data: self.post("purchase", data)[1], [order, order])
        self.assertEqual(a, b)
        self.assertEqual(len(a["history_summary"]), 1)
        self.assertEqual(a["visit_number"], 2)
        _, independent = self.post("purchase", {**order, "playground_session_id": other["playground_session_id"]})
        self.assertEqual(independent["playground_session_id"], other["playground_session_id"])
        self.assertEqual(independent["visit_number"], 2)

    def test_failed_purchase_preserves_previous_retry(self) -> None:
        """Неуспешный расчет не расходует номер визита и не затирает предыдущий ответ."""
        _, state = self.post("init", {})
        order = {"playground_session_id": state["playground_session_id"], "days_passed": 7,
                 "expected_visit_number": 1, "items": [{"sku": 43149, "qty": 1}]}
        for invalid in (0, -1, True, 1.0, "1"):
            with self.subTest(value=invalid):
                self.post("purchase", {**order, "expected_visit_number": invalid}, 422)
        next_order = {**order, "expected_visit_number": 2}
        self.post("purchase", next_order, 409)
        _, first = self.post("purchase", order)
        with patch.object(CartRanker, "predict_and_size", side_effect=ValueError("test")):
            self.post("purchase", next_order, 500)
            self.assertEqual(self.post("purchase", order)[1], first)
        self.assertEqual(self.post("purchase", next_order)[1]["visit_number"], 3)

    def test_retry_excludes_profile_history_and_unguarded_purchases(self) -> None:
        """Воспроизводится только последний ответ на покупку с указанным номером визита."""
        _, state = self.post("init", {"persona_id": "demo-weekly", "visit_index": 2})
        order = {"playground_session_id": state["playground_session_id"], "days_passed": 7,
                 "items": [{"sku": 43149, "qty": 2}, {"sku": 43157, "qty": 1}]}
        self.post("purchase", {**order, "expected_visit_number": 1}, 409)
        self.post("purchase", {**order, "expected_visit_number": 2})
        self.assertEqual(self.post("purchase", order)[1]["visit_number"], 4)
        for stale in (2, 3):
            self.post("purchase", {**order, "expected_visit_number": stale}, 409)

    def test_serves_personas_from_file(self) -> None:
        """Проверяет приоритет маршрута API и передачу профилей из файла."""
        profiles = [
            {
                "persona_id": "sample-weekly",
                "title": "Покупки каждую неделю",
                "description": "Синтетический профиль для теста.",
                "user_client_id": 9007199254740993,
                "visits": [
                    {
                        "visit_index": 1,
                        "timestamp": "2026-10-01T10:15:00.1234Z",
                        "days_since_prev": 0,
                        "items": [{"sku": 9007199254740995, "qty": 2}],
                    },
                    {
                        "visit_index": 2,
                        "timestamp": "2026-10-01T16:15:00.1234Z",
                        "days_since_prev": 0.25,
                        "items": [{"sku": 9007199254740995, "qty": 1}],
                    },
                    {
                        "visit_index": 3,
                        "timestamp": "2026-10-02T19:15:00.1234Z",
                        "days_since_prev": 1.125,
                        "items": [{"sku": 9007199254740995, "qty": 1}],
                    },
                ],
            },
            {
                "persona_id": "sample-first",
                "title": "Первый заказ",
                "description": "",
                "user_client_id": "sample-user",
                "visits": [],
            },
        ]
        self.personas_path.write_text(json.dumps(profiles, ensure_ascii=False), encoding="utf-8")
        headers, result = self.get_personas()
        self.assertNotEqual(headers.get("x-personas-source"), "demo")
        self.assertEqual(result, profiles)

    def test_preserves_empty_file_list(self) -> None:
        """Сохраняет пустой список профилей из валидного файла."""
        self.personas_path.write_text("[]", encoding="utf-8")
        headers, profiles = self.get_personas()
        self.assertNotEqual(headers.get("x-personas-source"), "demo")
        self.assertEqual(profiles, [])

    def test_serves_demo_profiles_when_file_is_missing(self) -> None:
        """Проверяет источник и историю покупок резервных профилей."""
        headers, profiles = self.get_personas()
        self.assertEqual(headers.get("x-personas-source"), "demo")
        self.assertEqual(len(profiles), 3)
        self.assertEqual(len({profile["persona_id"] for profile in profiles}), 3)
        for profile in profiles:
            with self.subTest(persona_id=profile["persona_id"]):
                self.assertTrue(profile["persona_id"].strip())
                self.assertTrue(profile["title"].strip())
                self.assertTrue(profile["visits"])
                previous = None
                for index, visit in enumerate(profile["visits"], start=1):
                    stamp = datetime.fromisoformat(visit["timestamp"])
                    self.assertEqual(visit["visit_index"], index)
                    gap = 0 if previous is None else (stamp.date() - previous.date()).days
                    self.assertGreaterEqual(gap, 0)
                    self.assertEqual(visit["days_since_prev"], gap)
                    self.assertTrue(visit["items"])
                    for item in visit["items"]:
                        self.assertGreaterEqual(item["qty"], 1)
                    previous = stamp

    def test_rejects_malformed_file(self) -> None:
        """Проверяет ошибки чтения JSON и нарушение формата профиля."""
        malformed = (
            b"[",
            b"\xff",
            b'{"personas": []}',
            b"[null]",
            b"[{}]",
            b"""[{"persona_id":"bad","title":"Bad","description":"","user_client_id":1,
              "visits":[{"visit_index":1,"timestamp":"2026-10-01T10:15:00",
                         "days_since_prev":0,"items":[{"sku":1}]}]}]""",
        )
        for content in malformed:
            with self.subTest(content=content):
                self.personas_path.write_bytes(content)
                self.assert_personas_error()

        item = {"sku": 101, "qty": 1}
        visit = {
            "visit_index": 1,
            "timestamp": "2026-10-01T10:15:00",
            "days_since_prev": 0,
            "items": [item],
        }
        profile = {
            "persona_id": "sample",
            "title": "Проверка формата",
            "description": "",
            "user_client_id": 12,
            "visits": [visit],
        }
        invalid_profiles = {
            "empty_persona_id": [{**profile, "persona_id": " "}],
            "duplicate_persona_id": [profile, profile],
            "empty_title": [{**profile, "title": ""}],
            "description_type": [{**profile, "description": 1}],
            "user_id_type": [{**profile, "user_client_id": True}],
            "visit_index_zero": [{**profile, "visits": [{**visit, "visit_index": 0}]}],
            "duplicate_visit_index": [{**profile, "visits": [visit, visit]}],
            "negative_gap": [{**profile, "visits": [{**visit, "days_since_prev": -1}]}],
            "negative_fractional_gap": [{**profile, "visits": [{**visit, "days_since_prev": -0.25}]}],
            "boolean_gap": [{**profile, "visits": [{**visit, "days_since_prev": True}]}],
            "string_gap": [{**profile, "visits": [{**visit, "days_since_prev": "0.25"}]}],
            "nan_gap": [{**profile, "visits": [{**visit, "days_since_prev": float("nan")}]}],
            "infinite_gap": [{**profile, "visits": [{**visit, "days_since_prev": float("inf")}]}],
            "invalid_date": [{**profile, "visits": [{**visit, "timestamp": "2026-02-31T10:00:00"}]}],
            "hour_only": [{**profile, "visits": [{**visit, "timestamp": "2026-10-01T10"}]}],
            "offset_seconds": [
                {**profile, "visits": [{**visit, "timestamp": "2026-10-01T10:00:00+05:30:20"}]}
            ],
            "sku_type": [{**profile, "visits": [{**visit, "items": [{**item, "sku": True}]}]}],
            "qty_zero": [{**profile, "visits": [{**visit, "items": [{**item, "qty": 0}]}]}],
            "qty_type": [{**profile, "visits": [{**visit, "items": [{**item, "qty": "1"}]}]}],
        }
        for case, profiles in invalid_profiles.items():
            with self.subTest(case=case):
                self.personas_path.write_text(json.dumps(profiles), encoding="utf-8")
                self.assert_personas_error()

    def test_reports_unserializable_profiles_as_json(self) -> None:
        """Некорректный Unicode и переполнение числа дают JSON с описанием ошибки."""
        for fields in (r'"title": "\ud800"', '"title": "test", "extra": 1e999'):
            with self.subTest(fields=fields):
                self.personas_path.write_text(
                    '[{"persona_id":"p","description":"","user_client_id":1,"visits":[],' + fields + '}]',
                    encoding="utf-8",
                )
                self.assert_personas_error()

    def test_reports_unreadable_file(self) -> None:
        """Проверяет отказ чтения, когда по пути находится каталог."""
        self.personas_path.mkdir()
        self.assert_personas_error()

    def assert_personas_error(self) -> None:
        """Проверяет управляемую ошибку без подробностей локального пути."""
        status, headers, body = self.get("/api/personas")
        self.assertEqual(status, 500)
        self.assertNotEqual(headers.get("x-personas-source"), "demo")
        self.assertTrue(headers["content-type"].startswith("application/json"))
        self.assertEqual(set(json.loads(body)), {"detail"})
        self.assertNotIn(str(self.personas_path), body)
        self.assertNotIn(self.personas_path.name, body)
