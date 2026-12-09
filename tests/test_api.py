"""HTTP-проверки локального стенда."""

import json
import socket
import time
import unittest
from contextlib import closing
from datetime import datetime
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import uvicorn

from backend.api import create_app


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

    def get(self, path: str) -> tuple[int, dict[str, str], str]:
        """Отправляет HTTP-запрос и читает ответ."""
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
            connection.request("GET", path)
            response = connection.getresponse()
            headers = {key.lower(): value for key, value in response.getheaders()}
            body = response.read().decode("utf-8")

            return response.status, headers, body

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

    def test_reports_unreadable_file(self) -> None:
        """Проверяет отказ чтения, когда по пути находится каталог."""
        self.personas_path.mkdir()
        self.assert_personas_error()

    def assert_personas_error(self) -> None:
        """Проверяет управляемую ошибку без подробностей локального пути."""
        status, headers, body = self.get("/api/personas")
        self.assertEqual(status, 500)
        self.assertNotEqual(headers.get("x-personas-source"), "demo")
        self.assertEqual(set(json.loads(body)), {"detail"})
        self.assertNotIn(str(self.personas_path), body)
        self.assertNotIn(self.personas_path.name, body)
