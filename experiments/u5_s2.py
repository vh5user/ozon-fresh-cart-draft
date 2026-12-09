"""Проверки и материалы интерфейса U5 для Спринта 2.

Демонстрация без готового сервера U3: python experiments/u5_s2.py --serve-demo
Отчет с тестовыми профилями: python experiments/u5_s2.py
Отчет с сервером U3: python experiments/u5_s2.py --base-url http://127.0.0.1:8000

Для проверок и снимка нужен Playwright:
python -m pip install playwright
python -m playwright install chromium
Сам интерфейс и --serve-demo не требуют установки Playwright или Node.js.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
from typing import Iterator
import unittest
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
REPORT_DIR = PROJECT_ROOT / "reports" / "s2" / "u5"


def demo_personas() -> list[dict]:
    """Возвращает искусственные истории; это не пользователи датасета Ozon Fresh."""
    return [
        {
            "persona_id": "demo_weekly", "title": "Еженедельные покупки",
            "description": "Демонстрационный профиль. Небольшой привычный набор повторяется раз в неделю.",
            "user_client_id": "demo_1",
            "visits": [
                {"visit_index": 1, "timestamp": "2026-11-01T10:00:00", "days_since_prev": 0,
                 "items": [{"sku": 101, "qty": 1}, {"sku": 102, "qty": 1}]},
                {"visit_index": 2, "timestamp": "2026-11-08T10:00:00", "days_since_prev": 7,
                 "items": [{"sku": 101, "qty": 1}, {"sku": 102, "qty": 1}, {"sku": 103, "qty": 1}]},
                {"visit_index": 3, "timestamp": "2026-11-15T10:00:00", "days_since_prev": 7,
                 "items": [{"sku": 101, "qty": 2}, {"sku": 103, "qty": 1}]},
            ],
        },
        {
            "persona_id": "demo_family", "title": "Закупка на две недели",
            "description": "Демонстрационный профиль. Редкие визиты с несколькими упаковками привычных товаров.",
            "user_client_id": "demo_2",
            "visits": [
                {"visit_index": 1, "timestamp": "2026-11-02T18:30:00", "days_since_prev": 0,
                 "items": [{"sku": 101, "qty": 3}, {"sku": 103, "qty": 2}, {"sku": 104, "qty": 2}]},
                {"visit_index": 2, "timestamp": "2026-11-16T18:30:00", "days_since_prev": 14,
                 "items": [{"sku": 101, "qty": 3}, {"sku": 103, "qty": 2}]},
                {"visit_index": 3, "timestamp": "2026-11-30T18:30:00", "days_since_prev": 14,
                 "items": [{"sku": 101, "qty": 3}, {"sku": 104, "qty": 2}]},
            ],
        },
        {
            "persona_id": "demo_small", "title": "Короткие визиты",
            "description": "Демонстрационный профиль. Одна-две позиции и пока небольшая история покупок.",
            "user_client_id": "demo_3",
            "visits": [
                {"visit_index": 1, "timestamp": "2026-11-03T12:15:00", "days_since_prev": 0,
                 "items": [{"sku": 102, "qty": 1}]},
                {"visit_index": 2, "timestamp": "2026-11-06T12:15:00", "days_since_prev": 3,
                 "items": [{"sku": 102, "qty": 1}, {"sku": 105, "qty": 1}]},
            ],
        },
    ]


class DemoHandler(BaseHTTPRequestHandler):
    """Изолированный стенд U5: три статических файла и тестовый GET /api/personas."""

    def do_GET(self) -> None:
        """Отдает только разрешенные ресурсы; не реализует сервер покупки U3."""
        path = urlsplit(self.path).path
        files = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                 "/styles.css": ("styles.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
        if path == "/api/personas":
            content = json.dumps(demo_personas(), ensure_ascii=False).encode("utf-8")
            content_type = "application/json"
        elif path in files:
            filename, content_type = files[path]
            content = (FRONTEND_DIR / filename).read_bytes()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        if path == "/api/personas":
            self.send_header("X-Personas-Source", "demo")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: object) -> None:
        """Убирает журнал HTTP-запросов из выводов эксперимента."""


@contextmanager
def demo_server(port: int = 0) -> Iterator[str]:
    """Временно запускает локальный демонстрационный стенд; 0 выбирает свободный порт."""
    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run_browser_checks() -> unittest.TestResult:
    """Выполняет сценарии U5; отчет не создается при ошибках или пропусках тестов."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_frontend_s2.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun == 0:
        raise RuntimeError("Проверки интерфейса не пройдены. Материалы не сформированы.")
    return result


def capture_interface(base_url: str, output_dir: Path) -> dict[str, int]:
    """Снимает реальный интерфейс браузера и считает отображенные элементы."""
    from playwright.sync_api import expect, sync_playwright

    metrics: dict[str, int] = {}
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch()
        context = browser.new_context(viewport={"width": 1600, "height": 1280}, device_scale_factor=2, locale="ru-RU")
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        response = page.goto(base_url, wait_until="networkidle")
        if response is None or response.status != 200:
            raise RuntimeError("Основной экран недоступен.")
        expect(page.locator("#page-title")).to_be_visible()
        metrics["draft_cards"] = page.locator('[data-block="draft"]').count()
        metrics["explore_cards"] = page.locator('[data-block="explore"]').count()
        with page.expect_response("**/api/personas") as received:
            page.locator("#open-personas").click()
        api_response = received.value
        expect(page.locator("#personas-status")).to_have_attribute("data-state", "ready")
        metrics["personas_http_status"] = api_response.status
        metrics["profiles_are_synthetic"] = int(api_response.headers.get("x-personas-source") == "demo")
        metrics["loaded_profiles"] = page.locator(".profile-card").count()
        metrics["loaded_visits"] = page.locator(".visit").count()
        page.screenshot(path=str(output_dir / "plot_1.png"), full_page=True, animations="disabled")
        metrics["screenshot_viewport_width"] = 1600
        metrics["screenshot_viewport_height"] = 1280
        metrics["screenshot_scale"] = 2
        metrics["browser_javascript_errors"] = len(errors)
        browser.close()
        if errors:
            raise RuntimeError("При съемке обнаружены ошибки JavaScript.")
    return metrics


def write_report(output_dir: Path, metrics: dict[str, int], local_demo: bool) -> None:
    """Сохраняет плоские метрики и отчет до 250 слов с явным источником профилей."""
    source = "Искусственные профили стенда U5" if local_demo else "Ответ указанного сервера; происхождение профилей определяет U1/U3"
    limitation = ("Сервер U3 пока является пустой заготовкой. Скриншот и проверки выполнены на тестовом HTTP-сервере U5; реальные профили не проверялись."
                  if local_demo else "Скриншот получен с указанного сервера; автоматические негативные сценарии выполняются на тестовых данных.")
    summary = f"""# U5 — Спринт 2: интерфейс корзины и профили поведения

## 1. Задача и метод
Создан макет на HTML/CSS/JavaScript без сборки и внешних ресурсов. Кнопка открывает боковую панель и запрашивает `GET /api/personas`. История показывает даты, SKU и количества; названия товаров в контракт истории не входят. Содержимое API вставляется как текст.

## 2. Параметры и результаты
| Проверка | Результат |
| --- | --- |
| Карточки draft / explore | {metrics['draft_cards']} / {metrics['explore_cards']} |
| Профили / визиты | {metrics['loaded_profiles']} / {metrics['loaded_visits']} |
| Источник | {source} |
| Браузерные тесты | {metrics['tests_passed']} из {metrics['tests_run']} |
| Ошибки JavaScript при снимке | {metrics['browser_javascript_errors']} |
| Проверенные ширины | 320, 375, 768, 1440 px |

## 3. Три тезиса для слайда
1. Единый экран объединяет черновик, рекомендации, поиск и следующий визит.
2. Панель получает профили через API, раскрывает историю и обрабатывает загрузку, пустой ответ, ошибку и повторный запрос.
3. Предусмотрены мобильный экран, клавиатура и возврат фокуса после закрытия панели.

## 4. Ограничения и следующий этап
{limitation} Товары основного экрана — иллюстрация. Поиск, изменение корзины, покупка и пошаговое воспроизведение относятся к Спринту 3. Улучшение качества модели здесь не измеряется.

Запуск демо: `python experiments/u5_s2.py --serve-demo`, адрес `http://127.0.0.1:8000`.
Для отчета установите `playwright` и браузер командой `python -m playwright install chromium`, затем выполните `python experiments/u5_s2.py`.
Для сервера U3 добавьте `--base-url http://127.0.0.1:8000`.
"""
    if len(summary.split()) > 250:
        raise ValueError("Объем summary.md превысил 250 слов.")
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Запускает демонстрацию либо воспроизводит проверки, снимок и отчет U5."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve-demo", action="store_true", help="Показать интерфейс с искусственными профилями")
    mode.add_argument("--base-url", help="Получить снимок с работающего сервера U3")
    parser.add_argument("--port", type=int, default=8000, help="Порт демонстрационного сервера (по умолчанию 8000)")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    if args.serve_demo:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
        print(f"Демонстрация U5: http://127.0.0.1:{server.server_port}\nПрофили искусственные. Остановка: Ctrl+C.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    try:
        import playwright.sync_api
    except ImportError as error:
        raise SystemExit("Для отчета установите playwright и выполните python -m playwright install chromium.") from error
    result = run_browser_checks()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with nullcontext(args.base_url) if args.base_url else demo_server(args.port) as base_url:
        metrics = capture_interface(base_url, args.output_dir)
    metrics.update(tests_run=result.testsRun, tests_passed=result.testsRun, tests_failed=0, tests_skipped=0,
                   tested_viewport_count=4, used_u5_demo_server=int(args.base_url is None))
    write_report(args.output_dir, metrics, local_demo=args.base_url is None)
    print(f"Материалы U5 сохранены: {args.output_dir}")


if __name__ == "__main__":
    main()
