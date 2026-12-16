"""Проверяет интерактивный сценарий U5 в браузере и собирает материалы для отчета.

Сначала запустите сервер U3 с фронтендом третьего спринта на 127.0.0.1:8000.
Для проверки установите Playwright: python -m pip install playwright
Затем установите браузер: python -m playwright install chromium
Запуск: python experiments/u5_s3.py [--url URL] [--query СЛОВО] [--days ДНИ]
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import Browser, Page, Route, expect, sync_playwright


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "s3" / "u5"


def start_browser_session(page: Page, url: str) -> dict:
    """Открывает страницу и проверяет, что браузер получил первый визит от U3."""
    with page.expect_response("**/api/session/init") as started:
        page.goto(url)
    response = started.value
    assert response.ok, f"Сервер не открыл сессию: HTTP {response.status}"
    state = response.json()
    expect(page.locator("#current-visit")).to_have_text(f"Визит {state['visit_number']}")
    expect(page.locator("#catalog-query")).to_be_enabled()
    return state


def search(page: Page, query: str) -> dict:
    """Дожидается ответа живого поиска и возвращает его метаданные."""
    with page.expect_response("**/api/catalog/search?*") as found:
        page.locator("#catalog-query").fill(query)
    response = found.value
    assert response.ok, f"Ошибка поиска: HTTP {response.status}"
    products = response.json()
    expect(page.locator("#search-results li")).to_have_count(len(products))
    return {"products": products, "demo_catalog": response.headers.get("x-catalog-source") == "demo"}


def exercise_cart(page: Page, url: str, query: str, days: int) -> tuple[dict, bytes]:
    """Проверяет поиск, изменения корзины, переход времени и снимок нового визита."""
    initial = start_browser_session(page, url)
    expect(page.locator("#session-history")).to_contain_text("ещё нет")
    assert search(page, "__u5_no_product_721508__")["products"] == []
    expect(page.locator("#catalog-status")).to_contain_text("Ничего не нашли")

    found = search(page, query)
    assert found["products"], f"По запросу {query!r} ничего не найдено. Задайте --query для своего каталога."
    product = found["products"][0]
    sku = product["sku"]
    initial_qty = next((item["recommended_qty"] for item in initial["draft"] if item["sku"] == sku), 0)
    row = page.locator(f'#draft-items [data-sku="{sku}"]')
    item_qty = row.locator(".item-quantity")
    result = page.locator(f'#search-results [data-sku="{sku}"] button')

    page.locator("#search-quantity").fill("2")
    result.click()
    expect(item_qty).to_have_text(str(initial_qty + 2))
    row.locator('[data-quantity-change="1"]').click()
    expect(item_qty).to_have_text(str(initial_qty + 3))
    row.locator('[data-quantity-change="-1"]').click()
    expect(item_qty).to_have_text(str(initial_qty + 2))
    row.locator(".remove-button").click()
    expect(row).to_have_count(0)
    result.click()
    expect(item_qty).to_have_text("2")

    explore = page.locator('#explore-items [data-block="explore"]').first
    added_explore = 0
    if explore.count():
        explored_sku = explore.get_attribute("data-sku")
        explore.locator("button").click()
        expect(page.locator(f'#draft-items [data-sku="{explored_sku}"] .item-quantity')).to_have_text("1")
        expect(page.locator(f'#explore-items [data-sku="{explored_sku}"]')).to_have_count(0)
        added_explore = 1

    page.locator("#days-passed").fill(str(days))
    with page.expect_response("**/api/session/purchase") as purchased:
        page.locator("#purchase-submit").click()
    response = purchased.value
    assert response.ok, f"Ошибка покупки: HTTP {response.status}"
    payload = response.request.post_data_json
    assert payload["playground_session_id"] == initial["playground_session_id"]
    assert payload["expected_visit_number"] == initial["visit_number"]
    assert payload["days_passed"] == days
    assert next(item["qty"] for item in payload["items"] if item["sku"] == sku) == 2
    updated = response.json()
    assert updated["playground_session_id"] == initial["playground_session_id"]
    assert updated["visit_number"] == initial["visit_number"] + 1
    start = datetime.fromisoformat(initial["current_virtual_date"])
    end = datetime.fromisoformat(updated["current_virtual_date"])
    assert (end - start).total_seconds() == days * 86_400
    history = updated["history_summary"]
    assert len(history) == len(initial["history_summary"]) + 1
    assert history[-1]["items_count"] == sum(item["qty"] for item in payload["items"])
    expect(page.locator("#purchase-status")).to_have_attribute("data-state", "success")
    expect(page.locator("#current-visit")).to_have_text(f"Визит {updated['visit_number']}")
    expect(page.locator("#visit-date")).to_contain_text(end.strftime("%d.%m.%Y"))
    expect(page.locator(".session-visit").last).to_contain_text(f"Куплено: {history[-1]['items_count']}")
    expect(page.locator("#draft-items [data-block=draft]")).to_have_count(len(updated["draft"]))
    expect(page.locator("#explore-items [data-block=explore]")).to_have_count(len(updated["explore"]))
    expect(page.locator("#model-telemetry")).to_contain_text(updated["model_telemetry"]["model_version"])
    expect(page.locator("#search-results li")).to_have_count(0)
    picture = page.screenshot(full_page=True, animations="disabled")
    return {
        "search_results": len(found["products"]),
        "demo_catalog": int(found["demo_catalog"]),
        "demo_model": int(response.headers.get("x-model-source") == "demo"),
        "days_passed": days,
        "visit_before": initial["visit_number"],
        "visit_after": updated["visit_number"],
        "purchased_items": history[-1]["items_count"],
        "purchased_positions": len(payload["items"]),
        "draft_after": len(updated["draft"]),
        "explore_after": len(updated["explore"]),
        "explore_add_verified": added_explore,
    }, picture


def exercise_retry(page: Page, url: str, query: str) -> int:
    """Теряет первый ответ после записи и проверяет повтор без второй покупки."""
    initial = start_browser_session(page, url)
    found = search(page, query)
    assert found["products"]
    page.locator("#search-results button").first.click()
    responses = []

    def lose_response(route: Route) -> None:
        response = route.fetch()
        assert response.ok
        responses.append(response.json())
        route.abort()

    page.route("**/api/session/purchase", lose_response, times=1)
    page.locator("#purchase-submit").click()
    expect(page.locator("#purchase-status")).to_contain_text("Повторите тот же запрос")
    expect(page.locator("#current-visit")).to_have_text(f"Визит {initial['visit_number']}")
    expect(page.locator("#days-passed")).to_be_disabled()
    with page.expect_response("**/api/session/purchase") as repeated:
        page.locator("#purchase-submit").click()
    response = repeated.value
    assert response.ok and response.json() == responses[0]
    expect(page.locator("#current-visit")).to_have_text(f"Визит {initial['visit_number'] + 1}")
    expect(page.locator(".session-visit")).to_have_count(1)
    return 1


def exercise_profiles(page: Page, url: str) -> int:
    """Проверяет мобильную панель профилей с дробным интервалом визитов."""
    start_browser_session(page, url)
    profiles = [{"persona_id": "check", "title": "Проверка интервала", "description": "",
                 "user_client_id": 1, "visits": [
                     {"visit_index": 1, "timestamp": "2026-12-01T10:00:00", "days_since_prev": 0, "items": []},
                     {"visit_index": 2, "timestamp": "2026-12-02T22:00:00", "days_since_prev": 1.5, "items": []},
                 ]}]
    page.route("**/api/personas", lambda route: route.fulfill(json=profiles))
    page.locator("#open-personas").click()
    expect(page.get_by_text("Дней с прошлого визита: 1,5", exact=True)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.keyboard.press("Escape")
    expect(page.locator("#open-personas")).to_be_focused()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    return 1


def generate_summary(metrics: dict) -> str:
    """Готовит четыре раздела отчета с измеренными результатами."""
    return f"""# U5. Интерактивный визит покупателя

## 1. Задача и метод

Подключили интерфейс к API U3. Поиск подбирает товары из каталога, покупатель редактирует состав и задает сдвиг до следующего демовизита. Сервер возвращает новую дату, черновик, рекомендации, историю и показатели модели. Страница обновляется без перезагрузки.

## 2. Результаты проверки в Chromium

| Показатель | Результат |
| --- | ---: |
| Найдено позиций в каталоге | {metrics['search_results']} |
| Куплено позиций / единиц | {metrics['purchased_positions']} / {metrics['purchased_items']} |
| Сдвиг времени | +{metrics['days_passed']} дн. |
| Номер визита | {metrics['visit_before']} → {metrics['visit_after']} |
| Черновик / рекомендации после покупки | {metrics['draft_after']} / {metrics['explore_after']} |
| Покупок после повтора потерянного ответа | {metrics['retry_history_entries']} |
| Ошибок JavaScript | {metrics['javascript_errors']} |

## 3. Три тезиса для слайда

1. Поиск и редактирование работают в одном сценарии с покупкой.
2. Сдвиг времени обновляет рекомендации и историю на той же странице.
3. После потери ответа можно отправить тот же запрос без второй записи покупки.

## 4. Ограничения и следующий шаг

{'Проверка использовала демонстрационный каталог и базовую модель U3.' if metrics['demo_catalog'] and metrics['demo_model'] else 'Источники каталога и модели записаны в metrics.json.'} На следующем этапе добавим пошаговый показ реальных профилей и сравнение качества рекомендаций между визитами.

Для воспроизведения запустите сервер третьего спринта и выполните `python experiments/u5_s3.py`. При необходимости задайте поисковый запрос через `--query`.
"""


def run_checks(browser: Browser, url: str, query: str, days: int) -> tuple[dict, bytes]:
    """Изолирует сценарии друг от друга и собирает ошибки браузера."""
    errors = []

    def open_page(width: int, height: int, scale: int) -> Page:
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale, locale="ru-RU")
        page.set_default_timeout(12000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        return page

    with closing(open_page(1490, 1000, 2)) as page:
        metrics, picture = exercise_cart(page, url, query, days)
    with closing(open_page(1280, 920, 1)) as page:
        metrics["retry_history_entries"] = exercise_retry(page, url, query)
    with closing(open_page(375, 900, 1)) as page:
        metrics["fractional_profile_verified"] = exercise_profiles(page, url)
    assert not errors, errors
    metrics["javascript_errors"] = len(errors)
    return metrics, picture


def main() -> None:
    """Выполняет проверки и записывает снимок, метрики и краткий отчет."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--query", default="молоко")
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.days < 1 or not args.query.strip() or urlparse(args.url).scheme not in ("http", "https"):
        parser.error("Укажите URL стенда, поисковый запрос и положительное число дней.")
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch()
        metrics, picture = run_checks(browser, args.url, args.query, args.days)
        browser.close()
    summary = generate_summary(metrics)
    assert len(summary.split()) <= 250
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "plot_1.png").write_bytes(picture)
    (OUTPUT_DIR / "summary.md").write_text(summary, encoding="utf-8")
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
