"""Проверка U5 на работающем стенде. Запуск: python experiments/u5_s4.py

Сервер: uvicorn backend.api:app --host 127.0.0.1 --port 8000
Для проверки: python -m pip install playwright; python -m playwright install chromium
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from playwright.sync_api import Page, expect, sync_playwright


OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "s4" / "u5"


def comparison(page: Page, *, by_days: bool) -> tuple[list[dict], list[dict]]:
    """Сверяет условия эксперимента и оба видимых результата с ответами API."""
    requests, results, starts = [], [], []

    def collect(response):
        if response.url.endswith("/api/session/init"):
            starts.append((response.request.post_data_json, response.json()))
        if response.url.endswith("/api/session/purchase"):
            requests.append(response.request.post_data_json)
            results.append(response.json())

    page.on("response", collect)
    try:
        page.locator("#preset-days" if by_days else "#preset-items").click()
        heading = "Одна покупка, два интервала" if by_days else "Один интервал, две покупки"
        expect(page.locator("#comparison > h3")).to_have_text(heading)
        expect(page.locator("#preset-days")).to_be_enabled()
    finally:
        page.remove_listener("response", collect)
    assert len(starts) == len(requests) == len(results) == 2
    assert starts[0][0] == starts[1][0] and starts[0][0]["persona_id"]
    assert starts[0][1]["current_virtual_date"] == starts[1][1]["current_virtual_date"]
    assert starts[0][1]["history_summary"] == starts[1][1]["history_summary"]
    assert starts[0][1]["playground_session_id"] != starts[1][1]["playground_session_id"]
    assert [r["days_passed"] for r in requests] == ([1, 7] if by_days else [7, 7])
    left, right = (r["items"] for r in requests)
    if by_days:
        assert left == right
    else:
        assert left[0] == right[0] and left[1]["sku"] != right[1]["sku"]
    for i, result in enumerate(results):
        start = starts[i][1]
        assert result["playground_session_id"] == start["playground_session_id"]
        elapsed = datetime.fromisoformat(result["current_virtual_date"]) - datetime.fromisoformat(start["current_virtual_date"])
        assert elapsed.days == requests[i]["days_passed"]
        rows = page.locator(".variant").nth(i).locator("li")
        assert rows.count() == len(result["draft"])
        for row, item in zip(rows.all(), result["draft"]):
            expect(row).to_have_attribute("data-sku", str(item["sku"]))
            expect(row).to_contain_text(f'{item["sku_name"]} · {item["recommended_qty"]} шт.')
    return requests, results


def profile_player(page: Page) -> int:
    with page.expect_response("**/api/personas") as found:
        page.locator("#open-personas").click()
    response = found.value
    profiles = response.json()
    index = next(i for i, profile in enumerate(profiles) if len(profile["visits"]) >= 3)
    card = page.locator(".profile-card").nth(index)
    if card.get_attribute("open") is None:
        card.locator("summary").click()
    visits = sorted(profiles[index]["visits"], key=lambda visit: visit["visit_index"])
    card.locator("select").select_option("0")
    card.locator(".play-visit").click()
    expect(page.locator("#personas-panel")).not_to_be_visible()
    for pos, button in [(0, None), (1, "#next-visit"), (2, "#next-visit"), (1, "#previous-visit")]:
        if button:
            page.locator(button).click()
        expect(page.locator("#current-visit")).to_have_text(f'Визит {visits[pos]["visit_index"]}')
        expect(page.locator("#player-title")).to_have_text(profiles[index]["title"])
        expect(page.locator("#player-gap")).to_contain_text("прошло" if pos else "Первый визит")
        expect(page.locator("#player-delta")).not_to_be_empty()
    return int(response.headers.get("x-personas-source") != "demo")


def check_manual_cart(page: Page) -> None:
    page.locator("#preset-new").click()
    expect(page.locator("#current-visit")).to_have_text("Визит 1")
    remove = page.locator("#draft-items .remove-button")
    while remove.count():
        remove.first.click()
    expect(page.locator("#purchase-submit")).to_be_disabled()
    expect(page.locator("#draft-items")).to_contain_text("Черновик пуст")
    quick = page.locator(".quick-item").first
    sku = quick.get_attribute("data-sku")
    quick.click()
    expect(page.locator(f'#draft-items [data-sku="{sku}"] .item-quantity')).to_have_text("1")
    name = page.locator(f'#draft-items [data-sku="{sku}"] h3').inner_text()
    page.locator("#catalog-query").fill(name)
    hit = page.locator(f'#search-results [data-sku="{sku}"]')
    expect(hit.locator("svg")).to_be_visible()
    hit.locator("button").click()
    expect(page.locator(f'#draft-items [data-sku="{sku}"] .item-quantity')).to_have_text("2")
    page.locator("#purchase-submit").click()
    expect(page.locator("#current-visit")).to_have_text("Визит 2")


def run(url: str, output: Path):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 940}, locale="ru-RU")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        with page.expect_response("**/api/session/init") as initial:
            page.goto(url)
        expect(page.locator("#preset-new")).to_be_enabled()
        examples = {"Яйца": "egg", "Говяжий фарш": "meat", "Огурцы": "vegetable", "Бананы": "fruit",
                    "Сыр": "cheese", "Кофе": "coffee", "Гречка": "grocery", "Молоко": "milk",
                    "Хлеб": "bread", "Сок": "drink", "Товар 101": "other"}
        for name, icon in examples.items():
            assert page.evaluate("name => productIcon({sku_name: name, category: 'Прочее'}).dataset.icon", name) == icon
        assert page.evaluate("() => productIcon({sku_name: 'Фермерские', category: 'Яйца'}).dataset.icon") == "egg"
        started = perf_counter()
        page.locator("#preset-new").click()
        expect(page.locator("#session-history")).to_contain_text("ещё нет")
        expect(page.locator("#preset-new")).to_be_enabled()
        _, intervals = comparison(page, by_days=True)
        same_interval_skus = [{p["sku"] for p in r["draft"]} for r in intervals]
        requests, additions = comparison(page, by_days=False)
        compare_picture = page.locator(".presets").screenshot()
        page.locator("#preset-regular").click()
        expect(page.locator("#player")).to_be_visible()
        real_profile = profile_player(page)
        elapsed = round(perf_counter() - started, 2)
        assert elapsed < 120, f"Демонстрация заняла {elapsed} с"
        check_manual_cart(page)
        for block in ["#draft-items", "#explore-items"]:
            assert page.locator(f"{block} article").count() > 0
            expect(page.locator(f"{block} .product-icon")).to_have_count(page.locator(f"{block} article").count())
        page.evaluate("window.scrollTo(0, 0)")
        main_picture = page.screenshot()
        page.set_viewport_size({"width": 375, "height": 812})
        comparison(page, by_days=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#open-personas").click()
        expect(page.locator(".play-visit").first).to_be_visible()
        assert page.locator("#personas-panel").evaluate("el => el.scrollWidth <= el.clientWidth")
        page.keyboard.press("Escape")
        expect(page.locator("#open-personas")).to_be_focused()

        # Некорректный ответ API не должен заменить уже показанный черновик.
        before = page.locator("#draft-items").inner_text()
        page.route("**/api/session/init", lambda route: route.fulfill(json={"draft": []}), times=1)
        page.locator("#preset-days").click()
        expect(page.locator("#scenario-status")).to_have_attribute("data-state", "error")
        assert page.locator("#draft-items").inner_text() == before
        page.locator("#preset-regular").click()
        expect(page.locator("#player")).to_be_visible()
        assert not errors, errors

        # При HTTP 503 Chromium сам пишет в консоль о неудачном запросе.
        # Проверяем код ответа, сохранность корзины и отсутствие ошибок приложения.
        before = page.locator("#draft-items").inner_text()
        with page.expect_response("**/api/personas") as failed:
            page.route("**/api/personas", lambda route: route.fulfill(status=503, json={"detail": "Сервис недоступен"}), times=1)
            page.locator("#preset-regular").click()
        assert failed.value.status == 503
        expect(page.locator("#scenario-status")).to_have_attribute("data-state", "error")
        assert page.locator("#draft-items").inner_text() == before
        expected_http_logs = [text for text in errors if "503" in text and "Failed to load resource" in text]
        assert errors == expected_http_logs, errors
        page.locator("#preset-regular").click()
        expect(page.locator("#scenario-status")).to_be_empty()
        assert errors == expected_http_logs, errors
        sets = [{p["sku"] for p in r["draft"]} for r in additions]
        metrics = {
            "presets_checked": 4, "icon_types_checked": len(examples), "profile_from_file": real_profile, "profile_steps_checked": 3,
            "browser_demo_seconds": elapsed, "mobile_width_px": 375, "unexpected_browser_errors": len(errors) - len(expected_http_logs),
            "expected_503_network_messages": len(expected_http_logs),
            "demo_catalog": int(initial.value.headers.get("x-catalog-source") == "demo"),
            "demo_model": int(initial.value.headers.get("x-model-source") == "demo"),
            "interval_changed_skus": len(same_interval_skus[0] ^ same_interval_skus[1]),
            "addition_changed_skus": len(sets[0] ^ sets[1]),
            "common_purchase_positions": len(requests[0]["items"]) - 1,
        }
        browser.close()
    output.mkdir(parents=True, exist_ok=True)
    (output / "plot_1.png").write_bytes(main_picture)
    (output / "plot_2.png").write_bytes(compare_picture)
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.url, args.output)
