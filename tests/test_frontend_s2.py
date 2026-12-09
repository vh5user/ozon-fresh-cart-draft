"""Браузерные проверки U5: API, ошибки, клавиатура и узкие экраны."""

from __future__ import annotations

import unittest

from playwright.sync_api import expect, sync_playwright

from experiments.u5_s2 import demo_personas, demo_server


class TestFrontendS2(unittest.TestCase):
    """Проверяет поведение страницы через настоящий браузер и HTTP-стенд."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = demo_server()
        cls.base_url = cls.server.__enter__()
        cls.runtime = sync_playwright().start()
        cls.browser = cls.runtime.chromium.launch()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.runtime.stop()
        cls.server.__exit__(None, None, None)

    def setUp(self) -> None:
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 1000}, locale="ru-RU")
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(self.base_url)

    def tearDown(self) -> None:
        self.context.close()
        self.assertEqual(self.errors, [])

    def respond(self, data: object) -> None:
        """Подменяет только ответ профилей, сохраняя реальные HTML, CSS и JS."""
        self.page.route("**/api/personas", lambda route: route.fulfill(json=data))

    def open_panel(self) -> None:
        """Открывает панель тем же действием, что и пользователь."""
        self.page.locator("#open-personas").click()
        expect(self.page.locator("#personas-panel")).to_be_visible()

    def test_cart_mock_and_inactive_purchase_controls(self) -> None:
        expect(self.page.get_by_role("heading", name="Ваша следующая корзина")).to_be_visible()
        expect(self.page.locator('[data-block="draft"]')).to_have_count(3)
        expect(self.page.locator('[data-block="explore"]')).to_have_count(2)
        for field in ["catalog-query", "search-quantity", "days-passed"]:
            expect(self.page.locator(f"#{field}")).to_be_disabled()
        expect(self.page.get_by_role("button", name="Купить и перейти к визиту")).to_be_disabled()
        expect(self.page.locator("#personas-panel")).not_to_be_visible()

    def test_actual_http_request_and_profile_history(self) -> None:
        with self.page.expect_response("**/api/personas") as received:
            self.open_panel()
        self.assertEqual(received.value.status, 200)
        self.assertEqual(received.value.request.method, "GET")
        expect(self.page.locator(".profile-card")).to_have_count(3)
        expect(self.page.locator(".visit")).to_have_count(8)
        expect(self.page.locator("#personas-status")).to_contain_text("искусственные истории")
        expect(self.page.locator(".profile-card").first).to_have_attribute("open", "")
        expect(self.page.locator(".visit").first).to_contain_text("SKU 101 · 1 шт.")
        self.page.locator(".profile-summary").nth(1).click()
        expect(self.page.locator(".profile-card").nth(1).locator(".visit").first).to_be_visible()

    def test_loading_state_before_response(self) -> None:
        pending = []
        self.page.route("**/api/personas", lambda route: pending.append(route))
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "loading")
        expect(self.page.locator("#personas-list")).to_have_attribute("aria-busy", "true")
        self.page.wait_for_timeout(50)
        self.assertEqual(len(pending), 1)
        pending[0].fulfill(json=demo_personas())
        expect(self.page.locator(".profile-card")).to_have_count(3)
        expect(self.page.locator("#personas-list")).to_have_attribute("aria-busy", "false")

    def test_http_failure_and_retry(self) -> None:
        calls = []

        def respond(route) -> None:
            calls.append(route.request.url)
            if len(calls) == 1:
                route.fulfill(status=503, body="Unavailable")
            else:
                route.fulfill(json=demo_personas())

        self.page.route("**/api/personas", respond)
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")
        self.page.locator("#retry-personas").click()
        expect(self.page.locator(".profile-card")).to_have_count(3)
        expect(self.page.locator("#retry-personas")).not_to_be_visible()
        self.assertEqual(len(calls), 2)

    def test_network_failure(self) -> None:
        self.page.route("**/api/personas", lambda route: route.abort("failed"))
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")
        expect(self.page.locator("#retry-personas")).to_be_visible()

    def test_empty_profile_list(self) -> None:
        self.respond([])
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "empty")
        expect(self.page.locator(".profile-card")).to_have_count(0)
        expect(self.page.locator("#retry-personas")).not_to_be_visible()

    def test_invalid_json(self) -> None:
        self.page.route("**/api/personas", lambda route: route.fulfill(content_type="application/json", body="{broken"))
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")

    def test_invalid_contract_is_not_partially_rendered(self) -> None:
        for field, value in [("qty", 0), ("sku", 1.2)]:
            with self.subTest(field=field):
                profiles = demo_personas()
                profiles[1]["visits"][0]["items"][0][field] = value
                self.respond(profiles)
                self.open_panel()
                expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")
                expect(self.page.locator(".profile-card")).to_have_count(0)
                self.page.locator("#close-personas").click()
                self.page.unroute("**/api/personas")
        self.respond({"personas": demo_personas()})
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")

    def test_duplicate_profile_ids_and_invalid_dates(self) -> None:
        profiles = demo_personas()
        profiles[1]["persona_id"] = profiles[0]["persona_id"]
        invalid_date = demo_personas()
        invalid_date[0]["visits"][0]["timestamp"] = "не дата"
        for data in [profiles, invalid_date]:
            self.respond(data)
            self.open_panel()
            expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error")
            self.page.locator("#close-personas").click()
            self.page.unroute("**/api/personas")

    def test_visits_are_ordered_by_date(self) -> None:
        profiles = demo_personas()[:1]
        profiles[0]["visits"].reverse()
        self.respond(profiles)
        self.open_panel()
        expect(self.page.locator(".visit time")).to_have_text(["01.11.2026", "08.11.2026", "15.11.2026"])

    def test_empty_visits(self) -> None:
        profiles = demo_personas()[:1]
        profiles[0]["visits"] = []
        self.respond(profiles)
        self.open_panel()
        expect(self.page.locator(".empty-visits")).to_be_visible()
        expect(self.page.locator(".visit")).to_have_count(0)

    def test_api_text_is_never_executed_as_markup(self) -> None:
        profiles = demo_personas()[:1]
        text = '<img src=x onerror="window.injected = true">'
        profiles[0]["title"] = text
        profiles[0]["description"] = "<script>window.injected = true</script>"
        self.respond(profiles)
        self.open_panel()
        expect(self.page.locator(".profile-title")).to_have_text(text)
        expect(self.page.locator("#personas-list img, #personas-list script")).to_have_count(0)
        self.assertIsNone(self.page.evaluate("window.injected"))

    def test_close_escape_and_keyboard_focus(self) -> None:
        opener = self.page.locator("#open-personas")
        opener.focus()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#close-personas")).to_be_focused()
        expect(self.page.locator(".profile-card")).to_have_count(3)
        for _ in range(6):
            self.page.keyboard.press("Tab")
            self.assertTrue(self.page.evaluate("document.activeElement.closest('dialog') !== null"))
        self.page.locator("#close-personas").focus()
        self.page.keyboard.press("Shift+Tab")
        expect(self.page.locator(".profile-summary").last).to_be_focused()
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#personas-panel")).not_to_be_visible()
        expect(opener).to_be_focused()
        expect(opener).to_have_attribute("aria-expanded", "false")

    def test_reopening_fetches_fresh_data(self) -> None:
        self.open_panel()
        expect(self.page.locator(".profile-card")).to_have_count(3)
        self.page.locator("#close-personas").click()
        self.respond([])
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "empty")
        expect(self.page.locator(".profile-card")).to_have_count(0)

    def test_closing_during_request_and_reopening(self) -> None:
        pending = []
        self.page.route("**/api/personas", lambda route: pending.append(route))
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "loading")
        self.page.locator("#close-personas").click()
        expect(self.page.locator("#personas-panel")).not_to_be_visible()
        self.open_panel()
        self.page.wait_for_timeout(100)
        self.assertEqual(len(pending), 2)
        pending[1].fulfill(json=demo_personas()[:1])
        expect(self.page.locator(".profile-card")).to_have_count(1)
        pending[0].fulfill(json=demo_personas())
        expect(self.page.locator(".profile-card")).to_have_count(1)

    def test_timeout_offers_retry(self) -> None:
        self.page.route("**/api/personas", lambda route: None)
        self.open_panel()
        expect(self.page.locator("#personas-status")).to_have_attribute("data-state", "error", timeout=13000)
        expect(self.page.locator("#personas-status")).to_contain_text("долго не отвечает")
        expect(self.page.locator("#retry-personas")).to_be_visible()

    def test_responsive_layout_and_long_profile_text(self) -> None:
        profiles = demo_personas()[:1]
        profiles[0]["title"] = "ДлинноеНазваниеБезПробелов" * 10
        profiles[0]["description"] = "Описание" * 50
        self.respond(profiles)
        for width in [320, 375, 768, 1440]:
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 900})
                self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
                self.open_panel()
                expect(self.page.locator(".profile-card")).to_have_count(1)
                bounds = self.page.locator("#personas-panel").bounding_box()
                self.assertGreaterEqual(bounds["x"], 0)
                self.assertLessEqual(bounds["x"] + bounds["width"], width)
                self.assertTrue(self.page.locator(".drawer-scroll").evaluate("node => node.scrollWidth <= node.clientWidth"))
                self.page.locator("#close-personas").click()


if __name__ == "__main__":
    unittest.main()
