"""Проверки запущенного демостенда. Для запуска нужен Playwright с Chromium или Chrome."""

import os
import re
import unittest

from playwright.sync_api import expect, sync_playwright


class CartBrowserTests(unittest.TestCase):
    def setUp(self):
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        self.addCleanup(browser.close)
        self.page = browser.new_page(locale="ru-RU")
        self.page.clock.install(time="2026-01-01")
        self.page.goto(os.getenv("CART_URL", "http://127.0.0.1:8000"))
        self.quick = self.page.locator(".quick-item").first
        expect(self.quick).to_be_enabled()

    def test_quantity_change_and_removal_clear_old_confirmation(self):
        self.quick.click()
        status = self.page.locator("#scenario-status")
        expect(status).to_contain_text("В корзине")
        self.page.locator('#draft-items [data-quantity-change="1"]').first.click()
        expect(status).to_be_empty()
        self.page.locator("#catalog-query").fill("сыр")
        self.page.locator("#search-results button").first.click()
        expect(self.page.locator("#catalog-status")).to_contain_text("В корзине")
        for button in self.page.locator("#draft-items .remove-button").all()[::-1]:
            button.click()
        expect(self.page.locator("#catalog-status")).to_be_empty()
        expect(self.page.locator("#draft-items")).to_contain_text("Черновик пуст")

    def start_search(self, searches):
        self.page.route("**/api/catalog/search?**", lambda route: searches.append(route))
        self.page.clock.pause_at("2026-01-02")
        with self.page.expect_request("**/api/catalog/search?**") as request:
            self.page.locator("#catalog-query").fill("сыр")
            self.page.clock.run_for(250)
        return request.value

    def test_search_finishes_during_rejected_purchase(self):
        self.quick.click()
        self.page.locator("#days-passed").fill("100000")
        searches, purchases = [], []
        self.page.route("**/api/session/purchase", lambda route: purchases.append(route))
        self.start_search(searches)
        with self.page.expect_request("**/api/session/purchase"):
            self.page.locator("#purchase-submit").click()
        searches[0].continue_()
        result = self.page.locator("#search-results button").first
        expect(result).to_be_disabled()
        with self.page.expect_response("**/api/session/purchase") as response:
            purchases[0].continue_()
        self.assertEqual(response.value.status, 422)
        expect(result).to_be_enabled()
        expect(self.page.locator("#catalog-status")).to_contain_text("Найдено")
        expect(self.page.locator("#current-visit")).to_have_text("Визит 1")
        self.assertEqual(len(searches), 1)

    def purchase_before_search(self, days):
        self.quick.click()
        self.page.locator("#days-passed").fill(days)
        purchases, searches = [], []
        self.page.route("**/api/session/purchase", lambda route: purchases.append(route))

        def track_search(request):
            if "/api/catalog/search?" in request.url:
                searches.append(request)

        self.page.on("request", track_search)
        self.page.clock.pause_at("2026-01-02")
        query = self.page.locator("#catalog-query")
        query.fill("сыр")
        with self.page.expect_request("**/api/session/purchase"):
            self.page.locator("#purchase-submit").click()
        self.page.clock.run_for(500)
        expect(query).to_be_disabled()
        expect(self.page.locator("#catalog-submit")).to_be_disabled()
        expect(self.quick).to_be_disabled()
        self.assertEqual(len(searches), 0)
        with self.page.expect_response("**/api/session/purchase") as response:
            purchases[0].continue_()
        return response.value.status, searches

    def test_deferred_search_runs_once_after_rejected_purchase(self):
        status, searches = self.purchase_before_search("100000")
        self.assertEqual(status, 422)
        expect(self.page.locator("#catalog-query")).to_have_value("сыр")
        expect(self.page.locator("#search-results button").first).to_be_enabled()
        expect(self.page.locator("#search-results")).to_contain_text("Сыр")
        self.page.clock.run_for(500)
        self.assertEqual(len(searches), 1)

    def assert_search_cleared(self):
        query = self.page.locator("#catalog-query")
        expect(query).to_be_enabled()
        expect(query).to_have_value("")
        expect(self.page.locator("#search-results")).to_be_empty()
        expect(self.page.locator("#catalog-status")).to_be_empty()

    def test_successful_purchase_discards_deferred_search(self):
        status, searches = self.purchase_before_search("7")
        self.assertEqual(status, 200)
        expect(self.page.locator("#current-visit")).to_have_text("Визит 2")
        self.page.clock.run_for(500)
        self.assertEqual(len(searches), 0)
        self.assert_search_cleared()

    def check_search_cancellation(self, button):
        searches = []
        request = self.start_search(searches)
        with self.page.expect_event("requestfailed", predicate=lambda r: r == request):
            self.page.locator(button).click()
        self.assert_search_cleared()
        self.assertEqual(len(searches), 1)

    def test_new_session_cancels_in_flight_search(self):
        self.check_search_cancellation("#preset-new")

    def test_successful_purchase_cancels_in_flight_search(self):
        self.quick.click()
        self.check_search_cancellation("#purchase-submit")
        expect(self.page.locator("#current-visit")).to_have_text("Визит 2")

    def test_player_counts_days_from_the_previous_visit(self):
        self.page.locator("#preset-regular").click()
        # Прошлый визит мог пройти без покупки, поэтому говорим о визите.
        expect(self.page.locator("#player-gap")).to_contain_text("С предыдущего визита прошло")

    def test_coverage_distinguishes_empty_visit_from_zero_hits(self):
        coverage = self.page.locator(".telemetry-row").filter(has_text="Покрытие прошлой покупки").locator("dd")
        no_purchase = coverage.inner_text()
        self.assertNotIn("%", no_purchase)
        self.page.locator("#preset-regular").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 2")
        expect(coverage).to_have_text(re.compile(r"^0\s*%$"))

        # У первого профиля десятый визит прошел без покупки.
        self.page.locator("#open-personas").click()
        profile = self.page.locator(".profile-card").first
        profile.locator("select").select_option("10")
        profile.locator(".play-visit").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 11")
        expect(coverage).to_have_text(no_purchase)

    def test_matching_time_decay_drafts_suggest_comparing_additions(self):
        self.page.locator("#preset-days").click()
        comparison = self.page.locator("#comparison")
        expect(comparison).to_contain_text("Состав и количество совпали")
        expect(comparison).to_contain_text("time_decay")
        expect(comparison).to_contain_text("Одна база, разные добавки")
        self.page.locator("#preset-items").click()
        expect(comparison).to_contain_text("Один интервал, две покупки")
        expect(comparison).not_to_contain_text("Одна база, разные добавки")

    def test_product_icons_distinguish_yogurt_from_its_flavor(self):
        self.check_product_icons((
            ("Йогурт", "", "milk"),
            ("Йогурт питьевой Клубника-Банан", "Йогурт", "milk"),
            ("Йогурт питьевой Яблоко-Груша", "Молочные продукты", "milk"),
            ("Густой йогурт с ягодами", "", "milk"),
            ("ЙОГУРТ с какао", "", "milk"),
            ("Биойогурт с бананом", "Молочные продукты", "milk"),
            ("Клубника-Банан", "Питьевой йогурт", "milk"),
            ("Огурцы", "", "vegetable"),
            ("Свежий огурец", "", "vegetable"),
            ("Бананы", "Фрукты", "fruit"),
            ("Какао с молоком", "Напитки", "coffee"),
            ("Сыр", "Молочные продукты", "cheese"),
            ("Сыр плавленый „Йогурт“", "Сыры", "cheese"),
            ("Булочка „Йогурт-клубника“", "Выпечка", "bread"),
            ("Булочка с йогуртовой начинкой", "", "bread"),
            ("Сыр плавленый „Йогурт“", "Молочные продукты", "cheese"),
            ("Булочка „Йогурт-клубника“", "Другие продукты", "bread"),
            ("Булочка „Йогурт-клубника“", "Без категории", "bread"),
            ("Йогурт с сыром", "Молочные продукты", "milk"),
            ("Клубничный йогурт с бананом", "Молочные продукты", "milk"),
            ("Банановый йогурт", "Без категории", "milk"),
        ))

    def test_product_icons_use_product_types_from_profiles(self):
        self.check_product_icons((
            ("Ребра свиные Деликатесные", "Крупнокусковая нарезка", "meat"),
            ("Окорок свиной", "Крупнокусковая нарезка", "meat"),
            ("Нарезка", "Крупнокусковая нарезка", "other"),
            ("Корм сухой для кошек с говядиной", "Сухие корма", "other"),
            ("Мясное ассорти", "Сухие корма", "other"),
            ("Сухой корм для собак с индейкой", "Без категории", "other"),
            ("Сырок творожный, глазированный, с какао", "Сырки", "milk"),
            ("Набор сырков глазированных", "Сырки", "milk"),
            ("Сыр творожный сливочный", "Мягкий, творожный", "cheese"),
            ("Колбаса сырокопченая", "Сырокопченая колбаса", "meat"),
            ("Порошок стиральный Автомат", "Для цветного белья", "other"),
            ("Томаты черри", "Помидоры", "vegetable"),
            ("Манная крупа", "Другие виды круп", "grocery"),
            ("Шоколад темный пористый", "Горький", "other"),
            ("Рис Басмати", "Рис", "grocery"),
        ))

    def check_product_icons(self, cases):
        for name, category, icon in cases:
            with self.subTest(name=name, category=category):
                actual = self.page.evaluate(
                    "product => productIcon(product).dataset.icon",
                    {"sku_name": name, "category": category},
                )
                self.assertEqual(actual, icon)


if __name__ == "__main__":
    unittest.main()
