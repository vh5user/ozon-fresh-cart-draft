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

    def assert_purchase(self, visit, expected):
        expect(self.page.locator("#current-visit")).to_have_text(f"Визит {visit}")
        with self.page.expect_response("**/api/session/purchase") as purchase:
            self.page.locator("#purchase-submit").click()
        self.assertEqual(purchase.value.status, 200)
        order = purchase.value.request.post_data_json or {}
        self.assertEqual(order["expected_visit_number"], visit)
        self.assertCountEqual(order["items"], [{"sku": sku, "qty": qty} for sku, qty in expected.items()])
        expect(self.page.locator("#current-visit")).to_have_text(f"Визит {visit + 1}")

    def test_starter_products_fit_mobile_and_share_one_explanation(self):
        self.page.set_viewport_size({"width": 375, "height": 812})
        cards = self.page.locator("#explore-items article")
        self.assertEqual(cards.count(), 8)
        self.assertEqual(cards.locator(".reason-text, .reason-badge").count(), 0)
        expect(self.page.locator("#explore-hint")).to_be_visible()
        for row in cards.all():
            expect(row).to_contain_text("SKU " + row.get_attribute("data-sku"))
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
        self.quick.click()
        self.assert_purchase(1, {int(self.quick.get_attribute("data-sku")): 1})
        expect(self.page.locator("#explore-hint")).to_be_hidden()
        expect(self.page.locator("#draft-items .reason-text").first).to_be_visible()
        self.page.locator("#preset-new").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 1")
        expect(self.page.locator("#draft-items article")).to_have_count(0)

    def test_cart_edits_require_confirmation_before_changing_visit(self):
        self.page.locator("#preset-regular").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 2")
        row = self.page.locator("#draft-items article").first
        original = int(row.locator(".item-quantity").inner_text())
        row.locator('[data-quantity-change="1"]').click()
        dialogs, requests = [], []
        self.page.on("request", lambda r: requests.append(r.url) if "/api/session/" in r.url else None)

        def cancel(dialog):
            dialogs.append(dialog.message)
            dialog.dismiss()

        self.page.on("dialog", cancel)
        for index, selector in enumerate(("#next-visit", "#previous-visit", "#preset-new",
                                          "#preset-items", "#preset-days", "#preset-regular"), 1):
            self.page.locator(selector).click()
            self.assertEqual(len(dialogs), index, selector)
            self.assertIn("изменения", dialogs[-1].lower())
            expect(self.page.locator("#current-visit")).to_have_text("Визит 2")
            expect(row.locator(".item-quantity")).to_have_text(str(original + 1))
        self.page.locator("#open-personas").click()
        self.page.locator(".play-visit").first.click()
        self.assertEqual(len(dialogs), 7)
        self.assertEqual(requests, [])
        self.page.locator("#close-personas").click()
        row.locator('[data-quantity-change="-1"]').click()
        self.page.locator("#next-visit").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 3")
        self.assertEqual(len(dialogs), 7)
        expect(self.page.locator("#checkout-title")).to_have_text("Оформление покупки")

    def test_confirmed_visit_change_clears_undo_and_unchanged_cart_skips_prompt(self):
        self.page.locator("#preset-regular").click()
        visit = self.page.locator("#current-visit")
        expect(visit).to_have_text("Визит 2")
        remove = self.page.locator("#draft-items .remove-button").first
        restore = self.page.locator("#removed-items button")
        remove.click()
        restore.click()
        self.page.locator("#next-visit").click()
        expect(visit).to_have_text("Визит 3")
        for selector, number in (("#previous-visit", 2), ("#next-visit", 3)):
            remove.click()
            with self.page.expect_event("dialog"):
                self.page.once("dialog", lambda dialog: dialog.accept())
                self.page.locator(selector).click()
            expect(visit).to_have_text(f"Визит {number}")
            expect(restore).to_have_count(0)

    def test_removed_products_can_be_restored_in_any_order(self):
        self.page.locator("#preset-regular").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 2")
        rows = self.page.locator("#draft-items article")
        for _ in range(2):
            rows.first.locator('[data-quantity-change="1"]').click()
        expected = {int(row.get_attribute("data-sku")): int(row.locator(".item-quantity").inner_text())
                    for row in rows.all()}
        removed = list(expected)[:2]
        for sku in removed:
            self.page.locator(f'#draft-items [data-sku="{sku}"] .remove-button').click()
        buttons = self.page.locator("#removed-items button")
        self.assertEqual(buttons.count(), 2)
        self.page.once("dialog", lambda d: d.dismiss())
        self.page.locator("#previous-visit").click()
        self.page.route("**/api/session/init", lambda r: r.fulfill(status=503, json={}), times=1)
        self.page.once("dialog", lambda d: d.accept())
        self.page.locator("#next-visit").click()
        expect(self.page.locator("#scenario-status")).to_contain_text("Не удалось")
        self.page.route("**/api/session/purchase", lambda r: r.fulfill(status=422, json={}), times=1)
        with self.page.expect_response("**/api/session/purchase") as purchase:
            self.page.locator("#purchase-submit").click()
        self.assertEqual(purchase.value.status, 422)
        for sku in reversed(removed):
            self.page.locator(f'#removed-items [data-sku="{sku}"] button').click()
            expect(self.page.locator(f'#draft-items [data-sku="{sku}"] .item-quantity')).to_have_text(str(expected[sku]))
        expect(buttons).to_have_count(0)
        last_removed = int(rows.first.get_attribute("data-sku"))
        rows.first.locator(".remove-button").click()
        del expected[last_removed]
        self.assert_purchase(2, expected)
        expect(buttons).to_have_count(0)

    def test_identical_names_remain_distinct_through_purchase(self):
        skus = (3867, 223236)
        self.assertCountEqual(self.search_catalog("Лимонад Черноголовка Кола, 2 л"), skus)
        for sku in skus:
            result = self.page.locator(f'#search-results [data-sku="{sku}"]')
            self.assertIn(f"SKU {sku}", result.inner_text())
            result.get_by_role("button", name=re.compile(f"SKU {sku}")).click()
            expect(self.page.locator("#catalog-status")).to_contain_text(f"SKU {sku}")
            row = self.page.locator(f'#draft-items [data-sku="{sku}"]')
            expect(row).to_contain_text(f"SKU {sku}")
            for button in row.get_by_role("button").all():
                expect(button).to_have_accessible_name(re.compile(f"SKU {sku}"))
        first = self.page.locator('#draft-items [data-sku="3867"]')
        first.locator('[data-quantity-change="1"]').click()
        first.locator(".remove-button").click()
        self.page.get_by_role("button", name=re.compile("Вернуть .*SKU 3867")).click()
        self.assert_purchase(1, {3867: 2, 223236: 1})
        for sku in skus:
            expect(self.page.locator(f'#draft-items [data-sku="{sku}"]')).to_contain_text(f"SKU {sku}")

    def test_removed_profile_item_can_be_readded_without_resetting_edits(self):
        self.page.locator("#preset-regular").click()
        expect(self.page.locator("#player-title")).to_have_text("Регулярное повторение товара")
        self.page.locator("#next-visit").click()
        expect(self.page.locator("#current-visit")).to_have_text("Визит 3")
        item = self.page.locator('#draft-items [data-sku="148663"]')
        name = "Колбаски Охотничьи"
        expect(item.locator("h3")).to_contain_text(name)
        item.locator(".remove-button").click()
        expect(item).to_have_count(0)
        self.page.locator('#draft-items [data-quantity-change="1"]').first.click()
        expected = {
            int(row.get_attribute("data-sku") or ""): int(row.locator(".item-quantity").inner_text())
            for row in self.page.locator("#draft-items [data-sku]").all()
        }
        self.page.locator("#catalog-query").fill(name)
        result = self.page.locator('#search-results [data-sku="148663"]')
        expect(result.locator("h3")).to_contain_text(name)
        result.get_by_role("button").click()
        expect(item.locator("h3")).to_contain_text(name)
        expect(self.page.locator("#removed-items button")).to_have_count(0)
        self.assert_purchase(3, {**expected, 148663: 1})

    def test_new_user_can_find_and_buy_sausage(self):
        for query in ("колбаса", "колбасу"):
            with self.subTest(query=query):
                self.page.locator("#preset-new").click()
                self.page.locator("#catalog-query").fill(query)
                result = self.page.locator("#search-results [data-sku]").filter(has_text="колбас").first
                expect(result.locator("h3")).to_contain_text("колбас", ignore_case=True)
                sku = int(result.get_attribute("data-sku") or "")
                result.get_by_role("button").click()
                expect(self.page.locator(f'#draft-items [data-sku="{sku}"]')).to_be_visible()
                self.assert_purchase(1, {sku: 1})

    def search_catalog(self, query):
        with self.page.expect_response("**/api/catalog/search?**") as response:
            self.page.locator("#catalog-query").fill(query)
        self.assertEqual(response.value.status, 200)
        skus = [product["sku"] for product in response.value.json()]
        results = self.page.locator("#search-results [data-sku]")
        expect(results).to_have_count(len(skus))
        shown = [int(row.get_attribute("data-sku") or "") for row in results.all()]
        self.assertCountEqual(shown, skus)
        return shown

    def test_new_user_finds_eggs_by_grade_and_sku(self):
        self.page.locator("#preset-new").click()
        for query in ("яйца С0", "яйца СО", "куриные СО", "куриные С0"):
            with self.subTest(query=query):
                self.assertCountEqual(self.search_catalog(query), [96996, 130073, 164779])
        for query in ("СО Волжанин", "С0 Волжанин"):
            self.assertEqual(self.search_catalog(query), [164779])
        self.assertEqual(self.search_catalog("96996"), [96996])

    def test_new_user_can_readd_eggs_without_resetting_edits(self):
        self.page.locator("#preset-new").click()
        self.quick.click()
        other_sku = int(self.quick.get_attribute("data-sku") or "")
        other = self.page.locator(f'#draft-items [data-sku="{other_sku}"]')
        eggs = self.page.locator('#draft-items [data-sku="96996"]')
        result = self.page.locator('#search-results [data-sku="96996"]')
        self.assertIn(96996, self.search_catalog("яйца С0"))
        result.get_by_role("button").click()
        expect(eggs.locator("h3")).to_contain_text("Яйца куриные отборные СО")
        eggs.locator(".remove-button").click()
        expect(eggs).to_have_count(0)
        other.locator('[data-quantity-change="1"]').click()
        expect(other.locator(".item-quantity")).to_have_text("2")
        self.assertEqual(self.search_catalog("96996"), [96996])
        result.get_by_role("button").click()
        expect(eggs.locator(".item-quantity")).to_have_text("1")
        expect(other.locator(".item-quantity")).to_have_text("2")
        self.assert_purchase(1, {other_sku: 2, 96996: 1})
        history = self.page.locator("#session-history .session-visit")
        expect(history.locator("strong")).to_have_text("Визит 1")
        expect(history).to_contain_text("Куплено: 3 ед.")

    def test_new_user_can_buy_both_milk_brands(self):
        self.page.locator("#preset-new").click()
        for brand, sku in (("ЭкоНива", 43149), ("Село Зеленое", 133075)):
            query = "ЭкоНива 1л" if sku == 43149 else brand
            self.assertIn(sku, self.search_catalog(query), brand)
            result = self.page.locator(f'#search-results [data-sku="{sku}"]')
            expect(result.locator("h3")).to_contain_text(brand)
            result.get_by_role("button").click()
            expect(self.page.locator(f'#draft-items [data-sku="{sku}"] h3')).to_contain_text(brand)
        self.assert_purchase(1, {43149: 1, 133075: 1})
        expect(self.page.locator("#session-history .session-visit")).to_contain_text("Куплено: 2 ед.")

    def test_day_and_week_change_the_draft_for_the_same_purchase(self):
        purchases = []
        self.page.on("response", lambda r: purchases.append(r) if r.url.endswith("/api/session/purchase") else None)
        self.page.get_by_role("button", name="Через день и через неделю").click()
        variants = self.page.locator("#comparison .variant")
        expect(variants).to_have_count(2)
        self.assertEqual(len(purchases), 2)
        orders = [response.request.post_data_json or {} for response in purchases]
        self.assertEqual([order["days_passed"] for order in orders], [1, 7])
        self.assertCountEqual(orders[0]["items"], orders[1]["items"])
        drafts = []
        for variant, response in zip(variants.all(), purchases):
            skus = {item["sku"] for item in response.json()["draft"]}
            shown = {int(row.get_attribute("data-sku") or "") for row in variant.locator("li").all()}
            self.assertEqual(shown, skus)
            drafts.append(skus)
        self.assertNotEqual(*drafts)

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
        # У профиля с короткой историей оба интервала дают один черновик.
        # Выбираем его для сравнения, сами прогнозы по-прежнему считает сервер.
        def short_history(route):
            response = route.fetch()
            profile = next(p for p in response.json() if p["persona_id"] == "user_917")
            route.fulfill(response=response, json=[profile])

        self.page.route("**/api/personas", short_history, times=1)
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
