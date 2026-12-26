"use strict";

const panel = document.querySelector("#personas-panel");
const openButton = document.querySelector("#open-personas");
const closeButton = document.querySelector("#close-personas");
const retryButton = document.querySelector("#retry-personas");
const statusMessage = document.querySelector("#personas-status");
const profilesList = document.querySelector("#personas-list");
const dayFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
let activeRequest = null;

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function validIdentifier(value) {
  return (typeof value === "string" && value.trim().length > 0) || Number.isSafeInteger(value);
}

function validDate(value) {
  return typeof value === "string" && /^\d{4}-\d{2}-\d{2}T/.test(value) && Number.isFinite(Date.parse(value));
}

function dateLabel(value) {
  return value.slice(0, 10).split("-").reverse().join(".");
}

function validatePersonas(data) {
  if (!Array.isArray(data)) throw new Error("Ожидается список профилей.");
  const ids = new Set();
  for (const profile of data) {
    if (!profile || typeof profile.persona_id !== "string" || !profile.persona_id.trim() ||
        ids.has(profile.persona_id) || typeof profile.title !== "string" || !profile.title.trim() ||
        typeof profile.description !== "string" || !validIdentifier(profile.user_client_id) ||
        !Array.isArray(profile.visits)) {
      throw new Error("Некорректный профиль.");
    }
    profile.visits.sort((a, b) => a.visit_index - b.visit_index);
    ids.add(profile.persona_id);
    const visitIds = new Set();
    for (const visit of profile.visits) {
      if (!visit || !Number.isSafeInteger(visit.visit_index) || visit.visit_index < 1 ||
          visitIds.has(visit.visit_index) || !validDate(visit.timestamp) ||
          !Number.isFinite(visit.days_since_prev) || visit.days_since_prev < 0 ||
          !Array.isArray(visit.items)) {
        throw new Error("Некорректная история визитов.");
      }
      visitIds.add(visit.visit_index);
      for (const item of visit.items) {
        if (!item || !Number.isSafeInteger(item.sku) || !Number.isSafeInteger(item.qty) || item.qty < 1) {
          throw new Error("Некорректный состав покупки.");
        }
      }
    }
  }
  return data;
}

function renderVisit(visit, position) {
  const row = element("li", "visit");
  const heading = element("div", "visit-heading");
  const date = element("time", "", dateLabel(visit.timestamp));
  date.dateTime = visit.timestamp;
  heading.append(element("strong", "", `Визит ${visit.visit_index}`), date);
  const gap = position === 0 ? "Начало истории" : `Дней с прошлого визита: ${dayFormat.format(visit.days_since_prev)}`;
  row.append(heading, element("p", "visit-gap", gap));
  const items = element("ul", "visit-items");
  for (const item of visit.items) {
    items.append(element("li", "", `${item.sku_name || `SKU ${item.sku}`} · ${item.qty} шт.`));
  }
  row.append(visit.items.length ? items : element("p", "visit-gap", "Покупки не указаны."));
  return row;
}

function renderPersonas(profiles) {
  const cards = document.createDocumentFragment();
  profiles.forEach((profile, index) => {
    const card = element("details", "profile-card");
    card.open = index === 0;
    const summary = element("summary", "profile-summary");
    const heading = element("span", "profile-heading");
    heading.append(element("span", "profile-title", profile.title));
    heading.append(element("span", "profile-meta", `Визитов в истории: ${profile.visits.length}`));
    summary.append(heading);
    card.append(summary, element("p", "profile-description", profile.description));
    const visits = profile.visits;
    if (visits.length) {
      const history = element("ol", "visits");
      history.append(...visits.map(renderVisit));
      const controls = element("div", "visit-picker");
      const select = element("select", "");
      select.setAttribute("aria-label", `Визит профиля ${profile.title}`);
      visits.forEach((visit, position) => {
        select.add(new Option(`Визит ${visit.visit_index} · ${dateLabel(visit.timestamp)}`, position));
      });
      if (playing?.profile.persona_id === profile.persona_id) select.value = String(playing.position);
      const play = actionButton("Открыть визит", "button button-outline play-visit",
        `Открыть выбранный визит профиля ${profile.title}`, () => launchProfile(profile, Number(select.value)));
      play.disabled = busy || !!pendingPurchase;
      controls.append(select, play);
      card.append(controls, history);
    } else {
      card.append(element("p", "empty-visits", "История визитов пока пуста."));
    }
    cards.append(card);
  });
  profilesList.replaceChildren(cards);
}

async function loadPersonas() {
  if (activeRequest) activeRequest.abort();
  const request = new AbortController();
  activeRequest = request;
  let timedOut = false;
  const timeout = window.setTimeout(() => { timedOut = true; request.abort(); }, 10000);
  profilesList.replaceChildren();
  profilesList.setAttribute("aria-busy", "true");
  retryButton.hidden = true;
  statusMessage.dataset.state = "loading";
  statusMessage.textContent = "Загружаем профили поведения…";
  try {
    const response = await fetch("/api/personas", { signal: request.signal, headers: { Accept: "application/json" }, cache: "no-store" });
    if (!response.ok) throw new Error(`Ответ сервера: ${response.status}`);
    const profiles = validatePersonas(await response.json());
    if (request !== activeRequest || !panel.open) return;
    renderPersonas(profiles);
    statusMessage.dataset.state = profiles.length ? "ready" : "empty";
    const source = response.headers.get("X-Personas-Source") === "demo" ? "Демонстрационные профили: искусственные истории для проверки интерфейса." : "Профили получены от сервера.";
    statusMessage.textContent = profiles.length ? `${source}\nЗагружено профилей: ${profiles.length}` : "Профилей пока нет. Они появятся после подготовки данных.";
  } catch (error) {
    if (request !== activeRequest || !panel.open || (request.signal.aborted && !timedOut)) return;
    statusMessage.dataset.state = "error";
    statusMessage.textContent = timedOut ? "Сервер долго не отвечает. Попробуйте загрузить профили ещё раз." : "Не удалось загрузить профили. Проверьте, запущен ли локальный сервер, и попробуйте снова.";
    retryButton.hidden = false;
  } finally {
    window.clearTimeout(timeout);
    if (request === activeRequest) {
      profilesList.setAttribute("aria-busy", "false");
      activeRequest = null;
    }
  }
}

openButton.addEventListener("click", () => {
  panel.showModal();
  document.body.classList.add("panel-open");
  openButton.setAttribute("aria-expanded", "true");
  loadPersonas();
});
closeButton.addEventListener("click", () => panel.close());
retryButton.addEventListener("click", loadPersonas);
panel.addEventListener("keydown", (event) => {
  if (event.key !== "Tab") return;
  const controls = [...panel.querySelectorAll("button:not(:disabled), select:not(:disabled), summary")]
    .filter(node => node.getClientRects().length > 0);
  const first = controls[0];
  const last = controls[controls.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
});
panel.addEventListener("close", () => {
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  profilesList.setAttribute("aria-busy", "false");
  document.body.classList.remove("panel-open");
  openButton.setAttribute("aria-expanded", "false");
  openButton.focus();
});

const draftItems = document.querySelector("#draft-items");
const removedItems = document.querySelector("#removed-items");
const exploreTitle = document.querySelector("#explore-title");
const exploreHint = document.querySelector("#explore-hint");
const exploreItems = document.querySelector("#explore-items");
const draftCount = document.querySelector("#draft-count");
const cartMessage = document.querySelector("#cart-message");
const catalogForm = document.querySelector("#catalog-form");
const catalogQuery = document.querySelector("#catalog-query");
const searchQuantity = document.querySelector("#search-quantity");
const searchButton = document.querySelector("#catalog-submit");
const catalogStatus = document.querySelector("#catalog-status");
const searchResults = document.querySelector("#search-results");
const purchaseForm = document.querySelector("#purchase-form");
const daysField = document.querySelector("#days-passed");
const purchaseButton = document.querySelector("#purchase-submit");
const purchaseStatus = document.querySelector("#purchase-status");
const sessionStatus = document.querySelector("#session-status");
const restartButton = document.querySelector("#restart-session");
const currentVisit = document.querySelector("#current-visit");
const visitDate = document.querySelector("#visit-date");
const sessionHistory = document.querySelector("#session-history");
const modelTelemetry = document.querySelector("#model-telemetry");
const sourceNote = document.querySelector("#source-note");
const reasonLabels = new Map([
  ["favorite", "В избранном"], ["search", "Поиск"], ["click", "Открывали карточку"],
  ["view", "Просмотр"], ["cycle", "Пора пополнить запас"], ["habit", "Привычная покупка"],
  ["collab", "Покупают вместе"], ["popular", "Популярное"], ["model_score", "Рекомендация"],
]);
const percentFormat = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });
let session = null;
let cart = new Map();
const removedProducts = new Map();
let starterSelection = false;
let busy = false;
let pendingPurchase = null;
let needsNewSession = false;
let searchRequest = null;
let searchTimer = null;
let searchDeferred = false;

function showStatus(node, message, state = "") {
  node.textContent = message;
  node.dataset.state = state;
}

class RequestError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function requestJson(path, { body, signal } = {}) {
  const headers = { Accept: "application/json" };
  const options = { headers, cache: "no-store", signal: signal || AbortSignal.timeout(20000) };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    options.method = "POST";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new RequestError(response.status, typeof data?.detail === "string" ? data.detail : "");
  }
  return { data: await response.json(), headers: response.headers };
}

function nonblank(value) {
  return typeof value === "string" && value.trim().length > 0;
}

function positiveInteger(value) {
  return Number.isSafeInteger(value) && value > 0;
}

function validProduct(product) {
  return product && Number.isSafeInteger(product.sku) && nonblank(product.sku_name) && nonblank(product.category);
}

function validFraction(value) {
  return Number.isFinite(value) && value >= 0 && value <= 1;
}

function validRecommendation(product) {
  return validProduct(product) && validFraction(product.pred_prob) &&
    nonblank(product.reason_tag) && nonblank(product.reason_text);
}

function validateSession(data) {
  if (!data || !nonblank(data.playground_session_id) || !positiveInteger(data.visit_number) ||
      !validDate(data.current_virtual_date) || !Array.isArray(data.draft) || !Array.isArray(data.explore) ||
      !data.draft.every(item => validRecommendation(item) && positiveInteger(item.recommended_qty)) ||
      !data.explore.every(validRecommendation) || !Array.isArray(data.history_summary)) {
    throw new Error("Некорректный ответ о сессии.");
  }
  const skus = [...data.draft, ...data.explore].map(item => item.sku);
  const info = data.model_telemetry;
  if (new Set(skus).size !== skus.length || !info || !nonblank(info.model_version) ||
      info.draft_size !== data.draft.length || typeof info.is_cold_start !== "boolean" ||
      !validFraction(info.last_visit_hit_rate) || !data.history_summary.every(visit =>
        visit && positiveInteger(visit.visit_number) && validDate(visit.date) &&
        Number.isFinite(visit.days_passed) && visit.days_passed >= 0 &&
        Number.isSafeInteger(visit.items_count) && visit.items_count >= 0)) {
    throw new Error("Некорректные рекомендации или история.");
  }
  return data;
}

function canEdit() {
  return session !== null && !busy && pendingPurchase === null && !needsNewSession;
}

function actionButton(label, className, description, click) {
  const button = element("button", className, label);
  button.type = "button";
  button.setAttribute("aria-label", description);
  button.addEventListener("click", click);
  return button;
}

function productLabel(product) {
  return `${product.sku_name} (SKU ${product.sku})`;
}

function productCategory(product) {
  return element("span", "category", `${product.category} | SKU ${product.sku}`);
}

function renderProduct(product, inCart) {
  const card = element("article", inCart ? "product-row" : "explore-card");
  card.dataset.block = inCart ? "draft" : "explore";
  card.dataset.sku = product.sku;
  const info = element("div", "product-info");
  info.append(productCategory(product), element("h3", "", product.sku_name));
  if (product.reason_tag && !starterSelection) {
    const label = reasonLabels.get(product.reason_tag) || "Рекомендация";
    info.append(element("span", "reason-badge", label), element("p", "reason-text", product.reason_text));
  }
  card.append(productIcon(product), info);
  if (!inCart) {
    const add = actionButton("+", "add-button", `Добавить ${productLabel(product)}`, () => addProduct(product, 1, true));
    add.disabled = !canEdit();
    card.append(add);
    return card;
  }
  const actions = element("div", "product-actions");
  const quantity = element("div", "quantity");
  const minus = actionButton("−", "", `Уменьшить количество: ${productLabel(product)}`, () => changeQuantity(product.sku, -1));
  const plus = actionButton("+", "", `Увеличить количество: ${productLabel(product)}`, () => changeQuantity(product.sku, 1));
  const remove = actionButton("Убрать", "remove-button", `Убрать ${productLabel(product)}`, () => {
    if (!canEdit()) return;
    removedProducts.set(product.sku, product);
    cart.delete(product.sku);
    updateCart();
    removedItems.querySelector(`[data-sku="${product.sku}"] button`)?.focus({ preventScroll: true });
    cartMessage.textContent = `Удалено: ${productLabel(product)}.`;
  });
  minus.dataset.quantityChange = "-1";
  plus.dataset.quantityChange = "1";
  minus.disabled = !canEdit() || product.qty <= 1;
  plus.disabled = !canEdit() || product.qty === Number.MAX_SAFE_INTEGER;
  remove.disabled = !canEdit();
  quantity.append(minus, element("span", "item-quantity", product.qty), plus);
  actions.append(quantity, remove);
  card.append(actions);
  return card;
}

function renderRemovedProducts() {
  document.querySelector("#removed-products").hidden = !removedProducts.size;
  removedItems.replaceChildren(...Array.from(removedProducts.values(), product => {
    const row = element("li", "");
    row.dataset.sku = product.sku;
    const label = `${productLabel(product)}, ${product.qty} шт.`;
    const restore = actionButton("Вернуть", "button button-outline", `Вернуть ${label}`, () => {
      addProduct(product, product.qty, true);
    });
    restore.disabled = !canEdit();
    row.append(element("span", "product-info", label), restore);
    return row;
  }));
}

function updateCart() {
  for (const status of [scenarioStatus, catalogStatus]) {
    if (status.dataset.state === "success") showStatus(status, "");
  }
  const locked = busy || !!pendingPurchase;
  for (const button of document.querySelectorAll(".preset-buttons button, .play-visit")) button.disabled = locked;
  previousVisit.disabled = locked || !playing || playing.position === 0;
  nextVisit.disabled = locked || !playing || playing.position === playing.profile.visits.length - 1;
  const quickAdd = document.querySelector("#quick-add");
  quickAdd.replaceChildren();
  const suggestions = (session?.explore || []).slice(0, 2);
  if (suggestions.length) quickAdd.append(element("span", "", "Быстро добавить"));
  for (const product of suggestions) {
    const button = actionButton(`+ ${productLabel(product)}`, "quick-item", `Быстро добавить ${productLabel(product)}`, () => {
      if (addProduct(product, 1)) {
        showStatus(scenarioStatus, `В корзине: ${productLabel(product)}, ${cart.get(product.sku).qty} шт.`, "success");
        quickAdd.querySelector(`[data-sku="${product.sku}"]`)?.focus({ preventScroll: true });
      }
    });
    button.disabled = !canEdit();
    button.dataset.sku = product.sku;
    quickAdd.append(button);
  }
  draftCount.textContent = `${cart.size} поз.`;
  renderRemovedProducts();
  const recommendations = session?.explore.filter(item => !cart.has(item.sku) && !removedProducts.has(item.sku)) || [];
  exploreTitle.textContent = starterSelection ? "Товары для первой покупки" : "Вам также может понравиться";
  exploreHint.hidden = !starterSelection || !recommendations.length;
  if (!session) {
    draftItems.replaceChildren(element("p", "empty-state", "Черновик появится после запуска сессии."));
    exploreItems.replaceChildren();
  } else {
    draftItems.replaceChildren(...(cart.size ? Array.from(cart.values(), item => renderProduct(item, true)) :
      [element("p", "empty-state", "Черновик пуст. Добавьте товар из каталога или из подборки ниже.")]));
    exploreItems.replaceChildren(...(recommendations.length ? recommendations.map(item => renderProduct(item, false)) :
      [element("p", "empty-state", "На этот визит дополнительных предложений нет.")]));
  }
  catalogQuery.disabled = searchQuantity.disabled = searchButton.disabled = daysField.disabled = !canEdit();
  for (const button of searchResults.querySelectorAll("button")) button.disabled = !canEdit();
  purchaseButton.disabled = busy || needsNewSession || !(pendingPurchase || (session && cart.size));
  purchaseButton.textContent = busy && pendingPurchase ? "Сохраняем покупку…" :
    pendingPurchase ? "Повторить запрос покупки" : "Купить и перейти к визиту";
  restartButton.hidden = !needsNewSession && !(pendingPurchase && !busy);
}

function addProduct(product, amount, focusInCart = false) {
  if (!canEdit()) return false;
  const previous = cart.get(product.sku);
  const qty = (previous?.qty || 0) + amount;
  if (!positiveInteger(qty)) {
    cartMessage.textContent = "Слишком большое количество товара.";
    return false;
  }
  const recommendation = removedProducts.get(product.sku) || session.explore.find(item => item.sku === product.sku);
  removedProducts.delete(product.sku);
  cart.set(product.sku, { ...(previous || recommendation || product), qty });
  updateCart();
  if (focusInCart) draftItems.querySelector(`[data-sku="${product.sku}"] [data-quantity-change="1"]`)?.focus();
  cartMessage.textContent = `Добавлено: ${productLabel(product)}, ${amount} шт.`;
  return true;
}

function changeQuantity(sku, delta) {
  if (!canEdit()) return;
  const product = cart.get(sku);
  const qty = product.qty + delta;
  if (!positiveInteger(qty)) return;
  cart.set(sku, { ...product, qty });
  updateCart();
  const row = draftItems.querySelector(`[data-sku="${sku}"]`);
  const control = row.querySelector(`[data-quantity-change="${delta}"]:not(:disabled)`) || row.querySelector(".remove-button");
  control.focus({ preventScroll: true });
  cartMessage.textContent = `${productLabel(product)}: ${qty} шт.`;
}

function renderSessionDetails(headers) {
  currentVisit.textContent = `Визит ${session.visit_number}`;
  visitDate.textContent = `Дата на стенде: ${dateLabel(session.current_virtual_date)}`;
  const demo = [];
  if (headers.get("X-Catalog-Source") === "demo") demo.push("Демонстрационный каталог");
  if (headers.get("X-Model-Source") === "demo") demo.push("Базовая модель для демо");
  sourceNote.hidden = demo.length === 0;
  sourceNote.textContent = demo.join(" · ");

  const historyList = element("ol", "session-visits");
  for (const visit of session.history_summary) {
    const entry = element("li", "session-visit");
    const date = element("time", "", dateLabel(visit.date));
    date.dateTime = visit.date;
    const title = element("div", "session-visit-title");
    title.append(element("strong", "", `Визит ${visit.visit_number}`), date);
    entry.append(title, element("p", "section-hint", `Куплено: ${visit.items_count} ед. · До следующего визита: ${dayFormat.format(visit.days_passed)} дн.`));
    historyList.append(entry);
  }
  sessionHistory.replaceChildren(historyList.childElementCount ? historyList : element("p", "empty-state", "Покупок в этой демосессии ещё нет."));

  const info = session.model_telemetry;
  const measurements = [
    ["Модель", info.model_version],
    ["Позиций в прогнозе", info.draft_size],
    ["Персональные сигналы", info.is_cold_start ? "Пока нет" : "Есть"],
    ["Покрытие прошлой покупки", session.history_summary.at(-1)?.items_count ? percentFormat.format(info.last_visit_hit_rate) : "—"],
  ];
  modelTelemetry.replaceChildren(...measurements.map(([title, value]) => {
    const entry = element("div", "telemetry-row");
    entry.append(element("dt", "", title), element("dd", "", value));
    return entry;
  }));
}

function acceptSession(data, headers) {
  session = data;
  removedProducts.clear();
  cartMessage.textContent = "";
  starterSelection = headers.get("X-Catalog-Source") === "demo" && session.model_telemetry.is_cold_start &&
    !session.history_summary.length && !session.draft.length && session.explore.length > 0 &&
    session.explore.every(item => item.reason_tag === "model_score" && item.pred_prob === 0);
  cart = new Map(session.draft.map(product => [product.sku, { ...product, qty: product.recommended_qty }]));
  renderSessionDetails(headers);
}

function clearSearchResults() {
  window.clearTimeout(searchTimer);
  searchDeferred = false;
  searchRequest?.abort();
  searchRequest = null;
  searchResults.replaceChildren();
  showStatus(catalogStatus, "");
}

function clearSearch() {
  clearSearchResults();
  catalogQuery.value = "";
  searchQuantity.value = "1";
}

function confirmCartReset() {
  if (!session) return true;
  if (pendingPurchase) {
    return window.confirm("Покупка пока не подтверждена. Начать новую сессию без повтора запроса?");
  }
  const changed = cart.size !== session.draft.length ||
    session.draft.some(item => cart.get(item.sku)?.qty !== item.recommended_qty);
  return !changed || window.confirm("При переходе изменения в корзине пропадут. Продолжить без покупки?");
}

async function startSession() {
  if (busy || !confirmCartReset()) return;
  busy = true;
  updateCart();
  clearSearch();
  showStatus(sessionStatus, "Открываем сессию…");
  showStatus(purchaseStatus, "");
  try {
    const { data, headers } = await requestJson("/api/session/init", { body: {} });
    validateSession(data);
    resetScenarioView();
    needsNewSession = false;
    pendingPurchase = null;
    acceptSession(data, headers);
    showStatus(sessionStatus, "Сессия открыта.", "success");
  } catch (error) {
    if (!session) needsNewSession = true;
    showStatus(sessionStatus, error.status === 404 ? "Маршрут запуска сессии недоступен. Проверьте версию сервера." :
      "Не удалось открыть сессию. Проверьте сервер и попробуйте снова.", "error");
  } finally {
    busy = false;
    updateCart();
  }
}

function renderSearch(products) {
  searchResults.replaceChildren(...products.map(product => {
    const row = element("li", "search-result");
    row.dataset.sku = product.sku;
    const info = element("div", "product-info");
    info.append(element("h3", "", product.sku_name), productCategory(product));
    const add = actionButton("+", "add-button", `Добавить ${productLabel(product)} из каталога`, () => {
      if (!searchQuantity.reportValidity()) return;
      if (!positiveInteger(searchQuantity.valueAsNumber)) {
        showStatus(catalogStatus, "Введите целое положительное количество.", "error");
        return;
      }
      if (addProduct(product, searchQuantity.valueAsNumber)) {
        showStatus(catalogStatus, `В корзине: ${productLabel(product)}, ${cart.get(product.sku).qty} шт.`, "success");
      } else {
        showStatus(catalogStatus, "Количество товара слишком большое.", "error");
      }
    });
    add.disabled = !canEdit();
    row.append(productIcon(product), info, add);
    return row;
  }));
}

async function searchCatalog() {
  clearSearchResults();
  const query = catalogQuery.value.trim();
  if (!query) return;
  if (!canEdit()) {
    // Таймер сработал во время покупки. При возврате к этому визиту продолжим поиск.
    searchDeferred = true;
    return;
  }
  const request = new AbortController();
  searchRequest = request;
  const timeout = window.setTimeout(() => request.abort(), 12000);
  showStatus(catalogStatus, "Ищем товары…");
  try {
    const params = new URLSearchParams({ q: query, limit: "20" });
    const { data } = await requestJson(`/api/catalog/search?${params}`, { signal: request.signal });
    // Во время покупки результаты видны, но кнопки заблокированы до ответа.
    if (request !== searchRequest) return;
    if (!Array.isArray(data) || !data.every(validProduct)) throw new Error("Некорректный ответ поиска.");
    renderSearch(data);
    showStatus(catalogStatus, data.length ? `Найдено позиций: ${data.length}` : "Ничего не нашли. Попробуйте другое название.");
  } catch (error) {
    if (request === searchRequest) showStatus(catalogStatus, "Поиск недоступен. Попробуйте еще раз.", "error");
  } finally {
    window.clearTimeout(timeout);
    if (request === searchRequest) searchRequest = null;
  }
}

async function completePurchase(event) {
  event.preventDefault();
  if (!session || busy || needsNewSession) return;
  if (pendingPurchase === null) {
    const days = daysField.valueAsNumber;
    if (!cart.size || !positiveInteger(days)) {
      showStatus(purchaseStatus, "Добавьте товары и укажите целое число дней от 1.", "error");
      return;
    }
    pendingPurchase = {
      playground_session_id: session.playground_session_id,
      expected_visit_number: session.visit_number,
      items: Array.from(cart.values(), ({ sku, qty }) => ({ sku, qty })),
      days_passed: days,
    };
  }
  busy = true;
  updateCart();
  showStatus(purchaseStatus, "Сохраняем покупку и пересчитываем корзину…");
  try {
    const { data, headers } = await requestJson("/api/session/purchase", { body: pendingPurchase });
    const next = validateSession(data);
    if (next.playground_session_id !== session.playground_session_id || next.visit_number !== session.visit_number + 1) {
      throw new Error("Получен ответ для другого визита.");
    }
    const days = pendingPurchase.days_passed;
    resetScenarioView();
    acceptSession(next, headers);
    pendingPurchase = null;
    clearSearch();
    showStatus(sessionStatus, `Покупка сохранена. Дата сдвинута на ${days} дн.`, "success");
    showStatus(purchaseStatus, `Черновик для визита ${session.visit_number} обновлён.`, "success");
  } catch (error) {
    if (error.status === 404 || error.status === 409) {
      needsNewSession = true;
      pendingPurchase = null;
      showStatus(purchaseStatus, "Текущий визит недоступен. Начните новую сессию.", "error");
    } else if (error.status >= 400 && error.status < 500) {
      pendingPurchase = null;
      showStatus(purchaseStatus, error.message || "Проверьте товары и число дней.", "error");
    } else {
      showStatus(purchaseStatus, "Не получили подтверждение покупки. Повторите тот же запрос.", "error");
    }
  } finally {
    busy = false;
    updateCart();
    if (searchDeferred && canEdit()) searchCatalog();
  }
}

catalogQuery.addEventListener("input", () => {
  clearSearchResults();
  if (catalogQuery.value.trim()) searchTimer = window.setTimeout(searchCatalog, 250);
});
catalogForm.addEventListener("submit", event => {
  event.preventDefault();
  searchCatalog();
});
purchaseForm.addEventListener("submit", completePurchase);
restartButton.addEventListener("click", startSession);

const milkIcon = ["milk", /молоч|молок|кефир|йогурт|сметан|творог|сливк/, "M8 3h7v4l3 4v10H6V11l2-4z M8 7h7 M6 13h12m-12 4h12"];
const iconShapes = [
  ["cheese", /сыр(?:а|ы|ом|ный)?(?![а-я])|моцарелл|пармезан/, "M3 11 15 5l6 5-18 2v7h18v-9 M7 15h1m6 1h1m2-3h1"],
  ["coffee", /кофе|чай|какао/, "M4 9h12v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5z M16 10h2a3 3 0 0 1 0 6h-2 M7 6l1-2m4 2 1-2"],
  ["egg", /яйц|яич/, "M19 15c0 4-3 6-7 6s-7-2-7-6S9 3 12 3s7 8 7 12Z"],
  ["meat", /мяс|фарш|куриц|говя|свин|индейк|колбас|котлет|птиц/, "M4 12c-1-5 4-9 10-8 7 1 9 6 6 10-2 2-4 2-5 4-4 5-10 2-11-2z M8 10c0-3 5-4 7-2s0 4-3 4-4 0-4-2Z"],
  ["bread", /хлеб|выпеч|батон|булоч|круассан|пекар/, "M5 11c-4-3 0-7 4-6 2-2 5-2 7 0 5 0 7 4 3 7v7H5z M8 9l2-2m2 3 2-2"],
  ["vegetable", /овощ|морков|(?:^|[^а-я])(?:огур|томат)|карто|капуст|помидор|кабач/, "M5 20c-1-1 5-13 9-13 3 0 5 3 3 5L5 20Z M15 7l1-4m1 5 4-3 M10 12l2 2"],
  ["fruit", /фрукт|яблок|банан|груш|ягод|апельсин|мандарин/, "M12 8c-5-4-10 0-8 6 1 4 4 8 8 5 4 3 7-1 8-5 2-6-3-10-8-6Z M12 8c0-4 2-5 5-5-1 3-3 4-5 5Z"],
  milkIcon,
  ["drink", /напит|сок|вода|газиров|лимонад/, "M5 7h14l-2 14H7z M12 14l3-10h4 M6 11h12"],
  ["grocery", /бакале|(?:^|[^а-я])(?:круп[аы]?(?![а-я])|рис)|греч|макарон|мука|спагетти|овсян/, "M6 4h12l-1 4 2 11-2 2H7l-2-2L7 8z M7 8h10 M10 15l4-3m-3 6 4-3"],
];
const neutralIcon = ["other", null, "m3 8 9-5 9 5-9 5-9-5Zm0 0v9l9 5 9-5V8m-9 5v9"];

function selectIconShape(product) {
  const petFood = /(?:^|[^а-я])корма?(?![а-я])/i;
  if (petFood.test(product.category) || petFood.test(product.sku_name)) return neutralIcon;

  const match = text => iconShapes.find(([, pattern]) => pattern.test(text.toLowerCase().replaceAll("ё", "е")));
  const dairy = /(?:^|[^а-я])(?:(?:био)?йогурты?|сырок|сырки|сырков|творог|творожок)(?![а-я])/i;
  const category = match(product.category);
  if (dairy.test(product.category)) return milkIcon;
  if ((!category || category === milkIcon) && dairy.test(product.sku_name)) {
    // У сыра и выпечки молочный продукт в названии может обозначать вкус.
    const beforeDairy = match(product.sku_name.split(dairy)[0]);
    if (!["cheese", "bread"].includes(beforeDairy?.[0])) return milkIcon;
  }
  return match(product.sku_name) || category || neutralIcon;
}

function productIcon(product) {
  const [name, , shape] = selectIconShape(product);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "product-icon");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.dataset.icon = name;
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", shape);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.6");
  path.setAttribute("stroke-linejoin", "round");
  path.setAttribute("stroke-linecap", "round");
  svg.append(path);
  return svg;
}

const player = document.querySelector("#player");
const previousVisit = document.querySelector("#previous-visit");
const nextVisit = document.querySelector("#next-visit");
const comparison = document.querySelector("#comparison");
const scenarioStatus = document.querySelector("#scenario-status");
let playing = null;

function resetScenarioView() {
  playing = null;
  player.hidden = comparison.hidden = true;
  showStatus(scenarioStatus, "");
}

async function scenario(action) {
  if (busy || pendingPurchase || !confirmCartReset()) return;
  busy = true;
  updateCart();
  clearSearch();
  showStatus(scenarioStatus, "Загружаем сценарий…");
  try {
    await action();
    needsNewSession = false;
    showStatus(purchaseStatus, "");
    if (panel.open) panel.close();
  } catch (error) {
    const message = error.message && !(error instanceof TypeError) ? error.message : "Сервер недоступен.";
    showStatus(scenarioStatus, `Не удалось запустить сценарий. ${message} Попробуйте ещё раз.`, "error");
    if (panel.open) showStatus(statusMessage, scenarioStatus.textContent, "error");
  } finally {
    busy = false;
    updateCart();
  }
}

async function profileStep(profile, position) {
  const visit = profile.visits[position];
  const body = { persona_id: profile.persona_id, visit_index: visit.visit_index };
  const result = await requestJson("/api/session/init", { body });
  validateSession(result.data);
  if (result.data.visit_number !== visit.visit_index) throw new Error("Сервер вернул другой визит.");
  return result;
}

function draftDifference(before, after, explainInterval = false) {
  const old = new Map(before.map(item => [item.sku, item]));
  const next = new Map(after.map(item => [item.sku, item]));
  const added = after.filter(item => !old.has(item.sku));
  const removed = before.filter(item => !next.has(item.sku));
  const changed = after.filter(item => old.has(item.sku) && old.get(item.sku).recommended_qty !== item.recommended_qty);
  const parts = [];
  if (added.length) parts.push("Появилось: " + added.map(productLabel).join(", "));
  if (removed.length) parts.push("Больше нет: " + removed.map(productLabel).join(", "));
  if (changed.length) parts.push("Другое количество: " + changed.map(item =>
    `${productLabel(item)} (${old.get(item.sku).recommended_qty} → ${item.recommended_qty})`).join(", "));
  if (parts.length) return parts.join(". ") + ".";
  const hint = explainInterval ?
    " При разных интервалах модель time_decay может предложить те же товары. Попробуйте «Одна база, разные добавки»." : "";
  return "Состав и количество совпали." + hint;
}

async function regularProfile() {
  const { data } = await requestJson("/api/personas");
  const profiles = validatePersonas(data).filter(profile => profile.visits.length >= 2);
  if (!profiles.length) throw new Error("Нет профиля с двумя визитами.");
  return profiles.find(profile => /регуляр|недел/i.test(profile.title)) || profiles[0];
}

async function showProfile(profile, position) {
  let previous = null;
  if (position > 0) {
    const adjacent = playing?.profile.persona_id === profile.persona_id && playing.position === position - 1;
    previous = adjacent ? session : (await profileStep(profile, position - 1)).data;
  }
  const { data, headers } = await profileStep(profile, position);
  resetScenarioView();
  acceptSession(data, headers);
  playing = { profile, position };
  player.hidden = false;
  document.querySelector("#player-title").textContent = profile.title;
  const gap = data.history_summary.at(-1)?.days_passed;
  document.querySelector("#player-gap").textContent = gap === undefined ? "Первый визит профиля." :
    `С предыдущего визита прошло ${dayFormat.format(gap)} дн.`;
  document.querySelector("#player-delta").textContent = previous ? draftDifference(previous.draft, data.draft) :
    "У этого визита ещё нет предыдущего черновика для сравнения.";
  showStatus(sessionStatus, `Визит из истории профиля · шаг ${position + 1} из ${profile.visits.length}`, "success");
}

function launchProfile(profile, position) {
  return scenario(() => showProfile(profile, position));
}

function comparisonCard(label, products, result, days) {
  const card = element("article", "variant");
  card.append(element("h3", "", label),
    element("p", "section-hint", `Покупка: ${products.map(productLabel).join(", ")} · Интервал: ${days} дн.`),
    element("p", "section-hint", `Черновик на ${dateLabel(result.current_virtual_date)}`));
  const rows = element("ul", "");
  for (const item of result.draft) {
    const row = element("li", "");
    row.dataset.sku = item.sku;
    row.append(productIcon(item), element("span", "", `${productLabel(item)}, ${item.recommended_qty} шт.`));
    rows.append(row);
  }
  card.append(rows.childElementCount ? rows : element("p", "empty-state", "Черновик пуст."));
  return card;
}

async function compareVisits(byDays) {
  const profile = await regularProfile();
  // Для сравнения интервалов нужна хотя бы одна покупка до общей базы.
  const position = byDays ? 1 : 0;
  const first = (await profileStep(profile, position)).data;
  const second = (await profileStep(profile, position)).data;
  const pool = [...first.draft, ...first.explore];
  const minimum = byDays ? 2 : 3;
  if (pool.length < minimum) throw new Error("Для сравнения в выдаче недостаточно разных товаров.");
  const baskets = [pool.slice(0, 2), byDays ? pool.slice(0, 2) : [pool[0], pool[2]]];
  const days = [byDays ? 1 : 7, 7];
  const results = [];
  for (const [i, start] of [first, second].entries()) {
    const body = {
      playground_session_id: start.playground_session_id, expected_visit_number: start.visit_number,
      items: baskets[i].map(({ sku }) => ({ sku, qty: 1 })), days_passed: days[i],
    };
    const result = await requestJson("/api/session/purchase", { body });
    validateSession(result.data);
    if (result.data.playground_session_id !== start.playground_session_id ||
        result.data.visit_number !== start.visit_number + 1) throw new Error("Получен другой визит.");
    results.push(result);
  }
  const names = byDays ? ["Через 1 день", "Через 7 дней"] :
    baskets.map(items => `Добавка: ${productLabel(items[1])}`);
  const grid = element("div", "comparison-grid");
  results.forEach(({ data }, i) => grid.append(comparisonCard(names[i], baskets[i], data, days[i])));
  const explainInterval = byDays && results.every(({ data }) => data.model_telemetry.model_version === "time_decay");
  const difference = draftDifference(results[0].data.draft, results[1].data.draft, explainInterval);
  resetScenarioView();
  comparison.replaceChildren(element("h3", "", byDays ? "Одна покупка, два интервала" : "Один интервал, две покупки"),
    element("p", "section-hint", `${profile.title} · Общая исходная дата: ${dateLabel(first.current_virtual_date)}`),
    grid, element("p", "inline-status", difference));
  comparison.hidden = false;
  acceptSession(results[1].data, results[1].headers);
  showStatus(sessionStatus, `Открыт второй вариант: ${names[1]}.`, "success");
}

document.querySelector("#preset-new").addEventListener("click", startSession);
document.querySelector("#preset-regular").addEventListener("click", () => scenario(async () => showProfile(await regularProfile(), 1)));
document.querySelector("#preset-days").addEventListener("click", () => scenario(() => compareVisits(true)));
document.querySelector("#preset-items").addEventListener("click", () => scenario(() => compareVisits(false)));
previousVisit.addEventListener("click", () => launchProfile(playing.profile, playing.position - 1));
nextVisit.addEventListener("click", () => launchProfile(playing.profile, playing.position + 1));
startSession();
