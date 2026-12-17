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

function renderVisit(visit) {
  const row = element("li", "visit");
  const heading = element("div", "visit-heading");
  const date = element("time", "", dateLabel(visit.timestamp));
  date.dateTime = visit.timestamp;
  heading.append(element("strong", "", `Визит ${visit.visit_index}`), date);
  const gap = visit.days_since_prev === 0 ? "Начало истории" : `Дней с прошлого визита: ${dayFormat.format(visit.days_since_prev)}`;
  row.append(heading, element("p", "visit-gap", gap));
  const items = element("ul", "visit-items");
  for (const item of visit.items) {
    items.append(element("li", "", `SKU ${item.sku} · ${item.qty} шт.`));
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
    const visits = [...profile.visits].sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp) || a.visit_index - b.visit_index);
    if (visits.length) {
      const history = element("ol", "visits");
      history.append(...visits.map(renderVisit));
      card.append(history);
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
  const controls = [...panel.querySelectorAll("button:not(:disabled), summary")]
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
  ["popular", "Популярное"], ["model_score", "Рекомендация"],
]);
const percentFormat = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });
let session = null;
let cart = new Map();
let busy = false;
let pendingPurchase = null;
let needsNewSession = false;
let searchRequest = null;
let searchTimer = null;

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

function renderProduct(product, inCart) {
  const card = element("article", inCart ? "product-row" : "explore-card");
  card.dataset.block = inCart ? "draft" : "explore";
  card.dataset.sku = product.sku;
  const info = element("div", "product-info");
  info.append(element("span", "category", product.category), element("h3", "", product.sku_name));
  if (product.reason_tag) {
    const label = reasonLabels.get(product.reason_tag) || "Рекомендация";
    info.append(element("span", "reason-badge", label), element("p", "reason-text", product.reason_text));
  }
  card.append(info);
  if (!inCart) {
    const add = actionButton("+", "add-button", `Добавить ${product.sku_name}`, () => addProduct(product, 1, true));
    add.disabled = !canEdit();
    card.append(add);
    return card;
  }
  const actions = element("div", "product-actions");
  const quantity = element("div", "quantity");
  const minus = actionButton("−", "", `Уменьшить количество: ${product.sku_name}`, () => changeQuantity(product.sku, -1));
  const plus = actionButton("+", "", `Увеличить количество: ${product.sku_name}`, () => changeQuantity(product.sku, 1));
  const remove = actionButton("Убрать", "remove-button", `Убрать ${product.sku_name}`, () => {
    if (!canEdit()) return;
    cart.delete(product.sku);
    updateCart();
    draftItems.querySelector(".quantity button:not(:disabled)")?.focus({ preventScroll: true });
    cartMessage.textContent = `Удалено: ${product.sku_name}.`;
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

function updateCart() {
  draftCount.textContent = `${cart.size} поз.`;
  const recommendations = session?.explore.filter(item => !cart.has(item.sku)) || [];
  if (!session) {
    draftItems.replaceChildren(element("p", "empty-state", "Черновик появится после запуска сессии."));
    exploreItems.replaceChildren();
  } else {
    draftItems.replaceChildren(...(cart.size ? Array.from(cart.values(), item => renderProduct(item, true)) :
      [element("p", "empty-state", "Черновик пуст. Найдите товар в каталоге или добавьте его из рекомендаций.")]));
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

function addProduct(product, amount, fromExplore = false) {
  if (!canEdit()) return false;
  const previous = cart.get(product.sku);
  const qty = (previous?.qty || 0) + amount;
  if (!positiveInteger(qty)) {
    cartMessage.textContent = "Слишком большое количество товара.";
    return false;
  }
  const recommendation = session.explore.find(item => item.sku === product.sku);
  cart.set(product.sku, { ...(previous || recommendation || product), qty });
  updateCart();
  if (fromExplore) draftItems.querySelector(`[data-sku="${product.sku}"] [data-quantity-change="1"]`)?.focus();
  cartMessage.textContent = `Добавлено: ${product.sku_name}, ${amount} шт.`;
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
  cartMessage.textContent = `${product.sku_name}: ${qty} шт.`;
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
    ["Покрытие прошлой покупки", session.history_summary.length ? percentFormat.format(info.last_visit_hit_rate) : "—"],
  ];
  modelTelemetry.replaceChildren(...measurements.map(([title, value]) => {
    const entry = element("div", "telemetry-row");
    entry.append(element("dt", "", title), element("dd", "", value));
    return entry;
  }));
}

function acceptSession(data, headers) {
  session = data;
  cart = new Map(session.draft.map(product => [product.sku, { ...product, qty: product.recommended_qty }]));
  renderSessionDetails(headers);
}

function clearSearch() {
  window.clearTimeout(searchTimer);
  searchRequest?.abort();
  searchRequest = null;
  catalogQuery.value = "";
  searchQuantity.value = "1";
  searchResults.replaceChildren();
  showStatus(catalogStatus, "");
}

async function startSession() {
  if (busy) return;
  busy = true;
  needsNewSession = false;
  pendingPurchase = null;
  updateCart();
  clearSearch();
  showStatus(sessionStatus, "Открываем сессию…");
  showStatus(purchaseStatus, "");
  try {
    const { data, headers } = await requestJson("/api/session/init", { body: {} });
    acceptSession(validateSession(data), headers);
    showStatus(sessionStatus, "Сессия открыта.", "success");
  } catch (error) {
    needsNewSession = true;
    showStatus(sessionStatus, error.status === 404 ? "Для покупки запустите сервер третьего спринта." :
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
    info.append(element("h3", "", product.sku_name), element("p", "category", product.category));
    const add = actionButton("+", "add-button", `Добавить ${product.sku_name} из каталога`, () => {
      if (!searchQuantity.reportValidity()) return;
      if (!positiveInteger(searchQuantity.valueAsNumber)) {
        showStatus(catalogStatus, "Введите целое положительное количество.", "error");
        return;
      }
      if (addProduct(product, searchQuantity.valueAsNumber)) {
        showStatus(catalogStatus, `В корзине: ${product.sku_name}, ${cart.get(product.sku).qty} шт.`, "success");
      } else {
        showStatus(catalogStatus, "Количество товара слишком большое.", "error");
      }
    });
    add.disabled = !canEdit();
    row.append(info, add);
    return row;
  }));
}

async function searchCatalog() {
  window.clearTimeout(searchTimer);
  searchRequest?.abort();
  searchRequest = null;
  searchResults.replaceChildren();
  const query = catalogQuery.value.trim();
  if (!canEdit() || !query) {
    showStatus(catalogStatus, "");
    return;
  }
  const request = new AbortController();
  searchRequest = request;
  const timeout = window.setTimeout(() => request.abort(), 12000);
  showStatus(catalogStatus, "Ищем товары…");
  try {
    const params = new URLSearchParams({ q: query, limit: "20" });
    const { data } = await requestJson(`/api/catalog/search?${params}`, { signal: request.signal });
    if (request !== searchRequest || !canEdit()) return;
    if (!Array.isArray(data) || !data.every(validProduct)) throw new Error("Некорректный ответ поиска.");
    renderSearch(data);
    showStatus(catalogStatus, data.length ? `Найдено позиций: ${data.length}` : "Ничего не нашли. Попробуйте другое название.");
  } catch (error) {
    if (request === searchRequest && canEdit()) showStatus(catalogStatus, "Поиск недоступен. Попробуйте ещё раз.", "error");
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
  }
}

catalogQuery.addEventListener("input", () => {
  window.clearTimeout(searchTimer);
  searchRequest?.abort();
  searchRequest = null;
  searchResults.replaceChildren();
  showStatus(catalogStatus, "");
  if (catalogQuery.value.trim()) searchTimer = window.setTimeout(searchCatalog, 250);
});
catalogForm.addEventListener("submit", event => {
  event.preventDefault();
  searchCatalog();
});
purchaseForm.addEventListener("submit", completePurchase);
restartButton.addEventListener("click", startSession);
startSession();
