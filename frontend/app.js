"use strict";

const panel = document.querySelector("#personas-panel");
const openButton = document.querySelector("#open-personas");
const closeButton = document.querySelector("#close-personas");
const retryButton = document.querySelector("#retry-personas");
const statusMessage = document.querySelector("#personas-status");
const profilesList = document.querySelector("#personas-list");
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
          visitIds.has(visit.visit_index) || typeof visit.timestamp !== "string" ||
          !/^\d{4}-\d{2}-\d{2}T/.test(visit.timestamp) || !Number.isFinite(Date.parse(visit.timestamp)) ||
          !Number.isSafeInteger(visit.days_since_prev) || visit.days_since_prev < 0 ||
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
  const date = element("time", "", visit.timestamp.slice(0, 10).split("-").reverse().join("."));
  date.dateTime = visit.timestamp;
  heading.append(element("strong", "", `Визит ${visit.visit_index}`), date);
  const gap = visit.days_since_prev === 0 ? "Начало истории" : `Дней с прошлого визита: ${visit.days_since_prev}`;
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
    summary.append(element("span", "profile-number", String(index + 1).padStart(2, "0")), heading);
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
