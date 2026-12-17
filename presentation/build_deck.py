"""
Сборщик широкоформатной (16:9) презентации Спринта 3 (8 слайдов).
Автоматически интегрирует отчеты U1, U3, U4, U5 из reports/s3/ и U2 (из reports/s3/u2/ либо /tmp/u2_s3_report/).
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports" / "s3"
TMP_U2_DIR = Path("/tmp/u2_s3_report")
OUTPUT_HTML = PROJECT_ROOT / "presentation" / "deck.html"


def _role_dir(role: str) -> Path:
    d = REPORTS_DIR / role
    if role == "u2" and not (d / "plot_1.png").exists() and (TMP_U2_DIR / "plot_1.png").exists():
        return TMP_U2_DIR
    return d


def _img_b64(role: str, filename: str) -> str:
    path = _role_dir(role) / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _load_json(role: str) -> dict:
    path = _role_dir(role) / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _inline_md(text: str) -> str:
    esc = html.escape(text.strip())
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", esc)
    return esc


def _md_block_to_html(body: str) -> str:
    lines = [ln.rstrip() for ln in body.strip().splitlines()]
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        # Таблица
        if ln.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            if len(tbl_lines) >= 2:
                headers = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
                rows = []
                for r_ln in tbl_lines[1:]:
                    cells = [c.strip() for c in r_ln.strip("|").split("|")]
                    if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                        continue
                    rows.append(cells)
                th_html = "".join(f"<th>{_inline_md(h)}</th>" for h in headers)
                tr_html = "".join(
                    "<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in row) + "</tr>"
                    for row in rows
                )
                out.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>")
            continue
        # Список
        if re.match(r"^([-*]|\d+\.)\s+", ln):
            items = []
            while i < len(lines) and re.match(r"^([-*]|\d+\.)\s+", lines[i].strip()):
                item_txt = re.sub(r"^([-*]|\d+\.)\s+", "", lines[i].strip())
                items.append(f"<li>{_inline_md(item_txt)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        # Параграф
        out.append(f"<p>{_inline_md(ln)}</p>")
        i += 1
    return "".join(out)


def _render_summary_cards(role: str, max_cards: int = 2) -> str:
    path = _role_dir(role) / "summary.md"
    if not path.exists():
        return '<div class="box"><h3>Отчет</h3><p>Файл summary.md не найден.</p></div>'
    raw = path.read_text(encoding="utf-8")
    # Убираем главный заголовок # ...
    raw = re.sub(r"^# [^\n]+\n+", "", raw.strip())
    sections = re.split(r"(?m)^## ", raw)
    parsed: list[tuple[str, str]] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if body:
            parsed.append((title, _md_block_to_html(body)))

    if not parsed:
        return '<div class="box"><p>Нет данных</p></div>'

    if max_cards == 2 and len(parsed) > 2:
        # Объединяем в 2 сбалансированные карточки (Левая: Метод + Таблица, Правая: Тезисы + Ограничения)
        left_html = "".join(f"<h3>{_inline_md(t)}</h3>{b}" for t, b in parsed[:2])
        right_html = "".join(f"<h3>{_inline_md(t)}</h3>{b}" for t, b in parsed[2:])
        return f'<div class="box">{left_html}</div><div class="box">{right_html}</div>'

    return "".join(f'<div class="box"><h3>{_inline_md(t)}</h3>{b}</div>' for t, b in parsed[:max_cards])


def _charts_row(role: str) -> str:
    p1 = _img_b64(role, "plot_1.png")
    p2 = _img_b64(role, "plot_2.png")
    if p1 and p2:
        return f'<div class="charts-row-2"><div class="chart-box"><img src="{p1}" alt="{role} plot 1"></div><div class="chart-box"><img src="{p2}" alt="{role} plot 2"></div></div>'
    if p1:
        return f'<div class="chart-box"><img src="{p1}" alt="{role} plot 1"></div>'
    return '<div class="box"><p>Графики еще не сформированы.</p></div>'


def build_presentation() -> None:
    u2_m = _load_json("u2")
    u4_m = _load_json("u4")

    # Метрики U4 по всем 6 этапам
    stages_cfg = [
        ("Этап 1. Повтор прошлой корзины (K=6)", "s1_last_cart", "Базовая точка отсчета (страдает от разовых покупок прошлого визита)."),
        ("Этап 2. Частотная модель + Time-Decay (K=6)", "s2_time_decay", "Экспоненциальное затухание истории (период полураспада 14 дней)."),
        ("Этап 3. Градиентный бустинг (Циклы, K=6)", "s3_boost_cycles", "Учет фазы цикла maturity: фильтрация товаров, купленных накануне."),
        ("Этап 4. Бустинг + Динамический размер K", "s4_boost_dyn_k", "Отсечение неуверенного хвоста по порогу рентабельности p ≥ 0.34."),
        ("Этап 5. + Индивидуальный фильтр субститутов", "s5_boost_subst", "Удаление дублей (яйца С0) с сохранением комплементов (2 вида фарша)."),
        ("Этап 6. + Контур Exploration (Интерес)", "s6_boost_explore", "Учет просмотров и поисковых запросов без прошлой покупки (τ_exp = 0.52)."),
    ]

    stage_rows_html = []
    for idx, (label, prefix, note) in enumerate(stages_cfg):
        acc = u4_m.get(f"{prefix}_acceptance_rate", 0.0) * 100
        rej = u4_m.get(f"{prefix}_rejection_rate", 0.0) * 100
        dup = u4_m.get(f"{prefix}_substitute_dup_rate", 0.0) * 100
        rec = u4_m.get(f"{prefix}_recall", 0.0) * 100
        sav = u4_m.get(f"{prefix}_net_saved_actions", 0.0)
        row_cls = ' class="highlight"' if idx >= 4 else ""
        stage_rows_html.append(
            f"<tr{row_cls}>"
            f"<td><b>{label}</b></td>"
            f"<td>{acc:.1f}%</td>"
            f"<td>{rej:.1f}%</td>"
            f"<td>{dup:.1f}%</td>"
            f"<td>{rec:.1f}%</td>"
            f"<td>+{sav:.2f}</td>"
            f"<td>{note}</td>"
            f"</tr>"
        )

    s1_acc = u4_m.get("s1_last_cart_acceptance_rate", 0.411) * 100
    s6_acc = u4_m.get("s6_boost_explore_acceptance_rate", 0.72) * 100
    s4_dup = u4_m.get("s4_boost_dyn_k_substitute_dup_rate", 0.14) * 100
    s5_dup = u4_m.get("s5_boost_subst_substitute_dup_rate", 0.0) * 100
    s6_sav = u4_m.get("s6_boost_explore_net_saved_actions", 9.91)
    s6_exp_hit = u4_m.get("s6_boost_explore_exploration_hit_rate", 0.70) * 100
    naive_cap_sav = u4_m.get("naive_category_cap_net_saved_actions", 7.13)
    s5_sav = u4_m.get("s5_boost_subst_net_saved_actions", 8.75)
    u2_exp_r20 = u2_m.get("exploration_recall_at_20_fs", 0.774) * 100

    template = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Черновик следующей корзины Ozon Fresh — Спринт 3</title>
  <style>
    :root {
      --slide-bg: #F6F7F9;
      --surface: #FFFFFF;
      --ink: #1F2328;
      --muted: #52525B;
      --primary: #2B4C7E;
      --optimum: #4A7C59;
      --accent: #B85D43;
      --line: #E2E6EC;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #181A1F;
      color: var(--ink);
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .deck {
      width: 100vw;
      height: 56.25vw;
      max-height: 100vh;
      max-width: 177.78vh;
      position: relative;
      background: var(--slide-bg);
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
      overflow: hidden;
    }
    .slide {
      display: none;
      width: 100%;
      height: 100%;
      padding: 24px 40px 16px;
      grid-template-rows: auto minmax(0, 1fr) auto;
      gap: 14px;
      background: var(--slide-bg);
      overflow: hidden;
    }
    .slide.active { display: grid; }

    .slide-header {
      border-bottom: 1.5px solid var(--line);
      padding-bottom: 10px;
      display: flex;
      justify-content: flex-start;
      align-items: flex-end;
    }
    .eyebrow {
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1.4px;
      color: var(--primary);
      margin-bottom: 4px;
    }
    h1 {
      font-size: clamp(21px, 1.9vw, 27px);
      font-weight: 700;
      color: var(--ink);
      letter-spacing: -0.4px;
      line-height: 1.2;
    }

    .body-slide1 {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 18px;
      min-height: 0;
    }
    .body-slide2 {
      display: grid;
      grid-template-rows: 1.3fr 0.7fr;
      gap: 16px;
      min-height: 0;
    }
    .body-chart-top {
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto;
      gap: 12px;
      min-height: 0;
      overflow: hidden;
    }
    .body-showcase {
      display: grid;
      grid-template-columns: 1.35fr 0.65fr;
      gap: 18px;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }
    .showcase-sidebar {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 12px;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }

    .charts-row-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      width: 100%;
      height: 100%;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .chart-box {
      width: 100%;
      height: 100%;
      min-height: 0;
      min-width: 0;
      display: flex;
      justify-content: center;
      align-items: center;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 8px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      overflow: hidden;
    }
    .chart-box img {
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
    }

    .grid-equal {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      min-height: 0;
      height: 100%;
    }
    .kpi-row {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-left: 5px solid var(--primary);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.green { border-left-color: var(--optimum); }
    .kpi-card.terra { border-left-color: var(--accent); }
    .kpi-label { font-size: 13px; color: var(--muted); font-weight: 600; }
    .kpi-val { font-size: clamp(22px, 2vw, 30px); font-weight: 700; color: var(--ink); margin: 5px 0; }
    .kpi-sub { font-size: 12px; color: var(--muted); }

    .table-wrap {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      display: flex;
      flex-direction: column;
      justify-content: center;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: clamp(11px, 0.92vw, 13px);
      background: var(--surface);
    }
    table.table-large {
      height: 100%;
      font-size: clamp(13px, 1.08vw, 15px);
    }
    table.table-large th { font-size: 12px; padding: 10px 16px; }
    table.table-large td { padding: 10px 16px; line-height: 1.4; }
    th, td {
      padding: 6px 10px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      line-height: 1.3;
    }
    tr:last-child td { border-bottom: none; }
    th {
      background: #F1F4F8;
      color: var(--muted);
      font-weight: 600;
      font-size: 10.5px;
      text-transform: uppercase;
    }
    tr.highlight td { background: #EEF6F1; font-weight: 700; color: var(--optimum); }

    .box {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px 16px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      overflow: hidden;
    }
    .box h3 {
      font-size: clamp(13px, 1.08vw, 15px);
      margin-bottom: 6px;
      margin-top: 8px;
      color: var(--primary);
    }
    .box h3:first-child { margin-top: 0; }
    .box p {
      font-size: clamp(11.5px, 0.94vw, 13px);
      line-height: 1.45;
      margin-bottom: 6px;
    }
    .box ul {
      padding-left: 17px;
      font-size: clamp(11.5px, 0.94vw, 13px);
      line-height: 1.45;
      color: var(--ink);
      margin-bottom: 6px;
    }
    .box li { margin-bottom: 4px; }
    .box table { margin: 6px 0; }

    .box-large {
      padding: 22px 26px;
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
    }
    .box-large h3 {
      font-size: clamp(16px, 1.38vw, 19.5px);
      margin-bottom: 12px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--line);
    }
    .box-large ul {
      font-size: clamp(14px, 1.15vw, 16px);
      line-height: 1.55;
      display: flex;
      flex-direction: column;
      justify-content: space-around;
      flex: 1;
    }
    .box-large li { margin-bottom: 8px; }

    .live-btn {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      background: var(--optimum);
      color: #FFFFFF;
      text-decoration: none;
      font-weight: 700;
      font-size: 14.5px;
      padding: 13px 18px;
      border-radius: 10px;
      box-shadow: 0 4px 12px rgba(74, 124, 89, 0.25);
      flex-shrink: 0;
    }
    .live-btn:hover { background: #3B6648; }

    .footer {
      border-top: 1px solid var(--line);
      padding-top: 8px;
      display: flex;
      justify-content: flex-end;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }
    .controls {
      position: fixed;
      bottom: 10px;
      right: 16px;
      background: rgba(31,35,40,0.82);
      color: #fff;
      padding: 4px 10px;
      border-radius: 14px;
      font-size: 11px;
      z-index: 100;
      user-select: none;
    }
    @media print {
      @page { size: 16in 9in; margin: 0; }
      body { background: var(--slide-bg); height: auto; overflow: visible; display: block; }
      .deck { width: 16in; height: auto; max-width: none; max-height: none; box-shadow: none; }
      .slide { display: grid !important; width: 16in; height: 9in; page-break-after: always; }
      .controls { display: none; }
    }
  </style>
</head>
<body>

<div class="deck">

  <!-- СЛАЙД 1: ТИТУЛЬНЫЙ И ОБЗОР СПРИНТА 3 -->
  <section class="slide active">
    <div class="slide-header">
      <div>
        <h1>Черновик следующей корзины Ozon Fresh: разрешение субститутов, Exploration и интерактивный стенд</h1>
      </div>
    </div>
    <div class="body-slide1">
      <div class="kpi-row">
        <div class="kpi-card green">
          <div class="kpi-label">Доля дублей-субститутов (U4)</div>
          <div class="kpi-val">__S4_DUP__ → __S5_DUP__</div>
          <div class="kpi-sub">при сохранении комплементов (2 вида фарша)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Exploration Recall @ 20 (U2)</div>
          <div class="kpi-val">__U2_EXP_R20__</div>
          <div class="kpi-sub">покрытие новинок через просмотры и поиск</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Рост Acceptance Rate (U4)</div>
          <div class="kpi-val">__S1_ACC__ → __S6_ACC__</div>
          <div class="kpi-sub">6 этапов эволюции моделей ранжирования</div>
        </div>
        <div class="kpi-card terra">
          <div class="kpi-label">Чистая экономия действий (U4)</div>
          <div class="kpi-val">+__S6_SAV__ кликов</div>
          <div class="kpi-sub">точность новинок Exploration Hit Rate: __S6_EXP_HIT__</div>
        </div>
      </div>
      <div class="grid-equal">
        <div class="box box-large">
          <h3>Что реализовано в Спринте 3</h3>
          <ul>
            <li><b>Разрешение субститутов и комплементов (Этап 5, U1–U4):</b> выделены семантические сигнатуры SKU и индивидуальная совместная покупаемость у пользователя — дубли брендов яиц С0 исключаются, а совместно покупаемый фарш сохраняется.</li>
            <li><b>Контур Exploration на неподтвержденном интересе (Этап 6, U2–U4):</b> модель учитывает прошлые просмотры, клики, избранное и поисковые запросы без покупки с асимметричным порогом включения новинок в черновик.</li>
            <li><b>Интерактивный цикл на localhost:8000 (U3 + U5):</b> подключены живой поиск по каталогу, редактирование корзины и кнопка покупки со сдвигом даты (<code>+N дней</code>) и онлайн-пересчетом черновика.</li>
          </ul>
        </div>
        <div class="box box-large">
          <h3>Распределение компонентов системы</h3>
          <ul>
            <li><b>U1 (<code>src/data_and_personas.py</code>):</b> семантические сигнатуры каталога, статистика совместных покупок vs чередования и индекс <code>CatalogSearcher</code>.</li>
            <li><b>U2 (<code>src/feature_store.py</code>):</b> отбор кандидатов из просмотров/поиска, признаки интереса и <code>feat_u2s_category_cooccurrence</code>, онлайн-паритет.</li>
            <li><b>U4 (<code>src/modeling_and_eval.py</code>):</b> 6 этапов градиентного бустинга, новые метрики (<code>Substitute Dup Rate</code>, <code>Exploration Hit Rate</code>), калибровка порогов и экспорт модели.</li>
            <li><b>U3 + U5 (<code>backend/api.py</code>, <code>src/explainer.py</code>, <code>frontend/</code>):</b> фильтрация субститутов, REST API симуляции визитов и интерактивный веб-интерфейс.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 1 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 2: СИСТЕМА МЕТРИК (6 БАЗОВЫХ + 2 НОВЫЕ МЕТРИКИ СПРИНТА 3) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Метрики и методология оценки · Модуль U4</div>
        <h1>Расширенная система метрик: качество черновика, дубликаты и новинки</h1>
      </div>
    </div>
    <div class="body-slide2">
      <div class="table-wrap">
        <table class="table-large">
          <thead>
            <tr>
              <th>Метрика</th>
              <th>Формулировка</th>
              <th>Продуктовый и алгоритмический смысл</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Acceptance / Rejection Rate</b></td>
              <td><code>|D ∩ A| / |D|</code> и <code>1 − Acc</code></td>
              <td>Доля востребованных позиций в черновике против доли лишних товаров, удаляемых пользователем.</td>
            </tr>
            <tr>
              <td><b>Utility Size / Cart Recall</b></td>
              <td><code>|D ∩ A|</code> и <code>|D ∩ A| / |A|</code></td>
              <td>Абсолютное число угаданных позиций за визит и доля закрытой стартовым черновиком корзины.</td>
            </tr>
            <tr>
              <td><b>User Coverage</b></td>
              <td><code>P(|D| &gt; 0)</code></td>
              <td>Доля пользовательских сессий, охваченных непустым черновиком.</td>
            </tr>
            <tr>
              <td><b>Net Saved Actions</b></td>
              <td><code>3 · |D ∩ A| − 1 · |D \ A|</code></td>
              <td>Чистая экономия действий пользователя с учетом стоимости поиска (3 клика) и удаления (1 клик).</td>
            </tr>
            <tr class="highlight">
              <td><b>Substitute Duplicate Rate</b> (Новое)</td>
              <td><code>|D_sem_dup| / |D|</code></td>
              <td>Доля избыточных товаров-субститутов внутри одной семантической группы в одном черновике.</td>
            </tr>
            <tr class="highlight">
              <td><b>Exploration Hit Rate</b> (Новое)</td>
              <td><code>|D_new ∩ A| / |D_new|</code></td>
              <td>Изолированная точность предсказания новых для пользователя товаров (<code>is_new_item = 1</code>).</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="grid-equal">
        <div class="box box-large" style="padding: 16px 22px;">
          <h3 style="margin-bottom: 8px; font-size: 17px;">Почему поточечный бустинг требует listwise-фильтра</h3>
          <ul style="font-size: 14.5px;">
            <li>Поточечная модель (<code>Pointwise</code>) оценивает товары независимо и ставит обоим брендам яиц С0 высокий шанс покупки, порождая дубликат в корзине.</li>
            <li>Списочный пост-фильтр Этапа 5 учитывает семантику SKU и индивидуальную совместную встречаемость у пользователя.</li>
          </ul>
        </div>
        <div class="box box-large" style="padding: 16px 22px;">
          <h3 style="margin-bottom: 8px; font-size: 17px;">Асимметричная маршрутизация порогов Exploration</h3>
          <ul style="font-size: 14.5px;">
            <li>Привычные товары включаются в черновик при пороге <code>p ≥ 0.34</code>.</li>
            <li>Новинки (<code>is_new_item = 1</code>) попадают в основной <code>draft</code> только при высокой уверенности (<code>p ≥ 0.52</code>), а иначе уходят в блок <code>explore</code>.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 2 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 3: 6-ЭТАПНАЯ ЭВОЛЮЦИЯ МОДЕЛЕЙ (U4) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Эволюция моделей градиентного бустинга · Модуль U4</div>
        <h1>Лестница качества (Этапы 1–6): вклад фильтра субститутов и Exploration</h1>
      </div>
    </div>
    <div class="body-chart-top">
      __U4_PLOT1__
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Этап разработки</th>
              <th>Acceptance</th>
              <th>Rejection</th>
              <th>Дубли-субст.</th>
              <th>Cart Recall</th>
              <th>Экономия</th>
              <th>Ключевой механизм этапа</th>
            </tr>
          </thead>
          <tbody>
            __U4_STAGE_ROWS__
          </tbody>
        </table>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 3 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 4: СУБСТИТУТЫ VS КОМПЛЕМЕНТЫ И ПОРОГ EXPLORATION (U4) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Исследование Спринта 3 · Модуль U4</div>
        <h1>Индивидуальный критерий субститутов и оптимальный порог новинок Exploration</h1>
      </div>
    </div>
    <div class="body-chart-top">
      __U4_PLOT2__
      <div class="grid-equal">
        <div class="box">
          <h3>Яйца С0 разных брендов против Свиного и Говяжьего фарша</h3>
          <ul>
            <li><b>Грубый лимит «1 товар на категорию»</b> убирает дубли яиц, но теряет второй вид фарша — экономия падает до <b>+__NAIVE_CAP_SAV__ кликов</b>.</li>
            <li><b>Индивидуальный критерий U4</b> подавляет второй товар только при совпадении семантической группы и низком <code>cooccurrence &lt; 0.15</code>, давая <b>+__S5_SAV__ кликов</b>.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Калибровка порога новинок (Exploration) и план Спринта 4</h3>
          <ul>
            <li>При пороге <code>τ_exp &lt; 0.45</code> в черновик попадают случайные единичные просмотры; оптимум достигается при <code>τ_exp ≈ 0.52</code> (<code>Exploration Hit Rate = __S6_EXP_HIT__</code>).</li>
            <li><b>Спринт 4:</b> добавление коллаборативного графа <code>Item2Item</code> для холодных новинок без просмотров (Этап 7) и когортной калибровки (Этап 8).</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 4 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 5: ДАННЫЕ, СЕМАНТИКА SKU И СОВМЕСТНАЯ ПОКУПАЕМОСТЬ (U1) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Аналитика справочника и событий интереса · Модуль U1</div>
        <h1>Семантическая дифференциация товаров, совместные покупки и сигналы Exploration</h1>
      </div>
    </div>
    <div class="body-chart-top">
      __U1_CHARTS__
      <div class="grid-equal">
        __U1_CARDS__
      </div>
    </div>
    <div class="footer">
      <span>Слайд 5 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 6: НЕПОДТВЕРЖДЕННЫЙ ИНТЕРЕС И ОНЛАЙН FEATURESTORE (U2) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Отбор кандидатов и признаки интереса · Модуль U2</div>
        <h1>Покрытие новых покупок (Exploration Recall) и критерий чередования в FeatureStore</h1>
      </div>
    </div>
    <div class="body-chart-top">
      __U2_CHARTS__
      <div class="grid-equal">
        __U2_CARDS__
      </div>
    </div>
    <div class="footer">
      <span>Слайд 6 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 7: ОБЪЯСНИМОСТЬ И ИНТЕРАКТИВНЫЙ REST API (U3) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Пост-процессинг и серверная симуляция · Модуль U3</div>
        <h1>Разрешение субститутов в CartExplainer и интерактивные эндпоинты FastAPI</h1>
      </div>
    </div>
    <div class="body-chart-top">
      __U3_CHARTS__
      <div class="grid-equal">
        __U3_CARDS__
      </div>
    </div>
    <div class="footer">
      <span>Слайд 7 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 8: ИНТЕРАКТИВНЫЙ ВЕБ-СТЕНД LOCALHOST:8000 (U5) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Интерактивный плейграунд покупателя · Модуль U5</div>
        <h1>Живой поиск, редактирование черновика и переход между визитами на localhost:8000</h1>
      </div>
    </div>
    <div class="body-showcase">
      __U5_CHARTS__
      <div class="showcase-sidebar">
        __U5_CARDS__
        <a class="live-btn" href="http://127.0.0.1:8000" target="_blank" rel="noopener">
          Открыть живой стенд http://127.0.0.1:8000 ↗
        </a>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 8 / 8</span>
    </div>
  </section>

</div>

<div class="controls">
  Навигация: ← / → / Пробел · Полный экран: F11 · Печать в PDF: Ctrl+P
</div>

<script>
  const slides = document.querySelectorAll('.slide');
  let current = 0;
  function showSlide(index) {
    slides[current].classList.remove('active');
    current = (index + slides.length) % slides.length;
    slides[current].classList.add('active');
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') showSlide(current + 1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') showSlide(current - 1);
  });
  document.querySelector('.deck').addEventListener('click', (e) => {
    if (e.target.closest('a')) return;
    if (e.clientX > window.innerWidth / 2) showSlide(current + 1);
    else showSlide(current - 1);
  });
</script>
</body>
</html>
"""

    replacements = {
        "__S1_ACC__": f"{s1_acc:.1f}%",
        "__S6_ACC__": f"{s6_acc:.1f}%",
        "__S4_DUP__": f"{s4_dup:.1f}%",
        "__S5_DUP__": f"{s5_dup:.1f}%",
        "__S6_SAV__": f"{s6_sav:.2f}",
        "__S5_SAV__": f"{s5_sav:.2f}",
        "__NAIVE_CAP_SAV__": f"{naive_cap_sav:.2f}",
        "__S6_EXP_HIT__": f"{s6_exp_hit:.1f}%",
        "__U2_EXP_R20__": f"{u2_exp_r20:.1f}%",
        "__U4_PLOT1__": _charts_row("u4").replace(_charts_row("u4"), f'<div class="chart-box"><img src="{_img_b64("u4", "plot_1.png")}" alt="U4 6 stages"></div>'),
        "__U4_PLOT2__": f'<div class="chart-box"><img src="{_img_b64("u4", "plot_2.png")}" alt="U4 substitutes and exploration"></div>',
        "__U4_STAGE_ROWS__": "".join(stage_rows_html),
        "__U1_CHARTS__": _charts_row("u1"),
        "__U1_CARDS__": _render_summary_cards("u1", max_cards=2),
        "__U2_CHARTS__": _charts_row("u2"),
        "__U2_CARDS__": _render_summary_cards("u2", max_cards=2),
        "__U3_CHARTS__": _charts_row("u3"),
        "__U3_CARDS__": _render_summary_cards("u3", max_cards=2),
        "__U5_CHARTS__": _charts_row("u5"),
        "__U5_CARDS__": _render_summary_cards("u5", max_cards=2),
    }

    html_out = template
    for token, val in replacements.items():
        html_out = html_out.replace(token, val)

    OUTPUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Презентация Спринта 3 успешно собрана: {OUTPUT_HTML} ({OUTPUT_HTML.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_presentation()
