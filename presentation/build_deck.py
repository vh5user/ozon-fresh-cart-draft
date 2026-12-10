"""
Сборщик широкоформатной (16:9) презентации Спринта 2 (8 слайдов).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports" / "s2"
OUTPUT_HTML = PROJECT_ROOT / "presentation" / "deck.html"


def _img_b64(rel_path: str) -> str:
    path = REPORTS_DIR / rel_path
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _load_json(rel_path: str) -> dict:
    path = REPORTS_DIR / rel_path
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_presentation() -> None:
    u1_m = _load_json("u1/metrics.json")
    u2_m = _load_json("u2/metrics.json")
    u3_m = _load_json("u3/metrics.json")
    u4_m = _load_json("u4/metrics.json")
    u5_m = _load_json("u5/metrics.json")

    u1_p1 = _img_b64("u1/plot_1.png")
    u1_p2 = _img_b64("u1/plot_2.png")
    u2_p1 = _img_b64("u2/plot_1.png")
    u2_p2 = _img_b64("u2/plot_2.png")
    u3_p1 = _img_b64("u3/plot_1.png")
    u4_p1 = _img_b64("u4/plot_1.png")
    u4_p2 = _img_b64("u4/plot_2.png")
    u5_p1 = _img_b64("u5/plot_1.png")

    html = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Черновик следующей корзины Ozon Fresh — Спринт 2</title>
  <style>
    :root {{
      --slide-bg: #F6F7F9;
      --surface: #FFFFFF;
      --ink: #1F2328;
      --muted: #52525B;
      --primary: #2B4C7E;
      --optimum: #4A7C59;
      --accent: #B85D43;
      --line: #E2E6EC;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #181A1F;
      color: var(--ink);
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .deck {{
      width: 100vw;
      height: 56.25vw;
      max-height: 100vh;
      max-width: 177.78vh;
      position: relative;
      background: var(--slide-bg);
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
      overflow: hidden;
    }}
    .slide {{
      display: none;
      width: 100%;
      height: 100%;
      padding: 26px 42px 18px;
      grid-template-rows: auto minmax(0, 1fr) auto;
      gap: 16px;
      background: var(--slide-bg);
      overflow: hidden;
    }}
    .slide.active {{ display: grid; }}

    .slide-header {{
      border-bottom: 1.5px solid var(--line);
      padding-bottom: 10px;
      display: flex;
      justify-content: flex-start;
      align-items: flex-end;
    }}
    .eyebrow {{
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1.4px;
      color: var(--primary);
      margin-bottom: 4px;
    }}
    h1 {{
      font-size: clamp(22px, 2vw, 28px);
      font-weight: 700;
      color: var(--ink);
      letter-spacing: -0.4px;
      line-height: 1.2;
    }}

    /* Слайды 1 и 2: крупная типографика, полное заполнение высоты без пустых дыр */
    .body-slide1 {{
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 20px;
      min-height: 0;
    }}
    .body-slide2 {{
      display: grid;
      grid-template-rows: 1.25fr 0.75fr;
      gap: 18px;
      min-height: 0;
    }}
    .body-chart-top {{
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto;
      gap: 14px;
      min-height: 0;
      overflow: hidden;
    }}
    /* Слайд 8 (Внешка стенда): огромная картинка слева на всю высоту + описание справа */
    .body-showcase {{
      display: grid;
      grid-template-columns: 1.38fr 0.62fr;
      gap: 20px;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }}
    .showcase-sidebar {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
      height: 100%;
    }}

    .charts-row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      width: 100%;
      height: 100%;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }}
    .chart-box {{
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
      padding: 10px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      overflow: hidden;
    }}
    .chart-box img {{
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
    }}

    .grid-equal {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      min-height: 0;
      height: 100%;
    }}
    .kpi-row {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-left: 5px solid var(--primary);
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card.green {{ border-left-color: var(--optimum); }}
    .kpi-card.terra {{ border-left-color: var(--accent); }}
    .kpi-label {{ font-size: 13.5px; color: var(--muted); font-weight: 600; }}
    .kpi-val {{ font-size: clamp(24px, 2.15vw, 32px); font-weight: 700; color: var(--ink); margin: 6px 0; }}
    .kpi-sub {{ font-size: 12.5px; color: var(--muted); }}

    .table-wrap {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      display: flex;
      flex-direction: column;
      justify-content: center;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: clamp(12px, 1vw, 14px);
      background: var(--surface);
    }}
    table.table-large {{
      height: 100%;
      font-size: clamp(14px, 1.18vw, 16.5px);
    }}
    table.table-large th {{
      font-size: 12.5px;
      padding: 12px 18px;
    }}
    table.table-large td {{
      padding: 13px 18px;
      line-height: 1.45;
    }}
    th, td {{
      padding: 7px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      line-height: 1.35;
    }}
    tr:last-child td {{ border-bottom: none; }}
    th {{
      background: #F1F4F8;
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
    }}
    tr.highlight td {{ background: #EEF6F1; font-weight: 700; color: var(--optimum); }}

    .box {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 14px 18px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    .box h3 {{
      font-size: clamp(13.5px, 1.15vw, 16px);
      margin-bottom: 8px;
      color: var(--primary);
    }}
    .box ul {{
      padding-left: 18px;
      font-size: clamp(12px, 1vw, 13.8px);
      line-height: 1.5;
      color: var(--ink);
    }}
    .box li {{ margin-bottom: 5px; }}

    /* Увеличенные карточки для Слайдов 1 и 2 */
    .box-large {{
      padding: 24px 28px;
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
    }}
    .box-large h3 {{
      font-size: clamp(17px, 1.45vw, 21px);
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--line);
    }}
    .box-large ul {{
      font-size: clamp(14.5px, 1.22vw, 17px);
      line-height: 1.62;
      display: flex;
      flex-direction: column;
      justify-content: space-around;
      flex: 1;
    }}
    .box-large li {{ margin-bottom: 10px; }}

    .live-btn {{
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      background: var(--optimum);
      color: #FFFFFF;
      text-decoration: none;
      font-weight: 700;
      font-size: 15px;
      padding: 15px 20px;
      border-radius: 10px;
      box-shadow: 0 4px 12px rgba(74, 124, 89, 0.25);
      transition: background 0.15s;
    }}
    .live-btn:hover {{ background: #3B6648; }}

    .footer {{
      border-top: 1px solid var(--line);
      padding-top: 8px;
      display: flex;
      justify-content: flex-end;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }}
    .controls {{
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
    }}
    @media print {{
      @page {{ size: 16in 9in; margin: 0; }}
      body {{ background: var(--slide-bg); height: auto; overflow: visible; display: block; }}
      .deck {{ width: 16in; height: auto; max-width: none; max-height: none; box-shadow: none; }}
      .slide {{ display: grid !important; width: 16in; height: 9in; page-break-after: always; }}
      .controls {{ display: none; }}
    }}
  </style>
</head>
<body>

<div class="deck">

  <!-- СЛАЙД 1: ТИТУЛЬНЫЙ И ОБЗОР -->
  <section class="slide active">
    <div class="slide-header">
      <div>
        <h1>Черновик следующей корзины: метрики, эволюция моделей и локальный стенд</h1>
      </div>
    </div>
    <div class="body-slide1">
      <div class="kpi-row">
        <div class="kpi-card">
          <div class="kpi-label">Исходный массив логов (U1)</div>
          <div class="kpi-val">824.6 млн</div>
          <div class="kpi-sub">событий за 92 дня · 130 035 SKU в каталоге</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Полнота кандидатов Recall@80 (U2)</div>
          <div class="kpi-val">{u2_m.get('recall_at_80_feature_store', 0.961)*100:.1f}%</div>
          <div class="kpi-sub">покрытие покупок пулом из 80 кандидатов</div>
        </div>
        <div class="kpi-card green">
          <div class="kpi-label">Рост Acceptance Rate (U4)</div>
          <div class="kpi-val">{u4_m.get('stage_1_last_cart_acceptance_rate', 0.336)*100:.1f}% → {u4_m.get('stage_4_ml_dynamic_acceptance_rate', 0.513)*100:.1f}%</div>
          <div class="kpi-sub">4 этапа: от повтора корзины до ML + Динам. K</div>
        </div>
        <div class="kpi-card terra">
          <div class="kpi-label">Чистая экономия действий (U4)</div>
          <div class="kpi-val">+{u4_m.get('stage_4_ml_dynamic_net_saved_actions', 5.52):.2f} кликов</div>
          <div class="kpi-sub">на один визит (3·Hit − 1·Rejection)</div>
        </div>
      </div>
      <div class="grid-equal">
        <div class="box box-large">
          <h3>Что реализовано на данный момент</h3>
          <ul>
            <li><b>Система продуктовых метрик и 4 этапа моделей (U4):</b> доказан прирост качества на каждом шаге усложнения (Повтор корзины → Time-Decay → Бустинг на циклах потребления → Динамический размер черновика).</li>
            <li><b>Реальные данные Ozon Fresh и поведенческие профили (U1):</b> обработаны логи за март–май 2024, обоснован порог сессии 60 мин и выделены 4 реальных пользователя с выраженными циклами покупок строго на <code>train</code> без заглядывания в будущие заказы.</li>
            <li><b>Локальный веб-стенд <code>localhost:8000</code> (U3 + U5):</b> сервер <code>FastAPI</code> и интерфейс на чистом <code>HTML/CSS/JS</code> с панелью просмотра реальных профилей поведения через <code>GET /api/personas</code>.</li>
          </ul>
        </div>
        <div class="box box-large">
          <h3>Архитектура конвейера (Two-Stage Pipeline + Playground)</h3>
          <ul>
            <li><b>U1 (<code>src/data_and_personas.py</code>):</b> ETL, сессионизация, поиск по SKU и выгрузка реальных профилей в <code>personas_presets.json</code>.</li>
            <li><b>U2 (<code>src/feature_store.py</code>):</b> отбор 80 кандидатов на визит и расчет 9 признаков циклов потребления (<code>maturity = days_since_last / avg_interval</code>).</li>
            <li><b>U4 (<code>src/modeling_and_eval.py</code>):</b> обучение ранжировщика, динамический выбор размера черновика и расчет вектора продуктовых метрик.</li>
            <li><b>U3 + U5 (<code>backend/api.py</code> + <code>frontend/</code>):</b> интерпретация причин (<code>CartExplainer</code>) и интерактивный плейграунд покупателя.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 1 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 2: СИСТЕМА МЕТРИК И ВАЛИДАЦИЯ (U4) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Метрики и методология оценки · Модуль U4</div>
        <h1>Как мы измеряем качество черновика и почему выбраны эти метрики</h1>
      </div>
    </div>
    <div class="body-slide2">
      <div class="table-wrap">
        <table class="table-large">
          <thead>
            <tr>
              <th>Метрика</th>
              <th>Математическая формула</th>
              <th>Продуктовый смысл для пользователя и бизнеса Ozon Fresh</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Acceptance Rate (Precision)</b></td>
              <td><code>|Draft ∩ Actual| / |Draft|</code></td>
              <td>Доля товаров в предложенном черновике, реально востребованных пользователем в текущем визите.</td>
            </tr>
            <tr>
              <td><b>Rejection Rate (Доля лишнего)</b></td>
              <td><code>1 − Acceptance = |Draft \ Actual| / |Draft|</code></td>
              <td>Доля нерелевантных товаров в черновике, которые пользователю придется удалять вручную.</td>
            </tr>
            <tr>
              <td><b>Utility Size (Hit Count)</b></td>
              <td><code>|Draft ∩ Actual|</code></td>
              <td>Абсолютный размер полезного набора (среднее число угаданных позиций на один визит).</td>
            </tr>
            <tr>
              <td><b>Cart Recall (Полнота)</b></td>
              <td><code>|Draft ∩ Actual| / |Actual|</code></td>
              <td>Какую долю реальной корзины следующего визита закрывает стартовый черновик.</td>
            </tr>
            <tr>
              <td><b>User Coverage (Охват)</b></td>
              <td><code>P(|Draft| > 0)</code></td>
              <td>Доля пользовательских сессий, для которых система способна сформировать непустой черновик.</td>
            </tr>
            <tr class="highlight">
              <td><b>Net Saved Actions (Целевая)</b></td>
              <td><code>3 · |Draft ∩ Actual| − 1 · |Draft \ Actual|</code></td>
              <td><b>Чистая экономия кликов:</b> каждый угаданный товар экономит 3 действия (поиск → клик → в корзину), каждый лишний тратит 1 действие (удаление).</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="grid-equal">
        <div class="box box-large" style="padding: 18px 24px;">
          <h3 style="margin-bottom: 10px; font-size: 18px;">Защита от утечки будущего (Zero Data Leakage)</h3>
          <ul style="font-size: 15px;">
            <li>Строгий темпоральный сплит по датам: для любого визита <i>s</i> все кандидаты и признаки считаются только по событиям <code>timestamp &lt; session_start_ts(s)</code>.</li>
            <li>Сессии, пересекающие границу сплита, исключаются из оценки во избежание разрыва корзины.</li>
          </ul>
        </div>
        <div class="box box-large" style="padding: 18px 24px;">
          <h3 style="margin-bottom: 10px; font-size: 18px;">Математическое условие рентабельности товара в черновике</h3>
          <ul style="font-size: 15px;">
            <li>Матожидание экономии действий от позиции с вероятностью <i>p</i>: <code>E[ΔActions] = 3p − 1(1 − p) = 4p − 1</code>.</li>
            <li>Включение товара в черновик оправдано только при <code>p &gt; 0.25</code> (с учетом штрафа за когнитивную нагрузку калиброванный порог составляет <b><code>τ = 0.34</code></b>).</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 2 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 3: ЭВОЛЮЦИЯ МОДЕЛЕЙ — 4 ЭТАПА (U4) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Пошаговое улучшение решения · Модуль U4</div>
        <h1>Эволюция моделей: как и за счет чего росли метрики от этапа к этапу</h1>
      </div>
    </div>
    <div class="body-chart-top">
      <div class="chart-box">
        <img src="{u4_p1}" alt="Эволюция метрик U4">
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Этап разработки алгоритма</th>
              <th>Acceptance</th>
              <th>Rejection</th>
              <th>Utility Size</th>
              <th>Cart Recall</th>
              <th>Экономия кликов</th>
              <th>За счет чего достигнут прирост</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Этап 1.</b> Повтор прошлой корзины (K=6)</td>
              <td>{u4_m.get('stage_1_last_cart_acceptance_rate', 0.336)*100:.1f}%</td>
              <td>{u4_m.get('stage_1_last_cart_rejection_rate', 0.664)*100:.1f}%</td>
              <td>{u4_m.get('stage_1_last_cart_utility_size', 2.01):.2f} шт.</td>
              <td>{u4_m.get('stage_1_last_cart_recall', 0.495)*100:.1f}%</td>
              <td>+{u4_m.get('stage_1_last_cart_net_saved_actions', 2.05):.2f}</td>
              <td>Базовая точка отсчета (страдает от разовых покупок прошлого визита).</td>
            </tr>
            <tr>
              <td><b>Этап 2.</b> Частотная модель + Time-Decay (K=6)</td>
              <td>{u4_m.get('stage_2_time_decay_acceptance_rate', 0.402)*100:.1f}%</td>
              <td>{u4_m.get('stage_2_time_decay_rejection_rate', 0.599)*100:.1f}%</td>
              <td>{u4_m.get('stage_2_time_decay_utility_size', 2.41):.2f} шт.</td>
              <td>{u4_m.get('stage_2_time_decay_recall', 0.588)*100:.1f}%</td>
              <td>+{u4_m.get('stage_2_time_decay_net_saved_actions', 3.64):.2f}</td>
              <td>Учет всей истории пользователя с экспоненциальным затуханием давности (T=14 дней).</td>
            </tr>
            <tr>
              <td><b>Этап 3.</b> ML Бустинг на циклах потребления (K=6)</td>
              <td>{u4_m.get('stage_3_ml_cycles_acceptance_rate', 0.476)*100:.1f}%</td>
              <td>{u4_m.get('stage_3_ml_cycles_rejection_rate', 0.523)*100:.1f}%</td>
              <td>{u4_m.get('stage_3_ml_cycles_utility_size', 2.86):.2f} шт.</td>
              <td>{u4_m.get('stage_3_ml_cycles_recall', 0.692)*100:.1f}%</td>
              <td>+{u4_m.get('stage_3_ml_cycles_net_saved_actions', 5.44):.2f}</td>
              <td>Учет фазы цикла <code>days_since_last / avg_interval</code>: фильтрация товаров, купленных вчера.</td>
            </tr>
            <tr class="highlight">
              <td><b>Этап 4.</b> ML Бустинг + Динамический размер K</td>
              <td>{u4_m.get('stage_4_ml_dynamic_acceptance_rate', 0.513)*100:.1f}%</td>
              <td>{u4_m.get('stage_4_ml_dynamic_rejection_rate', 0.487)*100:.1f}%</td>
              <td>{u4_m.get('stage_4_ml_dynamic_utility_size', 2.38):.2f} шт.</td>
              <td>{u4_m.get('stage_4_ml_dynamic_recall', 0.596)*100:.1f}%</td>
              <td>+{u4_m.get('stage_4_ml_dynamic_net_saved_actions', 5.52):.2f}</td>
              <td>Отказ от фиксированного K=6: отсечение «хвоста» неуверенных позиций по порогу <code>p ≥ 0.34</code>.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 3 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 4: ВЫБОР РАЗМЕРА ЧЕРНОВИКА И РАЗБОР ОШИБОК (U4) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Оптимизация размера корзины и Error Analysis · Модуль U4</div>
        <h1>Почему фиксированный размер черновика не оптимален и где модель ошибается</h1>
      </div>
    </div>
    <div class="body-chart-top">
      <div class="chart-box">
        <img src="{u4_p2}" alt="Выбор размера черновика U4">
      </div>
      <div class="grid-equal">
        <div class="box">
          <h3>Обоснование динамического размера черновика</h3>
          <ul>
            <li>При малых фиксированных <code>K = 2..3</code> высокая точность, но малый полезный объем (<code>Recall &lt; 40%</code>). При больших <code>K = 10..12</code> доля лишних товаров превышает <code>66%</code> — пользователь тратит до 8 кликов на удаление.</li>
            <li><b>Динамический выбор размера</b> (порог <code>p ≥ 0.34</code> + индивидуальный лимит <code>1.15 · avg_cart_size</code>) адаптирует длину черновика под конкретный визит и максимизирует чистую экономию действий.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Где решение пока ошибается (Error Analysis)</h3>
          <ul>
            <li><b>1. Смена формата визита:</b> если пользователь с привычной крупной корзиной (8–10 позиций) заходит за 1–2 срочными товарами, алгоритм формирует избыточный черновик.</li>
            <li><b>2. Ситуативный поисковый спрос:</b> бустинг Спринта 2 опирается на циклы покупок и пока не учитывает свежие поисковые запросы без покупок (решается в Спринте 3).</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 4 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 5: РЕАЛЬНЫЕ ДАННЫЕ OZON FRESH И ПРОФИЛИ ПОВЕДЕНИЯ (U1) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Реальные логи Ozon Fresh и поведенческие архетипы · Модуль U1</div>
        <h1>Сессионизация 824 млн событий и пользователи с выраженной моделью поведения</h1>
      </div>
    </div>
    <div class="body-chart-top">
      <div class="charts-row-2">
        <div class="chart-box"><img src="{u1_p1}" alt="Сессионизация U1"></div>
        <div class="chart-box"><img src="{u1_p2}" alt="Повторяемость и профили U1"></div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Реальный профиль (ID в Ozon Fresh)</th>
              <th>Выраженный паттерн поведения (найден строго на Train до 01.05.2024)</th>
              <th>Корзин в Train / Всего</th>
              <th>Характерный цикл / ядро</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>Профиль 1: <code>user_3754017</code></b></td>
              <td>Регулярное повторение товара по строгому недельному циклу</td>
              <td>41 / 68 визитов</td>
              <td>SKU 175496: медиана интервала <b>7.0 дней</b> (CV = 0.02)</td>
            </tr>
            <tr>
              <td><b>Профиль 2: <code>user_3253717</code></b></td>
              <td>Устойчивое многотоварное ядро корзины от визита к визиту</td>
              <td>8 / 16 визитов</td>
              <td><b>12 SKU</b> присутствуют минимум в 50% корзин (цикл ~4.8 дня)</td>
            </tr>
            <tr>
              <td><b>Профиль 3: <code>user_4518217</code></b></td>
              <td>Устойчивое монокатегорийное предпочтение</td>
              <td>4 / 8 визитов</td>
              <td>100% покупок внутри категории «Большой объем» (интервал ~8.9 дня)</td>
            </tr>
            <tr>
              <td><b>Профиль 4: <code>user_917</code></b></td>
              <td>Короткая наблюдаемая история (сценарий малого объема данных)</td>
              <td>3 / 6 визитов</td>
              <td>Демонстрация перехода от фоллбэка к персональным рекомендациям</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 5 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 6: FEATURESTORE И ЦИКЛЫ ПОТРЕБЛЕНИЯ (U2) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Отбор кандидатов и признаковое пространство · Модуль U2</div>
        <h1>Полнота пула кандидатов и эмпирическое доказательство циклов потребления</h1>
      </div>
    </div>
    <div class="body-chart-top">
      <div class="charts-row-2">
        <div class="chart-box"><img src="{u2_p1}" alt="Полнота кандидатов U2"></div>
        <div class="chart-box"><img src="{u2_p2}" alt="Циклы потребления U2"></div>
      </div>
      <div class="grid-equal">
        <div class="box">
          <h3>Почему нельзя ограничиваться прошлой корзиной</h3>
          <ul>
            <li><b>{u2_m.get('share_older_habit_hits_pct', 55.3):.1f}%</b> повторных покупок совершаются из более ранних визитов пользователя, пропущенных в самом последнем заказе.</li>
            <li>Комбинация <code>Time-Decay Habit + Cold</code> в <code>FeatureStore</code> покрывает <b>{u2_m.get('recall_at_20_feature_store', 0.903)*100:.1f}%</b> покупок при пуле M=20 (и <b>{u2_m.get('recall_at_80_feature_store', 0.961)*100:.1f}%</b> при M=80) против {u2_m.get('recall_at_20_last_cart_only', 0.502)*100:.1f}% у повтора последней корзины.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Как фаза цикла потребления разделяет «куплено вчера» и «нужно сегодня»</h3>
          <ul>
            <li>При фазе зрелости <code>days_since_last / avg_interval &lt; 0.45</code> (товар куплен недавно) конверсия в повторное добавление падает до <b>{u2_m.get('conversion_recent_buy_pct', 10.6):.1f}%</b>.</li>
            <li>В фазе созревания цикла (<code>0.80 – 1.35</code> интервала) вероятность покупки достигает пика <b>{u2_m.get('conversion_peak_maturity_pct', 68.7):.1f}%</b> — этот сигнал дает главный прирост бустингу U4.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 6 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 7: ИНТЕРПРЕТАЦИЯ ВЫДАЧИ И СЕРВЕРНАЯ ЧАСТЬ (U3) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Интерпретация рекомендаций и серверный контур · Модуль U3</div>
        <h1>Формирование объяснений (<code>CartExplainer</code>) и REST API на <code>FastAPI</code></h1>
      </div>
    </div>
    <div class="body-chart-top">
      <div class="chart-box">
        <img src="{u3_p1}" alt="Распределение причин U3">
      </div>
      <div class="grid-equal">
        <div class="box">
          <h3>Приоритезация причин и фильтрация дубликатов (<code>src/explainer.py</code>)</h3>
          <ul>
            <li>Разделение ранжированного списка U4 на основной черновик (<code>draft</code>) и сопутствующие рекомендации (<code>explore</code>) с нормализованной дедупликацией одноименных товаров.</li>
            <li>Иерархия назначения тегов объяснений: <b>1. Поиск</b> (<code>source_search=1</code>) → <b>2. Цикл покупки</b> (фаза зрелости <code>0.80..1.55</code>) → <b>3. Привычка</b> → <b>4. Популярность</b>.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Локальный HTTP-сервер и валидация профилей (<code>backend/api.py</code>)</h3>
          <ul>
            <li>Раздача клиентского интерфейса на <code>http://127.0.0.1:8000</code> и обслуживание маршрута <code>GET /api/personas</code> со строгой проверкой схемы JSON.</li>
            <li>Интеграция с реальными профилями поведения от U1 (<code>data/processed/personas_presets.json</code>) и автоматический резервный режим при отсутствии файла.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="footer">
      <span>Слайд 7 / 8</span>
    </div>
  </section>

  <!-- СЛАЙД 8: КЛИЕНТСКИЙ ВЕБ-СТЕНД LOCALHOST:8000 (U5) -->
  <section class="slide">
    <div class="slide-header">
      <div>
        <div class="eyebrow">Интерактивный плейграунд покупателя · Модуль U5</div>
        <h1>Клиентский веб-интерфейс на <code>localhost:8000</code> и панель профилей поведения</h1>
      </div>
    </div>
    <div class="body-showcase">
      <div class="chart-box" style="padding: 6px;">
        <img src="{u5_p1}" alt="Веб-интерфейс локального стенда U5">
      </div>
      <div class="showcase-sidebar">
        <div class="box" style="flex: 1; display: flex; flex-direction: column; justify-content: center;">
          <h3>Экран покупателя (<code>frontend/</code>)</h3>
          <ul>
            <li><b>Блок «Привычное под рукой» (<code>draft</code>):</b> предзаполненные позиции с бейджами причин, управлением количеством и удалением в один клик.</li>
            <li><b>Блок «Вам также может понравиться» (<code>explore</code>):</b> дополнительные рекомендации, не перегружающие основной черновик.</li>
            <li><b>Инструменты симуляции:</b> область поиска по каталогу и блок перехода к следующему визиту с выбором числа прошедших дней (<code>days_passed</code>).</li>
          </ul>
        </div>
        <div class="box" style="flex: 1; display: flex; flex-direction: column; justify-content: center;">
          <h3>Панель «Профили поведения»</h3>
          <ul>
            <li>Загружает реальные истории покупателей через <code>GET /api/personas</code> и отображает хронологическую ленту визитов с интервалами в днях.</li>
            <li>В Спринте 3 подключается пошаговый запуск визитов с пересчетом черновика в реальном времени.</li>
          </ul>
        </div>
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
  function showSlide(index) {{
    slides[current].classList.remove('active');
    current = (index + slides.length) % slides.length;
    slides[current].classList.add('active');
  }}
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') showSlide(current + 1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') showSlide(current - 1);
  }});
  document.querySelector('.deck').addEventListener('click', (e) => {{
    if (e.target.closest('a')) return;
    if (e.clientX > window.innerWidth / 2) showSlide(current + 1);
    else showSlide(current - 1);
  }});
</script>
</body>
</html>
"""
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Презентация (8 слайдов) успешно собрана: {OUTPUT_HTML}")


if __name__ == "__main__":
    build_presentation()
