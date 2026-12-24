<div align="center">

<h1>Черновик следующей корзины Ozon Fresh</h1>

<p><strong>Персонализированная система формирования стартового черновика корзины<br/>и сопутствующих рекомендаций к началу новой покупательской сессии</strong></p>

<p>
  <a href="https://github.com/vh5user/ozon-fresh-cart-draft"><img src="https://img.shields.io/badge/Python-3.10%2B-1F2328?style=for-the-badge&logo=python&logoColor=white" alt="Python"/></a>
  <a href="#архитектура-системы"><img src="https://img.shields.io/badge/Architecture-Two--Stage_RecSys-2B4C7E?style=for-the-badge" alt="Two-Stage RecSys"/></a>
  <a href="#быстрый-старт"><img src="https://img.shields.io/badge/Playground-FastAPI_%2B_HTML%2FJS-4A7C59?style=for-the-badge" alt="FastAPI Playground"/></a>
  <a href="#метрики-оценки-качества"><img src="https://img.shields.io/badge/Evaluation-8_Product_Metrics-52525B?style=for-the-badge" alt="8 Metrics"/></a>
  <a href="#быстрый-старт"><img src="https://img.shields.io/badge/Tests-unittest_Suite-4A7C59?style=for-the-badge" alt="Tests"/></a>
</p>

<p>
  <a href="#о-проекте">О проекте</a> ·
  <a href="#архитектура-системы">Архитектура</a> ·
  <a href="#эволюция-алгоритма">Эволюция модели</a> ·
  <a href="#метрики-оценки-качества">Метрики</a> ·
  <a href="#быстрый-старт">Быстрый старт</a> ·
  <a href="#команда">Команда</a>
</p>

</div>

---

## О проекте

Пользователи сервиса экспресс-доставки **Ozon Fresh** регулярно возвращаются за базовым набором привычных продуктов, сочетая повторные заказы с выбором новых позиций. Ручной сбор регулярной корзины отнимает лишнее время, а полное повторение прошлого заказа добавляет товары с другим циклом потребления и разовые покупки.

Система к моменту старта новой сессии (`session_start_ts`) анализирует исключительно прошлую историю действий пользователя и формирует:
* **Основной черновик корзины (`draft`)** — редактируемый набор актуальных регулярных позиций оптимального размера с учётом циклов потребления, индивидуального разрешения субститутов и сильных сигналов интереса;
* **Блок сопутствующих рекомендаций (`explore`)** — новые товары для пользователя (*«Вам также может понравиться»*), подобранные на основе предварительных просмотров, поиска и коллаборативной близости `Item-to-Item`;
* **Интерактивный локальный стенд (`localhost:8000`)** — эмуляция покупателя с поиском, редактированием, быстрыми сценариями, сдвигом времени между визитами (`+N дней`) и пошаговым воспроизведением реальных пользовательских профилей.

> [!IMPORTANT]
> **Защита от утечек и паритет вычислений:** для любого визита $s$ отбор кандидатов и расчёт признаков выполняются строго на событиях с временной меткой `timestamp < session_start_ts`. Офлайн-обучение и онлайн-сервер используют один и тот же модуль `src/feature_store.py` (`Training-Serving Parity`).

---

## Архитектура системы

```mermaid
flowchart LR
    subgraph DATA["Данные (data/)"]
        RAW[("Логи событий<br/>и справочник SKU")]
        PRESETS[("personas_presets.json<br/>Реальные профили")]
    end

    subgraph OFFLINE["Офлайн-конвейер (ML & Validation)"]
        U1["U1 · data_and_personas.py<br/>Очистка · Сессии 60 мин<br/>Семантика · Item-to-Item"]
        U2["U2 · feature_store.py<br/>Habit · Search · Collab · Cold<br/>Циклы · Совместимость"]
        U4["U4 · modeling_and_eval.py<br/>8 этапов GBDT · Калибровка<br/>Когортные пороги · Метрики"]
        PKL[("cart_ranker.pkl")]
    end

    subgraph ONLINE["Онлайн-стенд (http://127.0.0.1:8000)"]
        API["U3 · backend/api.py<br/>FastAPI REST API<br/>Сессии и +N дней"]
        EXP["U3 · src/explainer.py<br/>Пост-процессинг<br/>и объяснения"]
        UI["U5 · frontend/<br/>HTML · CSS · JS<br/>Пресеты и иконки"]
    end

    RAW --> U1
    U1 -->|"parquet-витрины"| U2
    U1 --> PRESETS
    U2 -->|"features_df"| U4
    U4 --> PKL
    PRESETS --> API
    PKL --> API
    U2 -.->|"build_online_features"| API
    API --> EXP
    EXP -->|"draft / explore JSON"| UI
    UI -->|"покупка / +N дней / поиск"| API

    style U1 fill:#F6F8FA,stroke:#2B4C7E,stroke-width:2px,color:#1F2328
    style U2 fill:#F6F8FA,stroke:#2B4C7E,stroke-width:2px,color:#1F2328
    style U4 fill:#EEF6F1,stroke:#4A7C59,stroke-width:2.5px,color:#1F2328
    style API fill:#F6F8FA,stroke:#52525B,stroke-width:2px,color:#1F2328
    style EXP fill:#F6F8FA,stroke:#52525B,stroke-width:2px,color:#1F2328
    style UI fill:#FAF3F0,stroke:#B85D43,stroke-width:2px,color:#1F2328
```

<details>
<summary><b>Структура репозитория</b></summary>

<br/>

```text
ozon-fresh-cart-draft/
├── backend/
│   └── api.py                  # [U3] FastAPI-сервер, сессии, пресеты и REST API
├── frontend/
│   ├── index.html              # [U5] Разметка интерактивного плейграунда корзины
│   ├── styles.css              # [U5] Стилизация, визуальные иконки категорий и адаптивность
│   └── app.js                  # [U5] Клиентская логика, пресеты и взаимодействие с API
├── data/
│   ├── raw/                    # Исходные логи и справочник SKU Ozon Fresh (вне Git)
│   └── processed/              # Витрины (.parquet), модели (.pkl) и personas_presets.json
├── src/
│   ├── contracts.py            # [U4] Контракты данных, валидаторы схем и контрольный бенчмарк
│   ├── data_and_personas.py    # [U1] ETL, сессионизация, поиск, семантика, Item-to-Item и профили
│   ├── feature_store.py        # [U2] Единый офлайн/онлайн-модуль кандидатов и признаков
│   ├── modeling_and_eval.py    # [U4] 8 этапов ранжирования, калибровка, когорты и метрики
│   └── explainer.py            # [U3] Пост-процессинг выдачи и генерация объяснений
├── tests/                      # Модульные и интеграционные тесты (unittest)
└── requirements.txt            # Зависимости Python
```

</details>

<details>
<summary><b>REST API и межмодульные контракты данных</b></summary>

<br/>

| Эндпоинт | Назначение |
| :--- | :--- |
| `GET /api/personas` | Список реальных поведенческих профилей из `personas_presets.json` |
| `GET /api/catalog/search?q=...&limit=20` | Поиск по справочнику SKU через `CatalogSearcher` |
| `POST /api/session/init` | Инициализация новой сессии, пресета или реального профиля на шаге `up_to_visit` |
| `POST /api/session/purchase` | Фиксация покупки, сдвиг виртуальной даты (`days_passed`) и онлайн-пересчёт черновика |

| Контракт (`src/contracts.py`) | Направление | Назначение |
| :--- | :---: | :--- |
| `events_sessionized` | `U1 → U2` | Очищенные события с `session_id` и `is_cart_add` |
| `sessions_meta` | `U1 → U2, U4` | Реестр визитов, `session_start_ts` и сплит `train / val / test` |
| `session_targets` | `U1 → U2, U4` | Фактические добавления в корзину внутри каждого визита |
| `sku_catalog_clean` | `U1 → U2, U3` | Нормализованный справочник SKU, категорий и семантики |
| `features_df` | `U2 → U4, U3` | Пул кандидатов, флаги 4 источников и признаки `feat_*` |
| `ranked_predictions_df` | `U4 → U3` | Вероятности `pred_prob`, ранг и решение `selected_for_draft` |

</details>

---

## Данные (Ozon Fresh)

| Показатель | Значение |
| :--- | ---: |
| Исходный массив логов (92 дня, март–май 2024) | **824 625 318** событий |
| Справочник товаров (SKU) | **130 035** позиций |
| Детерминированная 1%-ная выборка (`user_id % 100 == 17`) | **38 542** пользователя · **8 034 844** события |
| Выделено сессий (порог неактивности 60 мин) | **148 281** (исключено 53 пограничных) |
| Хронологическое разбиение (`train / val / test`) | **100 690 / 23 875 / 23 716** сессий |
| Покрытие добавлений справочником SKU | **99.19%** |
| Доля повторных добавлений (`train / val / test`) | **18.0% / 27.5% / 30.1%** |

---

## Эволюция алгоритма

| Этап | Подход | Ключевая идея |
| :---: | :--- | :--- |
| **1** | Повтор прошлой корзины (`K = 6`) | Базовая точка отсчёта на основе последнего визита |
| **2** | Частотная модель + `Time-Decay` (`K = 6`) | Взвешивание всей истории с экспоненциальным затуханием давности |
| **3** | Градиентный бустинг (`K = 6`) | `HistGradientBoostingClassifier` на признаках циклов потребления (`maturity`) |
| **4** | Динамический размер черновика | Отказ от фиксированного `K` в пользу порога ожидаемой полезности `p ≥ 0.34` |
| **5** | Индивидуальный фильтр субститутов | Подавление дублей одной семантической группы при сохранении комплементарных пар |
| **6** | Модуль `Exploration` (интерес) | Учёт просмотров, кликов, избранного и поиска без покупки (`τ_exp = 0.52`) |
| **7** | Коллаборативный `Item-to-Item` | Подбор новых товаров по совместной покупаемости без прошлых просмотров |
| **8** | Калибровка и когортные пороги | Изотоническая калибровка (`Brier Score`) и адаптация порогов для `Cold / Warm / Heavy` |

---

## Метрики оценки качества

Для каждой сессии с предложенным черновиком $D$ и фактическими добавлениями $A$ рассчитывается вектор из восьми показателей:

| Метрика | Формула | Продуктовый смысл |
| :--- | :---: | :--- |
| **Acceptance Rate** | $\frac{\lvert D \cap A \rvert}{\lvert D \rvert}$ | Доля востребованных позиций в предложенном черновике |
| **Rejection Rate** | $1 - \text{Acceptance Rate}$ | Доля лишних предложений, требующих ручного удаления |
| **Utility Size** | $\lvert D \cap A \rvert$ | Среднее число угаданных позиций за один визит |
| **Cart Recall** | $\frac{\lvert D \cap A \rvert}{\lvert A \rvert}$ | Доля фактической корзины визита, закрытая черновиком |
| **User Coverage** | $\mathbb{P}(\lvert D \rvert > 0)$ | Доля пользовательских сессий с непустым черновиком |
| **Net Saved Actions** | $3 \cdot \lvert D \cap A \rvert - 1 \cdot \lvert D \setminus A \rvert$ | Чистая экономия действий пользователя (поиск: 3, удаление: 1) |
| **Substitute Dup Rate** | $\frac{\lvert D_{\text{sem\_dup}} \rvert}{\lvert D \rvert}$ | Доля избыточных субститутов одной семантической группы |
| **Exploration Hit Rate** | $\frac{\lvert D_{\text{new}} \cap A \rvert}{\lvert D_{\text{new}} \rvert}$ | Изолированная точность предсказания новых товаров |

---

## Быстрый старт

> [!TIP]
> Установка `Node.js` не требуется — клиентский интерфейс написан на чистом `HTML / CSS / JavaScript` и раздаётся локальным сервером `FastAPI`.

```bash
# 1. Создание виртуального окружения и установка зависимостей
python3 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scriptsctivate           # Windows
pip install -r requirements.txt

# 2. Запуск всех модульных и интеграционных тестов
python -m unittest discover -s tests -v

# 3. Запуск интерактивного веб-стенда (http://127.0.0.1:8000)
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

---

## Команда

| Роль | Модули | Зона ответственности |
| :---: | :--- | :--- |
| **`U1`** | `src/data_and_personas.py` | ETL, сессионизация, семантические сигнатуры, поиск по SKU, `Item-to-Item` и профили |
| **`U2`** | `src/feature_store.py` | Единый офлайн/онлайн-модуль отбора кандидатов и расчёта признаков |
| **`U3`** | `backend/api.py`, `src/explainer.py` | Серверная часть (`FastAPI`), сессии симуляции и интерпретация рекомендаций |
| **`U4`** | `src/contracts.py`, `src/modeling_and_eval.py` | Тимлид, контракты, 8 этапов градиентного бустинга, калибровка, когорты и метрики |
| **`U5`** | `frontend/` | Клиентский веб-интерфейс, иконки категорий, быстрые пресеты и плеер профилей |

---

<div align="center">
  <sub>Ozon Fresh · Проектный семинар · Кейс 03 «Черновик следующей корзины» · 2026</sub>
</div>
