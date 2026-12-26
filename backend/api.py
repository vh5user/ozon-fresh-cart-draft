"""Локальный сервер профилей, поиска и интерактивных покупок."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cache, lru_cache
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import TypeGuard
from uuid import uuid4

import pandas as pd
import pyarrow.dataset as ds
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictInt, StrictStr

from src.contracts import CONTRACT_SCHEMAS, validate_contract
from src.data_and_personas import CatalogSearcher, visit_deadlines
from src.explainer import CartExplainer, collaborative_candidates
from src.feature_store import FeatureStore
from src.modeling_and_eval import CartRanker


_ROOT = Path(__file__).resolve().parents[1]
_TIMESTAMP_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:[0-5]\d)?",
    flags=re.ASCII,
)


def _demo_visit(index: int, day: str, gap: int, *items: tuple[int, int]) -> dict[str, object]:
    """Собирает синтетический визит с указанными товарами."""

    return {
        "visit_index": index,
        "timestamp": f"{day}T10:00:00",
        "days_since_prev": gap,
        "items": [{"sku": sku, "qty": qty} for sku, qty in items],
    }


_DEMO_PROFILES = [
    {
        "persona_id": "demo-weekly",
        "title": "Покупки каждую неделю",
        "description": "Возвращается за привычными продуктами каждые семь дней.",
        "user_client_id": -1,
        "visits": [
            _demo_visit(1, "2026-10-01", 0, (43149, 2), (43157, 1)),
            _demo_visit(2, "2026-10-08", 7, (43149, 2), (43157, 1)),
        ],
    },
    {
        "persona_id": "demo-core",
        "title": "Привычное ядро корзины",
        "description": "Покупает знакомые товары, а остальные позиции меняет от визита к визиту.",
        "user_client_id": -2,
        "visits": [
            _demo_visit(1, "2026-10-02", 0, (87783, 1), (96996, 3)),
            _demo_visit(2, "2026-10-05", 3, (87783, 1), (133567, 1)),
        ],
    },
    {
        "persona_id": "demo-first",
        "title": "Первый заказ",
        "description": "В истории пока одна покупка.",
        "user_client_id": -3,
        "visits": [_demo_visit(1, "2026-10-03", 0, (161368, 1), (241182, 1))],
    },
]

_CatalogRows = tuple[tuple[int, str, str], ...]
# Реальные позиции из демокаталога доступны и без файла профилей.
_DEMO_CATALOG = [
    (43149, "Молоко 1 л, 3,2%, ЭкоНива, ультрапастеризованное", "Стерилизованное молоко"),
    (43157, "Хлеб Дарницкий, половинка 350 г, Коломенский, в нарезке", "Темный хлеб"),
    (50822, "Рис Увелка Басмати, 500 г", "Рис"),
    (87783, "Сыр Российский 200 г, Брест-Литовск, кусок", "Полутвердый"),
    (96996, "Яйца куриные отборные СО 10 шт, Ozon fresh", "Яйца"),
    (133567, "Сок Сады Придонья Exclusive Виноград без сахара, 1 л", "Ягодные соки"),
    (161368, "Йогурт греческий густой вишня 2% 140 г, Teos", "Густой йогурт"),
    (241182, "Мандарины сладкие, без косточек 1 кг, Турция", "Цитрусовые"),
]
# В пресетах U1 есть название добавки, но нет категории. Эти подписи нужны только для демо.
_DEMO_ADDITION_CATEGORIES = {
    "молоко пастеризованное": "Пастеризованное молоко",
    "вода газированная": "Газированная",
}

_EVENT_DTYPES = {"sku": "Int64", "is_cart_add": "int8", "search_query": "string"}
_RANKING_DEFAULTS = {
    "feat_u2s_view_count": 0,
    "feat_u2s_search_hits": 0,
    "feat_u2s_days_since_view": 30,
    "feat_u2s_category_cooccurrence": 0.30,
}


class InitRequest(BaseModel, extra="forbid"):
    """Пустой запрос создает нового покупателя."""

    persona_id: StrictStr | None = None
    visit_index: StrictInt = 1


class PresetRequest(BaseModel, extra="forbid"):
    """Запуск готового сценария без переопределения профиля или покупки."""

    preset_id: StrictStr


class PurchaseItem(BaseModel, extra="forbid"):
    """Позиция после правок покупателя."""

    sku: StrictInt
    qty: StrictInt


class _Order(BaseModel, extra="forbid"):
    """Общие поля покупки в настройках пресета и в запросе клиента."""

    items: list[PurchaseItem]
    days_passed: StrictInt


class PurchaseRequest(_Order):
    """Номер текущего визита позволяет безопасно повторить покупку после потери ответа."""

    playground_session_id: StrictStr
    expected_visit_number: StrictInt | None = None


@dataclass
class _Visit:
    """Покупка и интервал от нее до следующего визита."""

    number: int
    date: pd.Timestamp
    items: list[dict]
    days_passed: float

    def summary(self) -> dict:
        """Считает общее количество единиц товара."""
        return {
            "visit_number": self.number,
            "date": self.date.isoformat(),
            "days_passed": self.days_passed,
            "items_count": sum(item["qty"] for item in self.items),
        }


@dataclass
class _Session:
    """Изолированная история и текущий визит покупателя."""

    user_id: int | str
    number: int
    date: pd.Timestamp
    train_cutoff: pd.Timestamp
    history: list[_Visit] = field(default_factory=list)
    draft_skus: set[int] = field(default_factory=set)
    interest: pd.DataFrame | None = None
    visits_before_profile: int = 0
    last_purchase_response: JSONResponse | None = None

    def after_purchase(self, items: list[dict], days: int) -> "_Session":
        """Готовит следующий визит, сохраняя исходный срез событий и историю до расчета."""
        visit = _Visit(self.number, self.date, items, days)
        return replace(
            self, number=self.number + 1, date=_next_date(self.date, days),
            history=[*self.history, visit], last_purchase_response=None,
        )

    def before_last_visit(self) -> "_Session":
        """Восстанавливает вход прогноза на начало предыдущего визита профиля."""
        last = self.history[-1]
        interest = self.interest
        if interest is not None:
            interest = interest.loc[interest["timestamp"] < pd.Timestamp(last.date.value)]
        return _Session(
            self.user_id, last.number, last.date, train_cutoff=last.date,
            history=self.history[:-1], interest=interest, visits_before_profile=self.visits_before_profile,
        )

    def replay_purchase(self, number: int, quantities: dict[int, int], days_passed: int) -> JSONResponse:
        """Возвращает последний успешный ответ только при совпадении визита и покупки."""
        if self.last_purchase_response is not None:
            last = self.history[-1]
            if (
                number == last.number
                and days_passed == last.days_passed
                and quantities == {item["sku"]: item["qty"] for item in last.items}
            ):
                return self.last_purchase_response
        raise HTTPException(409, "Номер визита не совпадает с текущим.")

    def history_catalog(self, catalog: pd.DataFrame) -> _CatalogRows:
        """Дополняет демокаталог карточками только из завершенных покупок этой сессии."""
        products = {row["sku"]: row for row in catalog.to_dict("records")}
        metadata: dict[int, dict[str, str]] = {}
        for visit in self.history:
            for item in visit.items:
                product = metadata.setdefault(item["sku"], {})
                for key in ("sku_name", "category"):
                    if _is_nonblank(item.get(key)):
                        product[key] = item[key]
        for sku, fields in metadata.items():
            # При совпадении номера разные товары не должны делить карточку.
            if sku not in products or any(products[sku][key] != value for key, value in fields.items()):
                products[sku] = {"sku": sku, "sku_name": f"Товар {sku}", "category": "Без категории", **fields}
        return tuple((sku, row["sku_name"], row["category"]) for sku, row in sorted(products.items()))

    def model_events(self, catalog: pd.DataFrame) -> pd.DataFrame:
        """Объединяет прошлый интерес с одной записью на каждую купленную позицию."""
        rows = [
            (self.user_id, pd.Timestamp(visit.date.value), "to_cart", "to_cart", None,
             item["sku"], visit.number, 1)
            for visit in self.history for item in visit.items
        ]
        events = pd.DataFrame(rows, columns=CONTRACT_SCHEMAS["events_sessionized"]).astype(
            {**_EVENT_DTYPES, "timestamp": "datetime64[ns]"}
        )
        events = events.loc[events["sku"].isin(catalog["sku"])]
        if self.interest is not None and not self.interest.empty:
            # Поиск без SKU тоже нужен U2. Фильтр по каталогу относится только к покупкам.
            events = self.interest if events.empty else pd.concat([self.interest, events], ignore_index=True)
            events = events.sort_values("timestamp", kind="stable", ignore_index=True)
        return events


@dataclass
class _Recommendations:
    """Результат расчета до сохранения сессии и отправки ответа."""

    cart: dict
    headers: dict[str, str]
    model_version: str
    is_cold_start: bool


def _is_integer(value: object, minimum: int | None = None) -> bool:
    """Проверяет целое число с указанной нижней границей."""

    return type(value) is int and (minimum is None or value >= minimum)


def _is_nonnegative_number(value: object) -> bool:
    """Проверяет конечное неотрицательное число."""

    return _is_integer(value, minimum=0) or (
        type(value) is float and isfinite(value) and value >= 0
    )


def _is_nonblank(value: object) -> TypeGuard[str]:
    """Проверяет непустую строку."""

    return isinstance(value, str) and bool(value.strip())


def _is_timestamp(value: object) -> bool:
    """Проверяет дату и время ISO, включая UTC и дробные секунды."""
    if not isinstance(value, str) or not _TIMESTAMP_PATTERN.fullmatch(value):

        return False

    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    normalized = re.sub(r"(?<=:\d{2}:\d{2})\.\d+(?=[+-]|$)", "", normalized)
    try:
        datetime.fromisoformat(normalized)
    except ValueError:

        return False

    return True


def _valid_visit(visit: object) -> bool:
    """Проверяет номер, дату, интервал и товары визита."""
    if not isinstance(visit, dict):

        return False

    items = visit.get("items")

    return (
        _is_integer(visit.get("visit_index"), minimum=1)
        and _is_timestamp(visit.get("timestamp"))
        and _is_nonnegative_number(visit.get("days_since_prev"))
        and isinstance(items, list)
        and all(
            isinstance(item, dict)
            and _is_integer(item.get("sku"))
            and _is_integer(item.get("qty"), minimum=1)
            for item in items
        )
    )


def _valid_profile(profile: object) -> bool:
    """Проверяет поля профиля и уникальность номеров его визитов."""
    if not isinstance(profile, dict):

        return False

    user_id = profile.get("user_client_id")
    visits = profile.get("visits")

    return (
        _is_nonblank(profile.get("persona_id"))
        and _is_nonblank(profile.get("title"))
        and isinstance(profile.get("description"), str)
        and (_is_integer(user_id) or _is_nonblank(user_id))
        and isinstance(visits, list)
        and all(_valid_visit(visit) for visit in visits)
        and len({visit["visit_index"] for visit in visits}) == len(visits)
    )


def _valid_profiles(profiles: object) -> bool:
    """Проверяет список профилей и уникальность их идентификаторов."""

    return (
        isinstance(profiles, list)
        and all(_valid_profile(profile) for profile in profiles)
        and len({profile["persona_id"] for profile in profiles}) == len(profiles)
    )


def _read_profiles(path: Path) -> tuple[list[dict], dict[str, str]]:
    """Читает проверенные профили для списка и для старта на выбранном шаге."""
    try:
        profiles = json.loads(path.read_text(encoding="utf-8"))
        if not _valid_profiles(profiles):
            raise ValueError("Неверный формат профилей")
        return profiles, {}
    except FileNotFoundError:
        return _DEMO_PROFILES, {"X-Personas-Source": "demo"}
    except (OSError, ValueError, RecursionError):
        raise HTTPException(500, "Не удалось загрузить профили.") from None


def _initial_session(request: InitRequest, profiles: list[dict]) -> _Session:
    """Берет дату текущего шага и только завершенные покупки профиля."""
    if request.visit_index < 1:
        raise HTTPException(422, "Номер визита должен быть положительным.")
    if request.persona_id is None:
        if request.visit_index != 1:
            raise HTTPException(422, "Для выбора визита укажите профиль.")
        start = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
        return _Session(0, 1, start, train_cutoff=start)

    profile = next((p for p in profiles if p["persona_id"] == request.persona_id), None)
    if profile is None:
        raise HTTPException(404, "Профиль не найден.")
    visits = sorted(
        (v for v in profile["visits"] if v["visit_index"] <= request.visit_index),
        key=lambda v: v["visit_index"],
    )
    if not visits or visits[-1]["visit_index"] != request.visit_index:
        raise HTTPException(404, "Визит не найден.")
    try:
        dates = [pd.Timestamp(v["timestamp"]).as_unit("ns") for v in visits]
    except (ValueError, OverflowError) as error:
        raise HTTPException(500, "Дата визита вне допустимого диапазона.") from error
    history = []
    for i, visit in enumerate(visits[:-1]):
        gap_ns = dates[i + 1].value - dates[i].value
        if gap_ns <= 0:
            raise HTTPException(500, "Нарушена хронология визитов.")
        days = gap_ns / pd.Timedelta(days=1).value
        history.append(_Visit(visit["visit_index"], dates[i], visit["items"], days))
    return _Session(
        profile["user_client_id"], request.visit_index, dates[-1], train_cutoff=dates[-1], history=history
    )


def _next_date(date: pd.Timestamp, days: int) -> pd.Timestamp:
    """Проверяет границу времени, которую поддерживает матрица признаков."""
    try:
        return (date + pd.Timedelta(days=days)).as_unit("ns")
    except (ValueError, OverflowError) as error:
        raise HTTPException(422, "Дата следующего визита вне допустимого диапазона.") from error


def _configured_presets(profiles: list[dict]) -> dict[str, dict]:
    """Проверяет пару U1 до разрешения покупки SKU, которых нет в демокаталоге."""
    result: dict[str, dict] = {}
    pair = []
    for profile in profiles:
        presets = profile.get("demo_presets", [])
        if not isinstance(presets, list):
            raise ValueError("Ожидается список пресетов.")
        for preset in presets:
            if not isinstance(preset, dict) or not _is_nonblank(preset.get("title")):
                raise ValueError("Не задано название пресета.")
            key = preset.get("preset_id")
            if key not in ("cold", "addition_1", "addition_2") or key in result:
                raise ValueError("Неверный или повторный идентификатор пресета.")
            result[key] = preset
            if key == "cold":
                if set(preset) != {"preset_id", "title", "init"} or preset["init"] != {}:
                    raise ValueError("У нового пользователя не должно быть истории.")
                continue
            if set(preset) != {"preset_id", "title", "init", "purchase"}:
                raise ValueError("Неверные поля пресета с добавкой.")
            start = _initial_session(InitRequest(**preset["init"]), profiles)
            order = _Order(**preset["purchase"])
            # Pydantic 1 также принимает список пар вместо JSON-объекта.
            if not all(isinstance(item, dict) for item in preset["purchase"]["items"]):
                raise ValueError("Позиции пресета должны быть объектами.")
            known = {item["sku"] for visit in start.history for item in visit.items}
            if (len(order.items) != 2 or order.days_passed < 1 or any(item.qty < 1 for item in order.items)
                    or order.items[0].sku not in known or order.items[1].sku in known
                    or not -(2**63) <= order.items[1].sku < 2**63):
                raise ValueError("Неверная покупка в пресете.")
            _next_date(start.date, order.days_passed)
            pair.append((preset["init"], order.days_passed, order.items[0], order.items[1].sku))
    if pair and (len(pair) != 2 or pair[0][:3] != pair[1][:3] or pair[0][3] == pair[1][3]):
        raise ValueError("Добавки должны отличаться при одной базе и одном интервале.")
    return result


def _preset_starts(profiles: list[dict], skus: pd.Index, demo: bool) -> Iterator[tuple[dict, int]]:
    """Для каждого профиля выбирает первый визит после доступной покупки."""
    for profile in profiles:
        visits = sorted(profile["visits"], key=lambda visit: visit["visit_index"])
        for previous, current in zip(visits, visits[1:]):
            base = next((row["sku"] for row in previous["items"] if demo or row["sku"] in skus), None)
            if base is not None:
                yield {"persona_id": profile["persona_id"], "visit_index": current["visit_index"]}, base
                break


def _presets(profiles: list[dict], catalog: pd.DataFrame, demo: bool) -> dict[str, dict]:
    """Использует добавки U1, а при их отсутствии выбирает два новых товара из каталога."""
    configured = _configured_presets(profiles)
    cold = {"preset_id": "cold", "title": "Новый пользователь", "init": {}}
    result = {"cold": configured.get("cold", cold)}
    skus = pd.Index(catalog["sku"])
    additions = [preset for key, preset in configured.items() if key != "cold"]
    for init, base in _preset_starts(profiles, skus, demo):
        start = _initial_session(InitRequest(**init), profiles)
        result.setdefault("regular", {"preset_id": "regular", "title": "Регулярные покупки", "init": init})
        if start.date.value + pd.Timedelta(days=7).value > pd.Timestamp.max.value:
            continue
        item = {"sku": base, "qty": 1}
        if "day_1" not in result:
            for days, title in ((1, "Через 1 день"), (7, "Через 7 дней")):
                key = f"day_{days}"
                result[key] = {"preset_id": key, "title": title, "init": init,
                               "purchase": {"items": [item], "days_passed": days}}
        if additions and (demo or all(row["sku"] in skus for p in additions for row in p["purchase"]["items"])):
            result.update(configured)
            break
        history = {row["sku"] for visit in start.history for row in visit.items}
        choices = catalog.loc[~catalog["sku"].isin(history), ["sku", "sku_name"]].head(2)
        if len(choices) == 2:
            for i, (sku, name) in enumerate(choices.itertuples(index=False, name=None), 1):
                key = f"addition_{i}"
                result[key] = {"preset_id": key, "title": f"База + {name}", "init": init,
                               "purchase": {"items": [item, {"sku": int(sku), "qty": 1}], "days_passed": 7}}
            break
    return result


def _preset_items(preset: dict, demo: bool) -> list[dict]:
    """Дополняет только копию покупки для сессии без полного каталога."""
    items = [item.copy() for item in preset["purchase"]["items"]]
    if demo and preset["preset_id"].startswith("addition_") and preset["title"].startswith("База + "):
        name = preset["title"].removeprefix("База + ")
        items[1]["sku_name"] = name
        product_type = " ".join(name.casefold().split()[:2])
        if product_type in _DEMO_ADDITION_CATEGORIES:
            items[1]["category"] = _DEMO_ADDITION_CATEGORIES[product_type]
    return items


def _demo_products(profiles: list[dict]) -> Iterator[dict]:
    """Перебирает позиции визитов и добавки из проверенной пары пресетов."""
    for profile in profiles:
        for visit in profile["visits"]:
            yield from visit["items"]
    try:
        presets = _configured_presets(profiles)
    except (ValueError, TypeError, HTTPException, OverflowError):
        # Ошибка пресета не мешает искать обычные товары профиля.
        return
    for preset in presets.values():
        if "purchase" in preset:
            yield _preset_items(preset, demo=True)[1]


def _train_events(data_dir: Path) -> pd.DataFrame:
    """Берет только события сессий train. Без разметки не обучается на общей истории."""
    events_path = data_dir / "events_sessionized.parquet"
    meta_path = data_dir / "sessions_meta.parquet"
    if not events_path.exists() or not meta_path.exists():
        return pd.DataFrame(columns=[*CONTRACT_SCHEMAS["events_sessionized"], "visit_deadline"])
    events = pd.read_parquet(events_path)
    meta = pd.read_parquet(meta_path)
    validate_contract(meta, "sessions_meta")
    keys = ["session_id", "user_client_id"]
    train = meta.loc[meta["split"] == "train", keys]
    selected = events.merge(train, on=keys, how="inner", validate="many_to_one")
    selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True).dt.tz_localize(None)
    selected["visit_deadline"] = visit_deadlines(selected, selected["timestamp"])
    return selected.sort_values("visit_deadline", kind="stable", ignore_index=True)


def _past_interest(events: pd.DataFrame, session: _Session) -> pd.DataFrame:
    """Источником покупок остается профиль. Из журнала переносим только прошлый интерес."""
    past = events.loc[
        (events["timestamp"] < pd.Timestamp(session.train_cutoff.value))
        & events["action_type"].isin(["view", "click", "favorite", "search"])
        & events["is_cart_add"].eq(0)
    ].copy()
    if past.empty:
        return past
    visits = session.history
    starts = pd.DatetimeIndex([pd.Timestamp(visit.date.value) for visit in visits])
    positions = starts.searchsorted(past["timestamp"], side="right")
    # У визитов до начала пресета свои номера, не пересекающиеся с виртуальными.
    before = positions == 0
    numbers = pd.Series([0, *(visit.number for visit in visits)]).to_numpy()[positions]
    numbers[before] = -1 - past["session_id"][before].factorize()[0]
    past["session_id"] = numbers
    past["user_client_id"] = session.user_id
    return past


def _explanation_features(features: pd.DataFrame, interest: pd.DataFrame | None) -> pd.DataFrame:
    """Уточняет тип действия для текста карточки, сохраняя признаки ранжировщика."""
    if interest is None or interest.empty:
        return features
    counts = {}
    for action in ("favorite", "click", "view"):
        by_sku = interest.loc[interest["action_type"] == action, "sku"].value_counts()
        counts[f"feat_u2s_{action}_count"] = features["sku"].map(by_sku).fillna(0).astype("int64")
    return features.assign(**counts)


def create_app(frontend_dir: Path, personas_path: Path) -> FastAPI:
    """Создает приложение с указанным фронтендом и файлом профилей."""
    application = FastAPI()
    data_dir = personas_path.parent
    sessions: dict[str, _Session] = {}
    lock = Lock()

    @cache
    def catalog_index() -> tuple[CatalogSearcher, str]:
        """Базовый каталог для рекомендаций и автоматического выбора добавок."""
        path = data_dir / "sku_catalog_clean.parquet"
        try:
            if not path.exists():
                demo = pd.DataFrame(_DEMO_CATALOG, columns=["sku", "sku_name", "category"])
                return CatalogSearcher(demo), "demo"
            return CatalogSearcher(pd.read_parquet(path)), "parquet"
        except (OSError, ValueError, TypeError) as error:
            raise HTTPException(500, "Не удалось загрузить каталог.") from error

    @cache
    def shopping_catalog() -> tuple[CatalogSearcher, str]:
        """Использует карточки из всех визитов только для поиска и ручной покупки."""
        index, source = catalog_index()
        if source != "demo":
            return index, source
        try:
            profiles, _ = _read_profiles(personas_path)
        except HTTPException:
            return index, source
        products = {row[0]: row for row in _DEMO_CATALOG}
        for item in _demo_products(profiles):
            sku = item["sku"]
            name, category = item.get("sku_name"), item.get("category")
            if sku in products or not -(2**63) <= sku < 2**63 or not _is_nonblank(name):
                continue
            if not _is_nonblank(category):
                category = "Без категории"
            # JSON допускает одиночные суррогаты, а HTTP-ответ в UTF-8 их не поддерживает.
            if re.search(r"[\ud800-\udfff]", name + category):
                continue
            products[sku] = (sku, name, category)
        if len(products) == len(_DEMO_CATALOG):
            return index, source
        return CatalogSearcher(pd.DataFrame(products.values(), columns=index.catalog.columns)), source

    @application.get("/api/catalog/search")
    def search_catalog(q: str, limit: int = Query(default=20, ge=0)) -> JSONResponse:
        """Ищет товары в справочнике U1."""
        index, source = shopping_catalog()
        return JSONResponse(index.search(q, limit), headers={"X-Catalog-Source": source})

    @application.get("/api/personas")
    def get_personas() -> JSONResponse:
        """Отдает профили из файла или демонстрационный набор."""
        profiles, headers = _read_profiles(personas_path)
        try:
            return JSONResponse(profiles, headers=headers)
        except (ValueError, RecursionError):
            raise HTTPException(500, "Не удалось загрузить профили.") from None

    def available_presets(profiles: list[dict]) -> dict[str, dict]:
        """Переводит ошибки конфигурации в ответ сервера без внутренних данных."""
        index, source = catalog_index()
        try:
            return _presets(profiles, index.catalog, demo=source == "demo")
        except (ValueError, TypeError, HTTPException, OverflowError) as error:
            raise HTTPException(500, "Неверная конфигурация пресетов.") from error

    @application.get("/api/presets")
    def get_presets() -> JSONResponse:
        """Показывает параметры сценариев, не открывая сессий."""
        profiles, headers = _read_profiles(personas_path)
        presets = available_presets(profiles)
        try:
            return JSONResponse(list(presets.values()), headers=headers)
        except (ValueError, RecursionError) as error:
            raise HTTPException(500, "Не удалось загрузить пресеты.") from error

    @cache
    def load_artifacts() -> tuple[pd.DataFrame, CartRanker, str]:
        """Читает данные и веса один раз из доверенной локальной папки."""
        path = data_dir / "cart_ranker.pkl"
        try:
            train = _train_events(data_dir)
            has_weights = path.exists()
            ranker = CartRanker.load(path) if has_weights else CartRanker.time_decay()
        except Exception as error:
            raise HTTPException(500, "Не удалось загрузить данные или модель.") from error
        return train, ranker, path.name if has_weights else "demo"

    @lru_cache(maxsize=8)
    def profile_events(user_id: int | str) -> pd.DataFrame | None:
        """Для подсчета визитов нужны все типы событий владельца профиля."""
        path = data_dir / "events_sessionized.parquet"
        if not path.exists():
            return None
        try:
            source = ds.dataset(path, format="parquet")
            owner = ds.field("user_client_id").cast("string") == str(user_id)
            table = source.to_table(columns=CONTRACT_SCHEMAS["events_sessionized"], filter=owner)
            events = table.to_pandas().astype(_EVENT_DTYPES)
            events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True).dt.tz_localize(None)
            return events
        except (OSError, ValueError, TypeError, OverflowError) as error:
            raise HTTPException(500, "Не удалось загрузить историю профиля.") from error

    @lru_cache(maxsize=8)
    def feature_store(end: int, demo_rows: _CatalogRows | None) -> tuple[FeatureStore, bool, pd.DataFrame]:
        """Переиспользует статистику при совпадении среза train и карточек товаров."""
        train, _, _ = load_artifacts()
        index, _ = catalog_index()
        catalog = index.catalog if demo_rows is None else pd.DataFrame(demo_rows, columns=index.catalog.columns)
        past = train.iloc[:end]
        # При отсутствии покупок U2 заполняет выдачу товарами из справочника.
        purchases = past.loc[past["is_cart_add"] == 1, "sku"]
        has_popularity = bool(purchases.isin(catalog["sku"]).any())
        return FeatureStore().fit(past, catalog), has_popularity, catalog

    def recommend(session: _Session) -> _Recommendations:
        """Строит признаки и выдачу для текущей даты без изменения состояния сессии."""
        index, source = catalog_index()
        train, ranker, model_source = load_artifacts()
        try:
            cutoff = pd.Timestamp(session.train_cutoff.value)
            end = train["visit_deadline"].searchsorted(cutoff, side="left")
            demo_rows = session.history_catalog(index.catalog) if source == "demo" else None
            store, has_popularity, catalog = feature_store(int(end), demo_rows)
            events = session.model_events(catalog)
            # Как у U1, в матрице время без часового пояса, приведенное к UTC.
            features = store.build_online_features(events, pd.Timestamp(session.date.value), catalog)
            # В train могут остаться связи с товарами вне локального справочника.
            features = features.loc[features["sku"].isin(catalog["sku"])]
            # Внутри профиля считаем каждый завершенный шаг, даже если он пустой.
            visits = session.visits_before_profile + len(session.history)
            features = features.assign(feat_user_history_visits=visits)
            missing = {key: value for key, value in _RANKING_DEFAULTS.items() if key not in features}
            defaults = missing.copy() if ranker.include_exploration or ranker.resolve_substitutes else {}
            if ranker.model_type == "ml_boosting":
                for name in ranker.feature_cols_:
                    if name not in features:
                        defaults.setdefault(name, 0)
            if features.empty:
                predictions = pd.DataFrame(columns=CONTRACT_SCHEMAS["ranked_predictions_df"])
            else:
                predictions = ranker.predict_and_size(features.assign(**defaults) if defaults else features)
            explainer = CartExplainer(
                history=[visit.items for visit in session.history], has_popularity=has_popularity
            )
            signals = _explanation_features(features, session.interest)
            cart = explainer.format_cart_output(predictions, signals, catalog)
        except (ValueError, TypeError, RuntimeError, OverflowError) as error:
            raise HTTPException(500, "Не удалось рассчитать рекомендации.") from error
        headers = {
            "X-Catalog-Source": source,
            "X-Model-Source": model_source,
            "X-Train-Source": "empty" if end == 0 else "train",
            "X-Features-Source": "partial" if missing or defaults else "full",
            "X-History-Source": "events" if session.interest is not None else "purchases",
        }
        if defaults:
            headers["X-Feature-Defaults"] = ",".join(defaults)
        # Сам факт поиска еще не означает, что U2 нашел персональные товары.
        personal = (
            features["source_habit"].eq(1)
            | features["source_search"].eq(1)
            | collaborative_candidates(features)
        )
        return _Recommendations(cart, headers, ranker.model_type, not personal.any())

    def purchase_coverage(before: _Session, items: list[dict]) -> float:
        """Сравнивает уникальные товары покупки с черновиком, доступным до нее."""
        purchased = {item["sku"] for item in items}
        draft = {item["sku"] for item in recommend(before).cart["draft"]}
        return len(purchased & draft) / len(purchased)

    def session_response(session_id: str, session: _Session, hit_rate: float = 0.0) -> JSONResponse:
        """Сохраняет состояние только после успешной сериализации выдачи."""
        result = recommend(session)
        cart = result.cart
        payload = {
            "playground_session_id": session_id,
            "visit_number": session.number,
            "current_virtual_date": session.date.isoformat(),
            "history_summary": [visit.summary() for visit in session.history],
            **cart,
            "model_telemetry": {
                "model_version": result.model_version,
                "draft_size": len(cart["draft"]),
                "is_cold_start": result.is_cold_start,
                "last_visit_hit_rate": hit_rate,
            },
        }
        try:
            response = JSONResponse(payload, headers=result.headers)
        except (ValueError, TypeError, RecursionError, OverflowError) as error:
            raise HTTPException(500, "Не удалось сформировать ответ о сессии.") from error
        session.draft_skus = {int(row["sku"]) for row in cart["draft"]}
        sessions[session_id] = session
        return response

    @application.post("/api/session/init")
    def init_session(request: InitRequest | PresetRequest) -> JSONResponse:
        """Запускает сессию по preset_id или по persona_id и visit_index.

        В explore попадают дополнительные рекомендации, включая знакомые товары
        вне черновика. Сценарии для запуска по preset_id доступны в GET /api/presets.
        """
        profiles = []
        preset = {}
        if isinstance(request, PresetRequest):
            if not request.preset_id.strip():
                raise HTTPException(422, "Укажите идентификатор пресета.")
            profiles, _ = _read_profiles(personas_path)
            preset = available_presets(profiles).get(request.preset_id)
            if preset is None:
                raise HTTPException(404, "Пресет не найден.")
            request = InitRequest(**preset["init"])
        elif request.persona_id is not None:
            profiles, _ = _read_profiles(personas_path)
        session = _initial_session(request, profiles)
        if request.persona_id is not None:
            events = profile_events(session.user_id)
            if events is not None:
                first = session.history[0].date if session.history else session.date
                earlier = events["timestamp"] < pd.Timestamp(first.value)
                session.visits_before_profile = int(events.loc[earlier, "session_id"].nunique())
                session.interest = _past_interest(events, session)
        with lock:
            hit_rate = 0.0
            if "purchase" in preset:
                _, source = catalog_index()
                items = _preset_items(preset, demo=source == "demo")
                hit_rate = purchase_coverage(session, items)
                session = session.after_purchase(items, preset["purchase"]["days_passed"])
            elif session.history and session.history[-1].items:
                hit_rate = purchase_coverage(session.before_last_visit(), session.history[-1].items)
            return session_response(uuid4().hex, session, hit_rate)

    @application.post("/api/session/purchase")
    def purchase(request: PurchaseRequest) -> JSONResponse:
        """Фиксирует покупку на прежнюю дату и выдает прогноз для следующего визита."""
        session_id = request.playground_session_id
        if not session_id or not request.items:
            raise HTTPException(422, "Укажите идентификатор сессии и непустую корзину.")
        if request.days_passed < 1 or any(item.qty < 1 for item in request.items):
            raise HTTPException(422, "Количество товара и число дней должны быть положительными.")
        with lock:
            current = sessions.get(session_id)
            if current is None:
                raise HTTPException(404, "Сессия не найдена.")
            quantities = {item.sku: item.qty for item in request.items}
            if len(quantities) != len(request.items):
                raise HTTPException(422, "Один товар указан несколько раз.")
            expected = request.expected_visit_number
            if expected is not None:
                if expected < 1:
                    raise HTTPException(422, "Номер визита должен быть положительным.")
                if expected != current.number:
                    return current.replay_purchase(expected, quantities, request.days_passed)
            skus = set(quantities)
            index, source = shopping_catalog()
            items = [dict(item) for item in request.items]
            if source == "demo":
                # Сохраняем карточку из истории при совпадении SKU у разных товаров.
                known = {item["sku"] for visit in current.history for item in visit.items}
                new = index.catalog.loc[index.catalog["sku"].isin(skus - known)]
                cards = {sku: {"sku_name": name, "category": category}
                         for sku, name, category in new.itertuples(index=False, name=None)}
                for item in items:
                    item.update(cards.get(item["sku"], {}))
                unknown = skus - known - cards.keys()
            else:
                unknown = skus.difference(index.catalog["sku"])
            if unknown:
                raise HTTPException(422, "Товар не найден.")
            next_session = current.after_purchase(items, request.days_passed)
            hit_rate = len(skus & current.draft_skus) / len(skus)
            response = session_response(session_id, next_session, hit_rate)
            if expected is not None:
                next_session.last_purchase_response = response
            return response

    application.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    return application


app = create_app(_ROOT / "frontend", _ROOT / "data" / "processed" / "personas_presets.json")
