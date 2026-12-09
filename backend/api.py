"""Локальный сервер веб-стенда и профилей поведения."""

import json
import re
from datetime import datetime
from math import isfinite
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles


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
            _demo_visit(1, "2026-10-01", 0, (101, 2), (102, 1)),
            _demo_visit(2, "2026-10-08", 7, (101, 2), (102, 1)),
        ],
    },
    {
        "persona_id": "demo-core",
        "title": "Привычное ядро корзины",
        "description": "Покупает знакомые товары, а остальные позиции меняет от визита к визиту.",
        "user_client_id": -2,
        "visits": [
            _demo_visit(1, "2026-10-02", 0, (201, 1), (202, 3)),
            _demo_visit(2, "2026-10-05", 3, (201, 1), (203, 1)),
        ],
    },
    {
        "persona_id": "demo-first",
        "title": "Первый заказ",
        "description": "В истории пока одна покупка.",
        "user_client_id": -3,
        "visits": [_demo_visit(1, "2026-10-03", 0, (301, 1), (302, 1))],
    },
]


def _is_integer(value: object, minimum: int | None = None) -> bool:
    """Проверяет целое число с указанной нижней границей."""

    return type(value) is int and (minimum is None or value >= minimum)


def _is_nonnegative_number(value: object) -> bool:
    """Проверяет конечное неотрицательное число."""

    return _is_integer(value, minimum=0) or (
        type(value) is float and isfinite(value) and value >= 0
    )


def _is_nonblank(value: object) -> bool:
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


def create_app(frontend_dir: Path, personas_path: Path) -> FastAPI:
    """Создает приложение с указанным фронтендом и файлом профилей."""
    application = FastAPI()

    @application.get("/api/personas")
    def get_personas() -> JSONResponse:
        """Отдает профили из файла или демонстрационный набор."""
        try:
            profiles = json.loads(personas_path.read_text(encoding="utf-8"))
            if not _valid_profiles(profiles):
                raise ValueError("Неверный формат профилей")
            response = JSONResponse(profiles)
        except FileNotFoundError:
            response = JSONResponse(_DEMO_PROFILES, headers={"X-Personas-Source": "demo"})
        except (OSError, ValueError, RecursionError):
            raise HTTPException(status_code=500, detail="Не удалось загрузить профили.") from None

        return response

    application.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    return application


app = create_app(_ROOT / "frontend", _ROOT / "data" / "processed" / "personas_presets.json")
