"""U1: очистка логов, временные выборки, реальные профили и поиск по SKU."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.contracts import validate_contract

ACTIONS = {"click", "favorite", "search", "to_cart", "view"}
EVENT_COLUMNS = ["user_client_id", "timestamp", "action_family", "action_type", "search_query", "sku", "is_cart_add"]
KEYS = ["session_id", "user_client_id"]
SESSION_GAP_MINUTES = 60
_EGG_NAME = re.compile(r"\bяйц[ао]\b")
_EGG_GRADE = re.compile(r"\b[cс][оo0]\b", re.IGNORECASE)
_MEASURE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(кг|мл|г|л)\b")
_AMOUNT = re.compile(r"\d+(?:\.\d+)?(?:мл|г|%)")


def _normalized_text(value: object) -> str:
    """Нормализация регистра, ё и пробелов без изменения смысла текста."""
    return "" if pd.isna(value) else " ".join(str(value).casefold().replace("ё", "е").split())


def _measure(match: re.Match) -> str:
    """Приводит величины к граммам и миллилитрам."""
    number = Decimal(match[1].replace(",", "."))
    if match[2] in {"кг", "л"}:
        number *= 1000
    unit = "г" if match[2] in {"кг", "г"} else "мл"
    return f"{format(number.normalize(), 'f')} {unit}"


def _is_preposition(match: re.Match) -> bool:
    """Отличает «со специями» от «СО, 10 шт» до приведения к нижнему регистру."""
    return match[0] in {"со", "Со"} and bool(re.match(r"\s+[а-яА-Я]", match.string[match.end():]))


def _semantic_text(value: object) -> str:
    """Канонизирует единицы массы/объема и пунктуацию, сохраняет числа и признаки."""
    text = _normalized_text(value)
    if _EGG_NAME.search(text):
        text = _normalized_text(_EGG_GRADE.sub(lambda m: m[0] if _is_preposition(m) else "с0", str(value)))
    text = _MEASURE.sub(_measure, text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"(\d)\s*шт(?:ук[аи]?)?\b", r"\1 шт", text)
    if _EGG_NAME.search(text):
        text = re.sub(r"\bяйцо\b", "яйца", text)
        text = re.sub(r"\b(курин|перепелин)ое\b", r"\1ые", text)
        text = re.sub(r"\bc([12])\b", r"с\1", text)
    return " ".join(re.findall(r"\d+(?:\.\d+)?\s*%|[\w]+(?:[.\-/][\w]+)*|[+×]", text)).replace(" %", "%")


def enrich_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    """Добавляет консервативную сигнатуру без бренда и стабильный semantic_group (int64).

    semantic_core — тип и первое слово названия без бренда; semantic_attributes —
    остальные токены, включая состав, жирность, сорт и фасовку. Совпадение означает
    кандидатов в субституты, не доказанную заменяемость. Синонимы не объединяются.
    U2 может перенести semantic_group в feat_sku_semantic_group. Пустое название
    получает индивидуальную сигнатуру SKU и не объединяется с другими товарами.
    """
    validate_contract(catalog, "sku_catalog_clean")
    if catalog["sku"].isna().any() or catalog["sku"].duplicated().any():
        raise ValueError("Каталог должен содержать уникальные непустые SKU.")
    result = catalog.copy()
    brands = result.get("brand", pd.Series("", index=result.index)).fillna("")
    types = result.get("type", pd.Series("", index=result.index)).fillna("")
    records = []
    for sku, name, category, brand, product_type in zip(result["sku"], result["sku_name"], result["category"], brands, types):
        text, brand_text = _semantic_text(name), _semantic_text(brand)
        if brand_text and brand_text != "нет бренда":
            text = (" " + text + " ").replace(" " + brand_text + " ", " ")
        tokens = text.split()
        core = " ".join(dict.fromkeys([*_semantic_text(product_type).split(), *tokens[:1]]))
        attributes = " ".join(sorted(tokens[1:]))
        signature = json.dumps([_normalized_text(category), core, attributes] if tokens else ["sku", int(sku)], ensure_ascii=False)
        group = int.from_bytes(hashlib.blake2b(signature.encode(), digest_size=8).digest(), "big") & ((1 << 63) - 1)
        records.append((core, attributes, signature, group))
    columns = ["semantic_core", "semantic_attributes", "semantic_signature", "semantic_group"]
    result[columns] = pd.DataFrame(records, columns=columns, index=result.index).astype({"semantic_group": "int64"})
    if result.groupby("semantic_group")["semantic_signature"].nunique().gt(1).any():
        raise ValueError("Обнаружена коллизия идентификаторов семантических групп.")
    return result


def inspect_raw_data(raw_data_dir: str | Path) -> pd.DataFrame:
    """Проверяет схемы, наличие пяти действий на каждой дате и непрерывность дат."""
    files = sorted((Path(raw_data_dir) / "user_actions_3_months").glob("date=*/action_type=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"Нет логов событий в {raw_data_dir}")
    records = []
    for path in files:
        with pq.ParquetFile(path) as parquet:
            required = {"user_id", "timestamp", "action_type", "search_query", "item_id"}
            if not required.issubset(parquet.schema_arrow.names):
                raise ValueError(f"Неполная схема событий: {path}")
            records.append({"path": path, "date": pd.Timestamp(path.parent.parent.name[5:]),
                            "action": path.parent.name[12:], "rows": parquet.metadata.num_rows})
    inventory = pd.DataFrame(records)
    coverage = inventory.groupby("date")["action"].agg(set)
    if not coverage.map(lambda actions: actions == ACTIONS).all():
        raise ValueError("Не на каждой дате есть все пять типов событий.")
    if not coverage.index.equals(pd.date_range(coverage.index.min(), coverage.index.max())):
        raise ValueError("В выгрузке пропущены даты: нельзя считать их отсутствием активности.")
    return inventory


def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Нормализует события; сохраняет поиски без SKU и товары вне справочника."""
    events = raw.rename(columns={"user_id": "user_client_id", "item_id": "sku"}).copy()
    for column in ("user_client_id", "sku"):
        values = pd.to_numeric(events[column], errors="coerce")
        events[column] = values.where(values.gt(0) & values.mod(1).eq(0)).astype("Int64")
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce", utc=True, format="mixed").dt.tz_localize(None).astype("datetime64[ns]")
    valid = events["user_client_id"].notna() & events["timestamp"].notna() & events["action_type"].isin(ACTIONS)
    valid &= events["action_type"].ne("to_cart") | events["sku"].notna()
    removed = int((~valid).sum())
    events = events.loc[valid].astype({"user_client_id": "int64", "action_type": "string", "search_query": "string"})
    events["action_family"] = events["action_type"]  # В исходной выгрузке отдельного семейства нет.
    events["is_cart_add"] = events["action_type"].eq("to_cart").astype("int8")
    events = events[EVENT_COLUMNS].reset_index(drop=True)
    events.attrs["removed_invalid_rows"] = removed
    return events


def load_raw_data(
    raw_data_dir: str | Path, sample_mod: int = 1, sample_rem: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Читает батчи; выбранная история целиком размещается в RAM. Возвращает также инвентарь файлов."""
    if type(sample_mod) is not int or type(sample_rem) is not int or not 0 <= sample_rem < sample_mod:
        raise ValueError("Нужно 0 <= sample_rem < sample_mod; параметры целые.")
    root = Path(raw_data_dir)
    inventory = inspect_raw_data(root)
    chunks = []
    sampled_rows = 0
    invalid_rows = 0
    for path in inventory["path"]:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(columns=["user_id", "timestamp", "action_type", "search_query", "item_id"], batch_size=250_000):
                users = batch.column("user_id").to_numpy(zero_copy_only=False)
                batch = batch.filter(users % sample_mod == sample_rem)
                if batch.num_rows:
                    sampled_rows += batch.num_rows
                    chunk = clean_events(batch.to_pandas())
                    invalid_rows += chunk.attrs["removed_invalid_rows"]
                    chunks.append(chunk)
    if not chunks:
        raise ValueError("Выборка пользователей пуста.")
    events = pd.concat(chunks, ignore_index=True)
    events.attrs = {"sampled_raw_rows": sampled_rows, "removed_invalid_rows": invalid_rows}
    return events, load_catalog(root), inventory


def load_catalog(raw_data_dir: str | Path) -> pd.DataFrame:
    """Читает полный справочник независимо от выборки пользователей."""
    catalog = pd.read_parquet(Path(raw_data_dir) / "product_information").rename(
        columns={"item_id": "sku", "name": "sku_name", "category_name": "category"})
    sku = pd.to_numeric(catalog["sku"], errors="coerce")
    catalog = catalog.loc[sku.gt(0) & sku.mod(1).eq(0)].copy()
    catalog["sku"] = sku.loc[catalog.index].astype("int64")
    catalog = catalog.drop_duplicates("sku").sort_values("sku", ignore_index=True)
    catalog["sku_name"] = catalog["sku_name"].astype("string").fillna("Товар " + catalog["sku"].astype(str))
    catalog["category"] = catalog["category"].astype("string").fillna("Без категории")
    return enrich_catalog(catalog)


def sessionize_events(events_df: pd.DataFrame, gap_minutes: float = SESSION_GAP_MINUTES) -> pd.DataFrame:
    """Размечает визиты по паузе строго больше порога; ID уникальны внутри прогона."""
    if not np.isfinite(gap_minutes) or gap_minutes <= 0:
        raise ValueError("Порог сессии должен быть положительным конечным числом.")
    events = events_df.sort_values(["user_client_id", "timestamp"], kind="stable", ignore_index=True).copy()
    gap = events.groupby("user_client_id", sort=False)["timestamp"].diff()
    events["session_id"] = (gap.isna() | gap.gt(pd.Timedelta(minutes=gap_minutes))).cumsum().astype("int64")
    # Сохраняем нестандартный таймаут и при выгрузке в Parquet.
    if gap_minutes != SESSION_GAP_MINUTES or "session_gap_minutes" in events:
        events["session_gap_minutes"] = gap_minutes
    return events


def visit_deadlines(events: pd.DataFrame, timestamps: pd.Series) -> pd.Series:
    """Момент таймаута для каждой строки. Визит завершен строго после него."""
    last = timestamps.groupby([events[key] for key in KEYS], observed=True, sort=False).transform("max")
    if "session_gap_minutes" in events:
        return last + pd.to_timedelta(events["session_gap_minutes"].fillna(SESSION_GAP_MINUTES), unit="m")
    return last + pd.Timedelta(minutes=SESSION_GAP_MINUTES)


def build_tables(
    events: pd.DataFrame, catalog: pd.DataFrame, *, val_start: str, test_start: str,
    observation_start: pd.Timestamp, observation_end: pd.Timestamp, gap_minutes: float = SESSION_GAP_MINUTES,
) -> dict[str, pd.DataFrame]:
    """Делит целые визиты по времени, исключая неопределенные визиты у границ.

    Train: начало < val_start, val: [val_start, test_start), test: >= test_start.
    Предыдущий визит должен завершиться вместе с таймаутом до границы split.
    Визиты в первом/последнем таймауте окна наблюдения тоже исключаются.
    """
    val_ts, test_ts = pd.Timestamp(val_start), pd.Timestamp(test_start)
    if not observation_start < val_ts < test_ts < observation_end:
        raise ValueError("Нужно observation_start < val_start < test_start < observation_end.")
    events = sessionize_events(events, gap_minutes)
    meta = events.groupby(KEYS, as_index=False).agg(
        session_start_ts=("timestamp", "min"), session_end_ts=("timestamp", "max"))
    meta["split"] = np.select([meta["session_start_ts"].lt(val_ts), meta["session_start_ts"].lt(test_ts)], ["train", "val"], default="test")
    timeout = pd.Timedelta(minutes=gap_minutes)
    deadline = meta["split"].map({"train": val_ts, "val": test_ts, "test": observation_end})
    safe = meta["session_start_ts"].ge(observation_start + timeout) & (meta["session_end_ts"] + timeout).lt(deadline)
    excluded = int((~safe).sum())
    meta = meta.loc[safe, [*KEYS, "session_start_ts", "split"]].reset_index(drop=True)
    events = events.loc[events["session_id"].isin(meta["session_id"])].reset_index(drop=True)
    meta.attrs["excluded_boundary_sessions"] = excluded
    targets = events.loc[events["is_cart_add"].eq(1), [*KEYS, "sku"]].drop_duplicates().astype({"sku": "int64"}).reset_index(drop=True)
    targets["target"] = np.int8(1)
    tables = {"events_sessionized": events, "sessions_meta": meta,
              "session_targets": targets, "sku_catalog_clean": catalog}
    for name, frame in tables.items():
        validate_contract(frame, name)
    return tables



def category_pair_statistics(sessions: pd.DataFrame, targets: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Считает пересечение визитов по неупорядоченным парам внутри категории на train.

    Совместное добавление имеет приоритет. При отсутствии общих визитов пересечение
    интервалов от первого до последнего добавления означает A–B–A или B–A–B.
    Одна смена товара не считается устойчивым чередованием.
    """
    train = sessions.loc[sessions["split"].eq("train"), [*KEYS, "session_start_ts"]]
    rows = targets.loc[targets["target"].eq(1), [*KEYS, "sku"]].drop_duplicates()
    rows = rows.merge(train, on=KEYS, validate="many_to_one")
    rows = rows.merge(catalog[["sku", "category", "semantic_signature"]], on="sku", validate="many_to_one")
    rows = rows.loc[rows["category"].notna() & rows["category"].ne("Без категории")]
    group = ["user_client_id", "category"]
    keys = [*group, "sku_a", "sku_b"]

    def pairs_of(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """Одна строка на пару разных SKU без зеркального повтора."""
        pairs = frame.merge(frame, on=by, suffixes=("_a", "_b"))
        return pairs.loc[pairs["sku_a"] < pairs["sku_b"]].copy()

    history = rows.groupby([*group, "sku"], as_index=False).agg(
        visits=("session_id", "size"), start=("session_start_ts", "min"), end=("session_start_ts", "max"),
        signature=("semantic_signature", "first"))
    pairs = pairs_of(history, group)
    visit = [*group, "session_id"]
    together = pairs_of(rows[[*visit, "sku"]], visit).groupby(keys).size().rename("both_visits")
    pairs = pairs.join(together, on=keys)
    pairs["both_visits"] = pairs["both_visits"].fillna(0).astype("int64")
    pairs["either_visits"] = pairs["visits_a"] + pairs["visits_b"] - pairs["both_visits"]
    pairs["cooccurrence"] = pairs["both_visits"] / pairs["either_visits"]
    pairs["same_signature"] = pairs["signature_a"].eq(pairs["signature_b"])
    overlap = pairs["start_a"].lt(pairs["end_b"]) & pairs["start_b"].lt(pairs["end_a"])
    pairs["relation"] = np.select([pairs["both_visits"].gt(0), overlap],
                                  ["joint", "alternating"], default="insufficient")
    return pairs[[*keys, "visits_a", "visits_b", "both_visits", "either_visits", "cooccurrence",
                  "same_signature", "relation"]].reset_index(drop=True)


def regular_cycles(history: pd.DataFrame) -> pd.DataFrame:
    """Ищет повторяющиеся SKU: >=4 интервала, >=21 дня истории, недавнее добавление.

    Передавать только обучающую историю. Последнее добавление должно быть не старше
    двух медианных интервалов к концу доступного обучающего периода.
    """
    history = history.sort_values(["user_client_id", "session_start_ts", "sku"])
    keys = ["user_client_id", "sku"]
    groups = history.groupby(keys)["session_start_ts"]
    intervals = groups.diff().dt.total_seconds().div(86400)
    cycles = history.assign(interval=intervals).groupby(keys)["interval"].agg(["count", "median", "mean", "std"])
    cycles["cv"] = cycles["std"] / cycles["mean"]
    cycles["span_days"] = (groups.max() - groups.min()).dt.total_seconds().div(86400)
    cycles["age_days"] = (history["session_start_ts"].max() - groups.max()).dt.total_seconds().div(86400)
    keep = cycles["count"].ge(4) & cycles["median"].between(3, 21) & cycles["cv"].le(.5)
    keep &= cycles["span_days"].ge(21) & cycles["age_days"].le(2 * cycles["median"])
    return cycles.loc[keep].sort_values(["cv", "count"], ascending=[True, False], kind="stable")


def build_item_to_item(train_targets: pd.DataFrame, catalog: pd.DataFrame,
                       min_support: int = 2) -> pd.DataFrame:
    """Разреженная матрица в виде списка ребер sku_a < sku_b.

    Передавать только завершенные обучающие визиты, например срез targets по train
    или прошлые to_cart из FeatureStore.fit. Бинарная матрица визит–SKU учитывает
    каждое добавление один раз. support — число общих визитов.
    """
    from scipy.sparse import csr_matrix

    if type(min_support) is not int or min_support < 2:
        raise ValueError("min_support должен быть целым числом >= 2.")
    rows = train_targets
    if "target" in rows:
        rows = rows.loc[rows["target"].eq(1)]
    rows = rows.loc[rows["sku"].isin(catalog["sku"]), [*KEYS, "sku"]]
    rows = rows.drop_duplicates()
    skus, sku_ids = np.unique(rows["sku"].to_numpy(dtype="int64"), return_inverse=True)
    visits = rows.groupby(KEYS, sort=False, observed=True).ngroup().to_numpy(dtype="int64")
    incidence = csr_matrix((np.ones(len(rows), dtype="int64"), (visits, sku_ids)),
                           shape=(rows[KEYS].drop_duplicates().shape[0], len(skus)))
    # Отбрасываем редкие пары в каждом блоке, не храним все совпадения сразу.
    by_sku = incidence.T.tocsr()
    frequency = np.diff(by_sku.indptr).astype("int64")
    blocks = []
    for start in range(0, len(skus), 256):
        counts = (by_sku[start:start + 256] @ incidence).tocoo()
        left = counts.row + start
        keep = (left < counts.col) & (counts.data >= min_support)
        if keep.any():
            blocks.append((left[keep], counts.col[keep], counts.data[keep]))
    if blocks:
        a, b, support = (np.concatenate(parts) for parts in zip(*blocks))
    else:
        a = b = support = np.array([], dtype="int64")
    cosine = support / np.sqrt(frequency[a].astype(float) * frequency[b])
    return pd.DataFrame({"sku_a": skus[a], "sku_b": skus[b], "support": support,
                         "visits_a": frequency[a], "visits_b": frequency[b],
                         "cosine": cosine}).sort_values(["sku_a", "sku_b"], ignore_index=True)


def item_neighbor_table(edges: pd.DataFrame) -> pd.DataFrame:
    """Соседи каждого SKU в порядке убывания связи. При равной связи первым идет меньший SKU."""
    pairs = edges[["sku_a", "sku_b", "cosine"]]
    reverse = pairs.rename(columns={"sku_a": "sku_b", "sku_b": "sku_a"})
    return pd.concat([pairs, reverse]).sort_values(
        ["sku_a", "cosine", "sku_b"], ascending=[True, False, True], ignore_index=True)


def item_to_item_index(edges: pd.DataFrame, top_k: int = 15) -> dict[int, list[tuple[int, float]]]:
    """Преобразует ребра в словарь sku -> [(neighbor_sku, cosine), ...]."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым.")
    neighbors = item_neighbor_table(edges).groupby("sku_a", sort=False).head(top_k)
    result: dict[int, list[tuple[int, float]]] = {}
    for sku, other, score in neighbors.itertuples(index=False, name=None):
        result.setdefault(int(sku), []).append((int(other), float(score)))
    return result


def build_demo_presets(personas: list[dict], train: pd.DataFrame,
                       catalog: pd.DataFrame) -> list[dict]:
    """Готовые тела init и purchase для U3, одинаковая база и разные добавки.

    Для purchase добавить playground_session_id и expected_visit_number из init.
    Используем один ранний шаг реального профиля и товары из каталога, которых
    нет в его истории. Добавки выбираем по популярности на предшествующих визитах.
    """
    presets = [{"preset_id": "cold", "title": "Новый пользователь", "init": {}}]
    if not personas or train.empty:
        return presets
    profile = personas[0]
    history: set[int] = set()
    train_end = train["session_start_ts"].max()
    for previous, current in zip(profile["visits"], profile["visits"][1:]):
        history.update(item["sku"] for item in previous["items"])
        current_ts = pd.Timestamp(current["timestamp"])
        if current_ts > train_end:
            break
        if not previous["items"]:
            continue
        base = previous["items"][0]["sku"]
        earlier = train.loc[train["session_start_ts"].lt(current_ts) & ~train["sku"].isin(history)]
        popularity = earlier.groupby("sku").size().sort_index().sort_values(ascending=False, kind="stable")
        # Для малой тестовой витрины используем остальные SKU справочника.
        choices = list(dict.fromkeys([*popularity.index, *sorted(set(catalog["sku"]) - history)]))
        if len(choices) < 2:
            continue
        init = {"persona_id": profile["persona_id"], "visit_index": current["visit_index"]}
        names = catalog.set_index("sku")["sku_name"]
        for i, sku in enumerate(choices[:2], 1):
            presets.append({"preset_id": f"addition_{i}", "title": f"База + {names[sku]}", "init": init.copy(),
                            "purchase": {"items": [{"sku": int(base), "qty": 1}, {"sku": int(sku), "qty": 1}],
                                         "days_passed": 7}})
        break
    return presets


def select_personas(
    sessions: pd.DataFrame, targets: pd.DataFrame, catalog: pd.DataFrame, count: int = 4,
) -> list[dict]:
    """Выбирает 3–5 профилей только по train; visits содержит сценарий хронологического воспроизведения.

    При прогнозе шага i сервер должен передавать только visits[:i-1]. Количество
    единиц в логах неизвестно: qty=1 обозначает присутствие SKU, не объем покупки.
    """
    if type(count) is not int or not 3 <= count <= 5:
        raise ValueError("Нужно от 3 до 5 профилей.")
    # Для демонстрации нельзя выдавать товары, отсутствующие в справочнике.
    # Реальные витрины targets/events при этом сохраняются без изменений.
    targets = targets.loc[targets["sku"].isin(catalog["sku"])]
    metadata = catalog.set_index("sku")[["sku_name", "category"]].to_dict("index")
    carts = targets.merge(sessions, on=KEYS, validate="many_to_one")
    train = carts.loc[carts["split"].eq("train")].sort_values(["user_client_id", "session_start_ts", "sku"])
    visits = train.groupby("user_client_id")["session_id"].nunique()
    times = train.groupby("user_client_id")["session_start_ts"]
    span = (times.max() - times.min()).dt.total_seconds().div(86400)
    frequency = train.groupby(["user_client_id", "sku"]).size().rename("count").reset_index()
    frequency["share"] = frequency["count"] / frequency["user_client_id"].map(visits)
    core = frequency.loc[frequency["share"].ge(.5)].groupby("user_client_id").size()
    core = core.loc[(core.index.map(visits).to_numpy() >= 5) & (core.index.map(span).to_numpy() >= 14)].sort_values(ascending=False, kind="stable")
    cycles = regular_cycles(train)
    categories = train.merge(catalog[["sku", "category"]], on="sku", how="left", validate="many_to_one")
    category_counts = categories.groupby(["user_client_id", "category"]).size()
    category_share = category_counts / train.groupby("user_client_id").size().reindex(category_counts.index, level=0)
    users = category_share.index.get_level_values(0)
    category_share = category_share.loc[(users.map(visits).to_numpy() >= 4) & (users.map(span).to_numpy() >= 14)]
    category_share = category_share.loc[category_share.ge(.6)].sort_values(ascending=False, kind="stable")
    choices: list[tuple[int, str, str]] = []

    def add_choice(user: int, title: str, description: str) -> None:
        if user not in [entry[0] for entry in choices] and len(choices) < count:
            choices.append((int(user), title, description))

    for row in cycles.head(100).itertuples():
        user, sku = row.Index
        add_choice(user, "Регулярное повторение товара", f"На train SKU {sku}: {int(row.count) + 1} добавлений за {row.span_days:.0f} дней, медиана интервала {row.median:.1f} дня, CV {row.cv:.2f}.")
        if choices:
            break
    for user, size in core.items():
        if user not in [entry[0] for entry in choices]:
            add_choice(user, "Устойчивое ядро корзины", f"На train {size} SKU встречаются минимум в половине из {visits[user]} корзин.")
            break
    for (user, category), share in category_share.items():
        if user not in [entry[0] for entry in choices]:
            add_choice(user, "Устойчивое предпочтение категории", f"На train категория «{category}» составляет {share:.0%} товарных позиций.")
            break
    for user in visits.loc[visits.between(2, 3)].index:
        if user not in [entry[0] for entry in choices]:
            add_choice(user, "Короткая наблюдаемая история", f"На train только {visits[user]} визита с добавлениями; профиль для демонстрации малого объема истории.")
            break
    for user, size in core.items():
        add_choice(user, "Повторяющееся ядро корзины", f"На train {size} SKU встречаются минимум в половине из {visits[user]} корзин.")
        if len(choices) == count:
            break
    if len(choices) < count:
        raise ValueError(f"Для {count} реальных профилей недостаточно истории; найдено {len(choices)}.")
    result = []
    for user, title, description in choices:
        user_sessions = sessions.loc[sessions["user_client_id"].eq(user)].sort_values("session_start_ts")
        user_targets = targets.loc[targets["user_client_id"].eq(user)].groupby("session_id")["sku"].agg(list).to_dict()
        profile_visits = []
        previous = None
        for index, row in enumerate(user_sessions.itertuples(index=False), 1):
            current = row.session_start_ts
            profile_visits.append({"visit_index": index, "timestamp": current.isoformat(),
                                   "days_since_prev": 0 if previous is None else (current - previous).total_seconds() / 86400,
                                   "items": [{"sku": int(sku), "qty": 1, **metadata[sku]} for sku in sorted(user_targets.get(row.session_id, []))]})
            previous = current
        result.append({"persona_id": f"user_{user}", "title": title, "description": description,
                       "user_client_id": user, "visits": profile_visits})
    result[0]["demo_presets"] = build_demo_presets(result, train, catalog)
    return result


def save_artifacts(tables: dict[str, pd.DataFrame], personas: list[dict], processed_data_dir: str | Path) -> None:
    """Сохраняет четыре Parquet-таблицы и JSON реальных профилей по п. 3.1."""
    output = Path(processed_data_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        validate_contract(frame, name)
        frame.to_parquet(output / f"{name}.parquet", index=False)
    (output / "personas_presets.json").write_text(json.dumps(personas, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_data_pipeline(raw_data_dir: str, processed_data_dir: str, **kwargs) -> None:
    """Полный ETL; kwargs: sample_mod/rem, gap_minutes, val_start, test_start, persona_count.

    По умолчанию все пользователи, порог 60 мин, val с 2024-05-01, test с 2024-05-16.
    Для локального запуска на группе пользователей: sample_mod=100, sample_rem=17.
    """
    allowed = {"sample_mod", "sample_rem", "gap_minutes", "val_start", "test_start", "persona_count"}
    if kwargs.keys() - allowed:
        raise TypeError(f"Неизвестные параметры: {sorted(kwargs.keys() - allowed)}")
    events, catalog, inventory = load_raw_data(raw_data_dir, kwargs.get("sample_mod", 1), kwargs.get("sample_rem", 0))
    tables = build_tables(events, catalog, val_start=kwargs.get("val_start", "2024-05-01"),
                          test_start=kwargs.get("test_start", "2024-05-16"), gap_minutes=kwargs.get("gap_minutes", SESSION_GAP_MINUTES),
                          observation_start=inventory["date"].min(), observation_end=inventory["date"].max() + pd.Timedelta(days=1))
    personas = select_personas(tables["sessions_meta"], tables["session_targets"], catalog, kwargs.get("persona_count", 4))
    save_artifacts(tables, personas, processed_data_dir)
    train = tables["sessions_meta"].loc[lambda m: m["split"].eq("train"), KEYS]
    train_targets = tables["session_targets"].merge(train, on=KEYS, validate="many_to_one")
    graph = build_item_to_item(train_targets, catalog)
    graph.to_parquet(Path(processed_data_dir) / "item_to_item.parquet", index=False)


class CatalogSearcher:
    """Базовый индекс нормализованных названий, категорий, брендов и SKU; все слова запроса обязательны."""

    def __init__(self, catalog_df: pd.DataFrame) -> None:
        """Проверяет каталог и один раз подготавливает поисковые строки."""
        validate_contract(catalog_df, "sku_catalog_clean")
        if catalog_df["sku"].isna().any() or catalog_df["sku"].duplicated().any():
            raise ValueError("Каталог должен содержать уникальные непустые SKU.")
        self.catalog = catalog_df.sort_values("sku", kind="stable", ignore_index=True).copy()
        self.names = self.catalog["sku_name"].map(self._normalize).astype("string")
        text = self.catalog["sku"].astype("string").str.cat(self.names, sep=" ")
        for column in ("category", "brand"):
            if column in self.catalog:
                text = text.str.cat(self.catalog[column].map(self._normalize), sep=" ")
        self.index = text
        # Код считываем из исходного названия. Категория может быть единственным
        # признаком, что «Куриные СО» относятся к яйцам.
        self.graded_eggs: set[int] = set()
        self.other_codes: dict[str, set[int]] = {}
        for row, name in self.catalog["sku_name"].items():
            for match in _EGG_GRADE.finditer(str(name)):
                if _is_preposition(match):
                    continue
                if _EGG_NAME.search(self.index.at[row]):
                    self.graded_eggs.add(row)
                else:
                    self.other_codes.setdefault(match[0].casefold(), set()).add(row)

    @staticmethod
    def _normalize(value: object) -> str:
        """Сохраняет число и единицу как один фрагмент для поиска."""
        text = _normalized_text(value)
        text = _MEASURE.sub(lambda match: _measure(match).replace(" ", ""), text)
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
        text = re.sub(r"(?<=\d)\s+%", "%", text)
        return re.sub(r"\bяйцо\b", "яйца", text)

    def _matches(self, text: str) -> tuple[pd.Index, str]:
        """Все строки для нормализованного запроса и его форма для сортировки."""
        matches = self.index
        words = text.split()
        # Длинный фрагмент обычно сильнее сужает выдачу по полному справочнику.
        for word in sorted(set(words), key=lambda word: (-len(word), word)):
            if _EGG_GRADE.fullmatch(word):
                rows = self.graded_eggs
                if len(words) > 1:
                    # У соуса СО и С0 остаются разными кодами.
                    rows = rows.union(self.other_codes.get(word, ()))
                found = pd.Series(matches.index.isin(rows), index=matches.index)
                if word == "со":
                    phrase = re.search(r"\bсо [а-я]+", text)
                    if phrase:
                        found |= matches.str.contains(phrase[0], regex=False)
            elif _AMOUNT.fullmatch(word):
                found = matches.str.contains(rf"(?:^|[^0-9.]){re.escape(word)}(?:$|[^а-я0-9])")
            else:
                found = matches.str.contains(word, regex=False)
            # Без прямых совпадений пробуем именительный падеж («колбасу», «колбаса»).
            if not found.any() and re.fullmatch(r"[а-я]{3,}[ую]", word):
                noun = word[:-1] + ("а" if word.endswith("у") else "я")
                # У PyArrow границы слова по умолчанию учитывают только ASCII.
                found = matches.str.contains(rf"(?:^|[^а-я]){noun}(?:$|[^а-я])", regex=True)
                words = [noun if part == word else part for part in words]
            matches = matches.loc[found]
            if matches.empty:
                break
        return matches.index, " ".join(words)

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Возвращает JSON-совместимые sku/sku_name/category с приоритетом точного SKU и названия."""
        if not isinstance(query, str) or type(limit) is not int or limit < 0:
            raise ValueError("Ожидается строка query и неотрицательное целое число limit.")
        text = self._normalize(query)
        if not text or limit == 0:
            return []
        rows, text = self._matches(text)
        if rows.empty:
            return []
        found = self.catalog.loc[rows, ["sku", "sku_name", "category"]].copy()
        found["priority"] = (found["sku"].astype(str).eq(text).astype(int) * 3
                             + self.names.loc[rows].eq(text).astype(int) * 2
                             + self.names.loc[rows].str.startswith(text).astype(int))
        return found.sort_values(["priority", "sku"], ascending=[False, True]).head(limit).drop(columns="priority").to_dict("records")


def _match_queries(searches: pd.DataFrame, first: pd.DataFrame, searcher: CatalogSearcher) -> pd.DataFrame:
    """Связывает запрос без SKU с возможными товарами того же пользователя.

    Как в поиске по каталогу, нужны все фрагменты запроса. Для статистики
    проверяем совпадение без обрезки выдачи. Один запрос может подойти нескольким SKU.
    """
    searches = searches.copy()
    searches["query"] = searches["search_query"].map(searcher._normalize)
    searches = searches.loc[searches["query"].ne(""), [*KEYS, "timestamp", "action_type", "query"]]
    # Сопоставляем каждый запрос один раз, затем восстанавливаем кратность событий.
    keys = ["user_client_id", "query"]
    products = first.groupby("user_client_id")["sku"].agg(list).to_dict()
    matches = []
    for query, group in searches.groupby("query", sort=False):
        rows, _ = searcher._matches(query)
        skus = set(searcher.catalog.loc[rows, "sku"])
        for user in group["user_client_id"].unique():
            matches.extend((user, query, sku) for sku in products.get(user, []) if sku in skus)
    if not matches:
        return searches.iloc[:0].drop(columns="query").assign(sku=np.int64(0))
    return searches.merge(pd.DataFrame(matches, columns=[*keys, "sku"]), on=keys).drop(columns="query")


def interest_before_first_add(
    events: pd.DataFrame, sessions: pd.DataFrame, searcher: CatalogSearcher,
) -> pd.DataFrame:
    """Считает интерес до первого добавления каждой пары пользователь–SKU на train.

    В *_count попадают только прошлые визиты. Сигналы внутри целевого визита
    до первого добавления хранятся отдельно и недоступны на момент прогноза.
    """
    train = sessions.loc[sessions["split"].eq("train"), [*KEYS, "session_start_ts"]]
    columns = [*KEYS, "sku", "timestamp"]
    adds = events.loc[events["is_cart_add"].eq(1), columns].merge(train, on=KEYS, validate="many_to_one")
    user_sku = ["user_client_id", "sku"]
    first = adds.sort_values("timestamp", kind="stable").drop_duplicates(user_sku).reset_index(drop=True)
    first = first.rename(columns={"timestamp": "first_add_ts", "session_id": "first_session_id"})
    first["sku"] = first["sku"].astype("int64")

    actions = ("view", "click", "favorite", "search")
    actions_in_train = events.loc[events["action_type"].isin(actions)].merge(train[KEYS], on=KEYS, validate="many_to_one")
    direct = actions_in_train.loc[actions_in_train["sku"].notna(), [*columns, "action_type"]]
    without_sku = actions_in_train["action_type"].eq("search") & actions_in_train["sku"].isna()
    queries = actions_in_train.loc[without_sku, [*KEYS, "timestamp", "action_type", "search_query"]]
    matches = _match_queries(queries, first, searcher)
    signals = pd.concat([direct, matches], ignore_index=True)
    linked = signals.merge(first, on=user_sku, validate="many_to_one")
    linked = linked.loc[linked["timestamp"].lt(linked["first_add_ts"])]
    same = linked["session_id"].eq(linked["first_session_id"])
    past = ~same & linked["timestamp"].lt(linked["session_start_ts"])
    for suffix, window in [("count", past), ("same_session_count", same)]:
        counts = linked.loc[window].groupby([*user_sku, "action_type"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=actions, fill_value=0).add_suffix("_" + suffix)
        first = first.join(counts, on=user_sku)
        first[counts.columns] = first[counts.columns].fillna(0).astype("int64")
    return first
