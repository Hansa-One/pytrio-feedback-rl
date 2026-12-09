"""Pinned, hash-audited daily partitions; no credentials or full-dataset download.

Prices/volume/amount are backward-adjusted source fields. ``raw_*`` fields are
unadjusted and must never be used to compute adjusted holding returns. Missing
quotes stay missing; the calendar, not available quotes, defines panel rows.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterator
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REVISION = "99a4b535bab2484e8794ecb50cab7e706fc5b975"
DATASET = "qusong0627/LightGBM_Alpha300"
ENDPOINT = f"https://modelscope.cn/api/v1/datasets/{DATASET}/repo"
CALENDAR_PATH = "2_base_sector/trading_calendar/trading_days.parquet"
FIELDS = ("open", "close", "volume", "amount", "raw_open", "raw_high", "raw_low", "raw_volume")
MAIN_BOARD_PATTERN = r"(?:60[0135]\d{3}\.SH|00[0123]\d{3}\.SZ)"
SCHEMA_VERSION = 1
_MARKET_SCHEMA = pa.schema([
    pa.field("date", pa.timestamp("ns")),
    pa.field("symbol", pa.string()),
    *(pa.field(name, pa.float64()) for name in FIELDS),
])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _schema(schema: pa.Schema) -> list[dict]:
    return [{"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in schema]


@contextmanager
def _lock(path: Path, *, shared: bool = False) -> Iterator[None]:
    with path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sync_write(path: Path, content: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _date(value: str | date, name: str) -> pd.Timestamp:
    if not isinstance(value, (str, date, datetime, pd.Timestamp)):
        raise ValueError(f"{name} must be an ISO date")
    if isinstance(value, str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)")
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc
    if pd.isna(result) or result.tzinfo is not None or result != result.normalize():
        raise ValueError(f"{name} must be a timezone-naive calendar date")
    return result


def _dates(values: pd.Series, context: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"missing dates in {context}")
    try:
        if pd.api.types.is_datetime64_any_dtype(values.dtype):
            result = pd.to_datetime(values)
        else:
            text = values.astype(str)
            if text.str.fullmatch(r"\d{8}").all():
                result = pd.to_datetime(text, format="%Y%m%d", errors="raise")
            else:
                # Numeric epochs are deliberately not guessed.
                if pd.api.types.is_numeric_dtype(values.dtype):
                    raise ValueError("unsupported numeric date encoding")
                result = pd.to_datetime(text, errors="raise")
        if result.dt.tz is not None:
            raise ValueError("timezone-aware dates")
        return result.dt.normalize()
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"invalid dates in {context}: {exc}") from exc


def _cached_source(cache: Path, source: str) -> tuple[Path, dict]:
    """A receipt commits a cached object; partial/unreceipted objects fail closed."""
    path = cache / REVISION / source
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = path.with_suffix(".parquet.sha256.json")
    with _lock(path.with_suffix(".parquet.lock")):
        if path.exists() or receipt_path.exists():
            if not path.is_file() or not receipt_path.is_file():
                raise ValueError(f"incomplete cache entry: {path}; remove this entry explicitly to download again")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (receipt.get("revision") != REVISION or receipt.get("path") != source
                    or receipt.get("sha256") != _sha256(path)
                    or receipt.get("bytes") != path.stat().st_size):
                raise ValueError(f"cache integrity failure: {path}")
            return path, receipt
        url = ENDPOINT + "?" + urlencode({"Revision": REVISION, "FilePath": source})
        with tempfile.TemporaryDirectory(prefix=".download-", dir=path.parent) as temporary:
            staged = Path(temporary) / "source.parquet"
            digest = hashlib.sha256()
            request = Request(url, headers={"User-Agent": "PyTRIO-Quant-Tutorial/1"})
            with urlopen(request, timeout=120) as response, staged.open("wb") as handle:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
                    digest.update(chunk)
                handle.flush()
                os.fsync(handle.fileno())
                expected_size = response.headers.get("Content-Length")
            if expected_size is not None and staged.stat().st_size != int(expected_size):
                raise ValueError(f"truncated source download: {source}")
            # Reject HTML/JSON error responses and truncated Parquet before caching.
            pq.ParquetFile(staged).schema_arrow
            receipt = {"revision": REVISION, "path": source, "sha256": digest.hexdigest(),
                       "bytes": staged.stat().st_size}
            staged_receipt = Path(temporary) / "receipt.json"
            _sync_write(staged_receipt, _json_bytes(receipt))
            os.replace(staged, path)
            os.replace(staged_receipt, receipt_path)
            _sync_directory(path.parent)
            return path, receipt


def _read_source(cache: Path, source: str, columns: list[str]) -> tuple[pd.DataFrame, dict]:
    path, receipt = _cached_source(cache, source)
    schema = pq.ParquetFile(path).schema_arrow
    missing = set(columns).difference(schema.names)
    if missing:
        raise ValueError(f"source schema missing {sorted(missing)}: {source}")
    frame = pq.ParquetFile(path).read(columns=columns).to_pandas()
    return frame, {**receipt, "schema": _schema(schema), "selected_columns": columns,
                   "selected_rows": len(frame)}


def _calendar(cache: Path) -> tuple[pd.DatetimeIndex, dict]:
    frame, source = _read_source(cache, CALENDAR_PATH, ["TradingDate", "IsTradingDay"])
    dates = _dates(frame["TradingDate"], CALENDAR_PATH)
    if dates.duplicated().any():
        raise ValueError("duplicate dates in trading calendar")
    flags = frame["IsTradingDay"].astype(str).str.lower()
    if not flags.isin(["true", "false", "0", "1"]).all():
        raise ValueError("invalid IsTradingDay values")
    sessions = pd.DatetimeIndex(dates[flags.isin(["true", "1"])]).sort_values()
    if sessions.empty:
        raise ValueError("trading calendar has no sessions")
    return sessions, source


def _partition(cache: Path, session: pd.Timestamp, kind: str) -> tuple[pd.DataFrame, dict]:
    columns = ["symbol", "time", *( ["open", "close", "volume", "amount"] if kind == "backward"
                                    else ["open", "high", "low", "volume"] )]
    source = f"1_kline_data/daily_{kind}/dt={session:%Y%m%d}/data.parquet"
    frame, metadata = _read_source(cache, source, columns)
    dates = _dates(frame["time"], source)
    if not dates.eq(session).all():
        raise ValueError(f"partition contains dates other than {session.date()}: {source}")
    frame = frame.loc[frame["symbol"].astype("string").str.fullmatch(MAIN_BOARD_PATTERN, na=False)].copy()
    if frame["symbol"].duplicated().any():
        raise ValueError(f"duplicate symbol observations: {source}")
    frame["date"] = session
    frame = frame.drop(columns="time")
    for field in columns[2:]:
        frame[field] = pd.to_numeric(frame[field], errors="raise").astype("float64")
        if np.isinf(frame[field].to_numpy()).any():
            raise ValueError(f"infinite {field} in {source}")
    if kind == "unadjusted":
        frame = frame.rename(columns={name: f"raw_{name}" for name in columns[2:]})
    metadata.update({"date": session.date().isoformat(), "main_board_rows": len(frame)})
    return frame, metadata


def prepare_data(cache: str | Path, output: str | Path, start: str | date,
                 end: str | date, workers: int = 6) -> Path:
    """Download only pinned calendar/daily partitions; return ``output/market.parquet``.

    ``start`` and ``end`` are inclusive dates. The manifest records the entire
    source session calendar, so callers can distinguish a truncated last week.
    Generation is staged; readers hold the output lock and verify its digest.
    A process crash between the two atomic replacements is detected, never
    silently accepted. Source receipts detect local corruption, not authenticity
    against a malicious source: first download trusts the pinned HTTPS endpoint.
    """
    first, last = _date(start, "start"), _date(end, "end")
    if first > last:
        raise ValueError("start must not exceed end")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    cache, output = Path(cache), Path(output)
    all_sessions, calendar_source = _calendar(cache)
    if first < all_sessions[0] or last > all_sessions[-1]:
        raise ValueError("requested range extends beyond the source trading calendar")
    sessions = all_sessions[(all_sessions >= first) & (all_sessions <= last)]
    if sessions.empty:
        raise ValueError("requested range contains no market sessions")
    jobs = [(session, kind) for session in sessions for kind in ("backward", "unadjusted")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: _partition(cache, *job), jobs))
    frames = []
    sources = [calendar_source]
    for position in range(0, len(results), 2):
        adjusted, adjusted_source = results[position]
        raw, raw_source = results[position + 1]
        frames.append(adjusted.merge(raw, on=["date", "symbol"], how="outer", validate="one_to_one"))
        sources.extend([adjusted_source, raw_source])
    frame = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("requested range contains no main-board observations")
    frame = frame.loc[:, ["date", "symbol", *FIELDS]]
    symbols = sorted(frame["symbol"].unique().tolist())
    table = pa.Table.from_pandas(frame, schema=_MARKET_SCHEMA, preserve_index=False)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
        staged = Path(temporary) / "market.parquet"
        pq.write_table(table, staged, compression="zstd")
        with staged.open("rb") as handle:
            os.fsync(handle.fileno())
        manifest = {
            "schema_version": SCHEMA_VERSION, "dataset": DATASET, "revision": REVISION,
            "requested": {"start": first.date().isoformat(), "end": last.date().isoformat()},
            "sessions": [day.date().isoformat() for day in sessions], "symbols": symbols,
            "calendar": {"path": CALENDAR_PATH,
                         "sessions": [day.date().isoformat() for day in all_sessions]},
            "universe_pattern": MAIN_BOARD_PATTERN, "fields": list(FIELDS),
            "units": {"prices": "CNY", "volume": "shares", "amount": "CNY 10000",
                      "raw_volume": "shares"},
            "adjustment": {"open,close,volume,amount": "daily_backward",
                           "raw_open,raw_high,raw_low,raw_volume": "daily_unadjusted"},
            "missing_observations": "NaN; never forward-filled",
            "sources": sources,
            "generated": {"file": "market.parquet", "sha256": _sha256(staged),
                          "bytes": staged.stat().st_size, "rows": len(frame),
                          "schema": _schema(table.schema)},
        }
        staged_manifest = Path(temporary) / "manifest.json"
        _sync_write(staged_manifest, _json_bytes(manifest))
        with _lock(output / ".market.lock"):
            os.replace(staged, output / "market.parquet")
            os.replace(staged_manifest, output / "manifest.json")
            _sync_directory(output)
    return output / "market.parquet"


def load_market(path: str | Path) -> dict[str, pd.DataFrame]:
    """Verify the generated Parquet against its adjacent manifest and align panels.

    The final loaded session alone never proves that its week has ended. A
    scorer without the full manifest calendar must see a subsequent session in
    another ISO week before labeling a weekly signal.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with _lock(path.parent / ".market.lock", shared=True):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("revision") != REVISION
                or manifest.get("dataset") != DATASET or manifest.get("fields") != list(FIELDS)):
            raise ValueError("unsupported market manifest")
        generated = manifest["generated"]
        if (generated["file"] != path.name or generated["sha256"] != _sha256(path)
                or generated["bytes"] != path.stat().st_size):
            raise ValueError("generated market integrity failure")
        table = pq.read_table(path)
        if (_schema(table.schema) != generated["schema"]
                or not table.schema.equals(_MARKET_SCHEMA, check_metadata=False)
                or table.num_rows != generated["rows"]):
            raise ValueError("generated market schema/row count mismatch")
        frame = table.to_pandas()
        sessions = pd.DatetimeIndex([_date(value, "session") for value in manifest["sessions"]], name="date")
        symbols = manifest["symbols"]
        calendar = pd.DatetimeIndex([_date(value, "calendar session") for value in manifest["calendar"]["sessions"]])
        if (sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique
                or not calendar.is_monotonic_increasing or not calendar.is_unique
                or not sessions.isin(calendar).all()
                or not symbols or any(not isinstance(symbol, str) or not re.fullmatch(MAIN_BOARD_PATTERN, symbol)
                                      for symbol in symbols)
                or symbols != sorted(set(symbols))):
            raise ValueError("invalid market axes")
        if (frame[["date", "symbol"]].isna().any().any()
                or frame.duplicated(["date", "symbol"]).any()
                or not frame["date"].isin(sessions).all()
                or not frame["symbol"].isin(symbols).all()
                or np.isinf(frame[list(FIELDS)].to_numpy()).any()):
            raise ValueError("invalid market observations")
        return {field: frame.pivot(index="date", columns="symbol", values=field).reindex(
            index=sessions, columns=pd.Index(symbols, name="symbol")) for field in FIELDS}
