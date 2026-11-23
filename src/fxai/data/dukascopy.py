from __future__ import annotations

import lzma
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

from fxai.config import Instrument, RAW_DIR


DUKASCOPY_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
DUKASCOPY_ALTERNATE_BASE_URL = "https://www.dukascopy.com/datafeed"
M1_RECORD = struct.Struct(">IIIIIf")


@dataclass(frozen=True)
class DownloadResult:
    date: date
    side: str
    path: Path
    downloaded: bool
    bytes_written: int


def iter_dates(start: date, end: date):
    """Yield dates in [start, end)."""
    current = start
    while current < end:
        yield current
        current += timedelta(days=1)


def m1_candle_url(instrument: Instrument, day: date, side: str, *, base_url: str = DUKASCOPY_BASE_URL) -> str:
    month_zero_based = day.month - 1
    return (
        f"{base_url}/{instrument.dukascopy_symbol}/"
        f"{day.year:04d}/{month_zero_based:02d}/{day.day:02d}/"
        f"{side.upper()}_candles_min_1.bi5"
    )


def raw_m1_path(instrument: Instrument, day: date, side: str) -> Path:
    return (
        RAW_DIR
        / "dukascopy"
        / instrument.symbol
        / f"{day.year:04d}"
        / f"{day.month:02d}"
        / f"{day.day:02d}"
        / f"{side.upper()}_candles_min_1.bi5"
    )


def download_m1_day(
    instrument: Instrument,
    day: date,
    side: str,
    *,
    overwrite: bool = False,
    timeout_seconds: int = 60,
    retry_attempts: int = 3,
) -> DownloadResult:
    side = side.upper()
    path = raw_m1_path(instrument, day, side)
    if path.exists() and not overwrite and path.stat().st_size > 0:
        try:
            read_m1_candles(path, instrument, day, side)
            return DownloadResult(day, side, path, downloaded=False, bytes_written=path.stat().st_size)
        except (lzma.LZMAError, EOFError, ValueError):
            path.unlink(missing_ok=True)

    headers = {"User-Agent": "audjpy-fx-analysis-ai/0.1"}
    response = _get_with_retry(
        [
            m1_candle_url(instrument, day, side),
            m1_candle_url(instrument, day, side, base_url=DUKASCOPY_ALTERNATE_BASE_URL),
        ],
        headers=headers,
        timeout_seconds=timeout_seconds,
        retry_attempts=retry_attempts,
    )
    response.raise_for_status()
    body = response.content
    if not body:
        raise ValueError(f"Empty response for {day} {side}")
    try:
        raw = lzma.decompress(body)
        if len(raw) % M1_RECORD.size:
            raise ValueError("Unexpected record length")
    except (lzma.LZMAError, EOFError, ValueError) as exc:
        raise ValueError(f"Invalid Dukascopy response for {day} {side}: {exc}") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    try:
        temp.write_bytes(body)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return DownloadResult(day, side, path, downloaded=True, bytes_written=len(body))


def _get_with_retry(
    urls: list[str],
    *,
    headers: dict[str, str],
    timeout_seconds: int,
    retry_attempts: int,
) -> requests.Response:
    """Try independent Dukascopy HTTP hostnames, then bounded backoff.

    Both hosts serve the same provider, so neither is guaranteed to bypass an outage.
    A 404 is not a successful empty candle file.
    """
    last_error: Exception | None = None
    for attempt in range(max(1, retry_attempts)):
        for url in urls:
            try:
                response = requests.get(url, headers=headers, timeout=timeout_seconds)
                response.raise_for_status()
                return response
            except requests.HTTPError as exc:
                last_error = exc
                status = exc.response.status_code if exc.response is not None else None
                if status not in {429, 500, 502, 503, 504}:
                    # Non-retryable errors must remain visible in diagnostics.
                    raise
                retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
                if retry_after:
                    try:
                        delay = min(120, max(0, int(retry_after)))
                    except ValueError:
                        try:
                            delay = min(120, max(0, (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()))
                        except (TypeError, ValueError, OverflowError):
                            delay = 0
                    if delay and attempt + 1 < retry_attempts:
                        time.sleep(delay)
            except requests.RequestException as exc:
                last_error = exc
        if attempt + 1 < retry_attempts:
            time.sleep(min(60, 5 * 2 ** attempt))
    if last_error is not None:
        raise last_error
    raise RuntimeError("No Dukascopy URL was attempted.")


def read_m1_candles(path: Path, instrument: Instrument, day: date, side: str) -> pd.DataFrame:
    side = side.lower()
    compressed = path.read_bytes()
    if not compressed:
        return _empty_m1_frame(side)

    raw = lzma.decompress(compressed)
    if len(raw) % M1_RECORD.size != 0:
        raise ValueError(f"Invalid Dukascopy candle file size: {path} ({len(raw)} bytes)")

    records = []
    day_start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    for offset in range(0, len(raw), M1_RECORD.size):
        seconds, open_, close, low, high, volume = M1_RECORD.unpack_from(raw, offset)
        records.append(
            {
                "timestamp": day_start + timedelta(seconds=seconds),
                f"open_{side}": open_ / instrument.price_scale,
                f"high_{side}": high / instrument.price_scale,
                f"low_{side}": low / instrument.price_scale,
                f"close_{side}": close / instrument.price_scale,
                f"volume_{side}": volume,
            }
        )

    return pd.DataFrame.from_records(records).sort_values("timestamp").reset_index(drop=True)


def load_or_download_m1_range(
    instrument: Instrument,
    start: date,
    end: date,
    *,
    overwrite: bool = False,
    timeout_seconds: int = 60,
    retry_attempts: int = 3,
    skip_errors: bool = False,
    skip_weekends: bool = True,
    progress_callback: Callable[[date, str], None] | None = None,
    error_callback: Callable[[date, str], None] | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    days = [day for day in iter_dates(start, end) if not (skip_weekends and day.weekday() >= 5)]
    if progress_callback and skip_weekends:
        for day in iter_dates(start, end):
            if day.weekday() >= 5:
                progress_callback(day, "weekend-skip")

    def fetch_day(day: date):
        side_frames = []
        for side in ("BID", "ASK"):
            result = download_m1_day(
                instrument, day, side, overwrite=overwrite,
                timeout_seconds=timeout_seconds, retry_attempts=retry_attempts,
            )
            side_frames.append(read_m1_candles(result.path, instrument, day, side))
        if side_frames[0].empty and side_frames[1].empty:
            return "empty", None
        if side_frames[0].empty or side_frames[1].empty:
            raise ValueError(f"Incomplete BID/ASK pair for {day}")
        merged = pd.merge(side_frames[0], side_frames[1], on="timestamp", how="inner", validate="one_to_one")
        if merged.empty:
            raise ValueError(f"No aligned BID/ASK rows for {day}")
        return "ok", merged

    frames_by_day = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_day, day): day for day in days}
        for future in as_completed(futures):
            day = futures[future]
            try:
                status, frame = future.result()
                if frame is not None:
                    frames_by_day[day] = frame
            except Exception as exc:
                if error_callback:
                    error_callback(day, f"{type(exc).__name__}: {exc}")
                if progress_callback:
                    progress_callback(day, "failed")
                if not skip_errors:
                    raise
            else:
                if progress_callback:
                    progress_callback(day, status)
    if not frames_by_day:
        return pd.DataFrame()
    return pd.concat([frames_by_day[day] for day in sorted(frames_by_day)], ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def _empty_m1_frame(side: str) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "timestamp",
            f"open_{side}",
            f"high_{side}",
            f"low_{side}",
            f"close_{side}",
            f"volume_{side}",
        ]
    )
