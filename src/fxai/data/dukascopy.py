from __future__ import annotations

import lzma
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from fxai.config import Instrument, RAW_DIR


DUKASCOPY_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
DUKASCOPY_HTTP_BASE_URL = "http://datafeed.dukascopy.com/datafeed"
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
    if path.exists() and not overwrite:
        return DownloadResult(day, side, path, downloaded=False, bytes_written=path.stat().st_size)

    headers = {"User-Agent": "audjpy-fx-analysis-ai/0.1"}
    response = _get_with_retry(
        [
            m1_candle_url(instrument, day, side),
            m1_candle_url(instrument, day, side, base_url=DUKASCOPY_HTTP_BASE_URL),
        ],
        headers=headers,
        timeout_seconds=timeout_seconds,
        retry_attempts=retry_attempts,
    )
    if response.status_code == 404:
        body = b""
    else:
        response.raise_for_status()
        body = response.content

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return DownloadResult(day, side, path, downloaded=True, bytes_written=len(body))


def _get_with_retry(
    urls: list[str],
    *,
    headers: dict[str, str],
    timeout_seconds: int,
    retry_attempts: int,
) -> requests.Response:
    last_error: Exception | None = None
    for url in urls:
        for attempt in range(retry_attempts):
            try:
                response = requests.get(url, headers=headers, timeout=timeout_seconds)
                if response.status_code in {429, 500, 502, 503, 504}:
                    response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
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
) -> pd.DataFrame:
    frames = []
    for day in iter_dates(start, end):
        if skip_weekends and day.weekday() >= 5:
            if progress_callback:
                progress_callback(day, "weekend-skip")
            continue
        if progress_callback:
            progress_callback(day, "start")
        side_frames = []
        try:
            for side in ("BID", "ASK"):
                result = download_m1_day(
                    instrument,
                    day,
                    side,
                    overwrite=overwrite,
                    timeout_seconds=timeout_seconds,
                    retry_attempts=retry_attempts,
                )
                side_frames.append(read_m1_candles(result.path, instrument, day, side))
        except Exception:
            if progress_callback:
                progress_callback(day, "failed")
            if skip_errors:
                continue
            raise

        if side_frames[0].empty and side_frames[1].empty:
            if progress_callback:
                progress_callback(day, "empty")
            continue

        merged = pd.merge(side_frames[0], side_frames[1], on="timestamp", how="outer")
        frames.append(merged)
        if progress_callback:
            progress_callback(day, "ok")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("timestamp").reset_index(drop=True)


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
