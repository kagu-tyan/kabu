from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.data.dukascopy import load_or_download_m1_range
from fxai.data.quality import build_quality_report
from fxai.data.resample import m1_to_m15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download AUD/JPY M1 data and build M15 dataset.")
    parser.add_argument("--start", required=True, help="Start date, inclusive. Example: 2026-11-16")
    parser.add_argument("--end", required=True, help="End date, exclusive. Example: 2026-11-18")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent days (1-8).")
    parser.add_argument("--overwrite", action="store_true", help="Download files again even if cached.")
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--skip-errors", action="store_true", help="Skip days that fail to download.")
    parser.add_argument("--include-weekends", action="store_true", help="Download Saturday/Sunday files too.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if start >= end:
        raise SystemExit("--start must be earlier than --end")

    download_status: list[dict[str, str]] = []
    download_errors: list[dict[str, str]] = []
    print(f"Loading {AUDJPY.symbol} M1 BID/ASK from Dukascopy: {start} to {end} (end exclusive)")
    m1 = load_or_download_m1_range(
        AUDJPY,
        start,
        end,
        overwrite=args.overwrite,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retry_attempts=args.retry_attempts,
        skip_errors=args.skip_errors,
        skip_weekends=not args.include_weekends,
        progress_callback=_make_progress_callback(download_status),
        error_callback=lambda day, error: download_errors.append({"date": str(day), "error": error}),
    )
    if m1.empty:
        print("No rows were loaded. This can happen on weekends or market holidays.")
        return 1

    m1_for_analysis = _drop_weekends(m1)
    m1_report = build_quality_report(
        _add_spread_columns(m1_for_analysis),
        expected_interval="1min",
        wide_spread_pips=10.0,
    )
    m15 = m1_to_m15(m1_for_analysis, AUDJPY)
    m15_report = build_quality_report(m15, expected_interval="15min", wide_spread_pips=10.0)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{AUDJPY.symbol}_M15_{start}_{end}.parquet"
    report_path = output_dir / f"{AUDJPY.symbol}_M15_{start}_{end}_quality.json"

    m15.to_parquet(data_path, index=False)
    report_path.write_text(
        json.dumps(
            {
                "instrument": AUDJPY.symbol,
                "start": str(start),
                "end_exclusive": str(end),
                "download_status": download_status,
                "download_errors": download_errors,
                "failed_days": [
                    item["date"] for item in download_status if item["status"] == "failed"
                ],
                "weekend_skipped_days": [
                    item["date"] for item in download_status if item["status"] == "weekend-skip"
                ],
                "m1": m1_report.to_dict(),
                "m15": m15_report.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for item in download_errors:
        print(f"FAILED DETAIL [{item['date']}]: {item['error']}", flush=True)
    print(f"M1 rows:  {len(m1):,}")
    print(f"M1 rows after weekend filter: {len(m1_for_analysis):,}")
    print(f"M15 rows: {len(m15):,}")
    print(f"Saved data:   {data_path}")
    print(f"Saved report: {report_path}")
    print(
        "M15 spread pips median/max: "
        f"{m15_report.spread_pips_median:.3f}/{m15_report.spread_pips_max:.3f}"
    )
    return 0


def _add_spread_columns(df):
    data = df.copy()
    if "close_ask" in data.columns and "close_bid" in data.columns:
        data["spread"] = data["close_ask"] - data["close_bid"]
        data["spread_pips"] = data["spread"] / AUDJPY.pip_size
    return data


def _drop_weekends(df):
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    return data[data["timestamp"].dt.dayofweek < 5].reset_index(drop=True)


def _make_progress_callback(records: list[dict[str, str]]):
    def callback(day: date, status: str) -> None:
        records.append({"date": str(day), "status": status})
        print(f"[{day}] {status}", flush=True)

    return callback


if __name__ == "__main__":
    raise SystemExit(main())
