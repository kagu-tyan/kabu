from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.data.dukascopy import raw_m1_path, read_m1_candles
from fxai.data.quality import build_quality_report
from fxai.data.resample import m1_to_m15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build AUD/JPY M15 from cached Dukascopy raw files only.")
    parser.add_argument("--start", required=True, help="Start date, inclusive.")
    parser.add_argument("--end", required=True, help="End date, exclusive.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    frames = []
    status = []

    current = start
    while current < end:
        if current.weekday() >= 5:
            status.append({"date": str(current), "status": "weekend-skip"})
            current += timedelta(days=1)
            continue

        bid_path = raw_m1_path(AUDJPY, current, "BID")
        ask_path = raw_m1_path(AUDJPY, current, "ASK")
        if not bid_path.exists() or not ask_path.exists():
            status.append({"date": str(current), "status": "missing"})
            current += timedelta(days=1)
            continue

        try:
            bid = read_m1_candles(bid_path, AUDJPY, current, "BID")
            ask = read_m1_candles(ask_path, AUDJPY, current, "ASK")
        except Exception as exc:
            status.append({"date": str(current), "status": f"read-failed:{type(exc).__name__}"})
            current += timedelta(days=1)
            continue

        if bid.empty and ask.empty:
            status.append({"date": str(current), "status": "empty"})
            current += timedelta(days=1)
            continue

        frames.append(pd.merge(bid, ask, on="timestamp", how="outer"))
        status.append({"date": str(current), "status": "ok"})
        current += timedelta(days=1)

    if not frames:
        raise SystemExit("No cached raw Dukascopy files found for the requested range.")

    m1 = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    m15 = m1_to_m15(m1, AUDJPY)
    report = build_quality_report(m15, expected_interval="15min", wide_spread_pips=10.0)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{AUDJPY.symbol}_M15_cached_{start}_{end}.parquet"
    report_path = output_dir / f"{AUDJPY.symbol}_M15_cached_{start}_{end}_quality.json"
    m15.to_parquet(data_path, index=False)
    report_path.write_text(
        json.dumps(
            {
                "instrument": AUDJPY.symbol,
                "start": str(start),
                "end_exclusive": str(end),
                "cached_status": status,
                "ok_days": sum(1 for item in status if item["status"] == "ok"),
                "missing_days": [item["date"] for item in status if item["status"] == "missing"],
                "m15": report.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Cached ok days: {sum(1 for item in status if item['status'] == 'ok')}")
    print(f"M1 rows: {len(m1):,}")
    print(f"M15 rows: {len(m15):,}")
    print(f"Saved data: {data_path}")
    print(f"Saved report: {report_path}")
    print(f"M15 spread pips median/max: {report.spread_pips_median:.3f}/{report.spread_pips_max:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
