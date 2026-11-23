from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxai.config import AUDJPY
from fxai.data.dukascopy import download_m1_day, read_m1_candles


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry one missing AUDJPY M1 BID/ASK file without rebuilding other days.")
    parser.add_argument("--date", required=True, help="UTC date, YYYY-MM-DD")
    parser.add_argument("--side", choices=("BID", "ASK"), default="ASK")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.attempts < 1 or args.timeout_seconds < 1:
        parser.error("--attempts and --timeout-seconds must be positive")
    day = date.fromisoformat(args.date)
    side = args.side
    try:
        result = download_m1_day(
            AUDJPY, day, side,
            timeout_seconds=args.timeout_seconds,
            retry_attempts=args.attempts,
        )
        candles = read_m1_candles(result.path, AUDJPY, day, side)
        if candles.empty:
            raise ValueError("Downloaded file contains no candles")
    except Exception as exc:
        print(f"FAILED {day} {side}: {type(exc).__name__}: {exc}", flush=True)
        return 1
    print(f"OK {day} {side}: {len(candles):,} M1 rows; {'downloaded' if result.downloaded else 'cached'}")
    print(f"Saved: {result.path}")
    print("Next: rerun prepare_historical_audjpy.py for the month to rebuild M15 and the training dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
