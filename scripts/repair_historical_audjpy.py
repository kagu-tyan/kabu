from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxai.config import AUDJPY
from fxai.data.dukascopy import download_m1_day, read_m1_candles


def main():
    parser = argparse.ArgumentParser(description="Repair missing historical AUDJPY files from preparation summary.")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    args = parser.parse_args()
    if min(args.attempts, args.timeout_seconds) < 1:
        parser.error("attempts and timeout must be positive")
    report = ROOT / "data/processed/AUDJPY/reports/historical_preparation_summary.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    days = sorted({date.fromisoformat(d) for item in summary["incomplete"] for d in item["failed_days"]})
    failed = []
    print(f"Repairing {len(days)} days", flush=True)
    for i, day in enumerate(days, 1):
        for side in ("BID", "ASK"):
            try:
                result = download_m1_day(AUDJPY, day, side, timeout_seconds=args.timeout_seconds, retry_attempts=args.attempts)
                rows = read_m1_candles(result.path, AUDJPY, day, side)
                if rows.empty:
                    raise ValueError("No candles")
                print(f"[{i}/{len(days)}] {day} {side}: OK {len(rows)} rows ({'downloaded' if result.downloaded else 'cached'})", flush=True)
            except Exception as exc:
                failed.append((str(day), side))
                print(f"[{i}/{len(days)}] {day} {side}: FAILED {exc}", flush=True)
    print(f"Repair failures: {failed}", flush=True)
    # Rebuild incomplete months and preserve the original full-range summary.
    result = subprocess.run([sys.executable, "scripts/prepare_historical_audjpy.py",
                             "--start", summary["start"], "--end", summary["end_exclusive"],
                             "--workers", "1", "--no-repair"], cwd=ROOT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
