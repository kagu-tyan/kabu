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
from fxai.data.dukascopy import raw_m1_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze cached Dukascopy day coverage.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--min-streak-days", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    rows = []
    current = start
    while current < end:
        is_weekend = current.weekday() >= 5
        bid_path = raw_m1_path(AUDJPY, current, "BID")
        ask_path = raw_m1_path(AUDJPY, current, "ASK")
        ok = (
            not is_weekend
            and bid_path.exists()
            and ask_path.exists()
            and bid_path.stat().st_size > 0
            and ask_path.stat().st_size > 0
        )
        rows.append(
            {
                "date": current,
                "month": current.strftime("%Y-%m"),
                "is_weekend": is_weekend,
                "status": "ok" if ok else "weekend" if is_weekend else "missing",
            }
        )
        current += timedelta(days=1)

    coverage = pd.DataFrame(rows)
    business = coverage[~coverage["is_weekend"]].copy()
    monthly = (
        business.groupby("month")
        .agg(
            business_days=("date", "size"),
            ok_days=("status", lambda values: int((values == "ok").sum())),
            missing_days=("status", lambda values: int((values == "missing").sum())),
        )
        .reset_index()
    )
    monthly["coverage_pct"] = monthly["ok_days"] / monthly["business_days"] * 100
    streaks = _ok_streaks(business, args.min_streak_days)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{AUDJPY.symbol}_dukascopy_cache_{start}_{end}"
    daily_csv = output_dir / f"{stem}_daily.csv"
    monthly_csv = output_dir / f"{stem}_monthly.csv"
    json_path = output_dir / f"{stem}_coverage.json"
    coverage.to_csv(daily_csv, index=False, encoding="utf-8-sig")
    monthly.to_csv(monthly_csv, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(
            {
                "instrument": AUDJPY.symbol,
                "start": str(start),
                "end_exclusive": str(end),
                "monthly": monthly.to_dict(orient="records"),
                "ok_streaks": streaks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Monthly coverage:")
    print(monthly.to_string(index=False))
    print("")
    print("OK streaks:")
    print(pd.DataFrame(streaks).to_string(index=False) if streaks else "None")
    print("")
    print(f"Saved daily CSV: {daily_csv}")
    print(f"Saved monthly CSV: {monthly_csv}")
    print(f"Saved JSON: {json_path}")
    return 0


def _ok_streaks(business: pd.DataFrame, min_days: int) -> list[dict]:
    streaks = []
    current_start = None
    current_end = None
    current_count = 0

    for row in business.itertuples(index=False):
        if row.status == "ok":
            if current_start is None:
                current_start = row.date
            current_end = row.date
            current_count += 1
        else:
            if current_count >= min_days:
                streaks.append(
                    {"start": str(current_start), "end": str(current_end + timedelta(days=1)), "business_days": current_count}
                )
            current_start = None
            current_end = None
            current_count = 0

    if current_count >= min_days:
        streaks.append({"start": str(current_start), "end": str(current_end + timedelta(days=1)), "business_days": current_count})
    return streaks


if __name__ == "__main__":
    raise SystemExit(main())
