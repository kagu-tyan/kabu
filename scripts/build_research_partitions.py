"""Build three continuous, immutable research partitions from repaired monthly M15 files.

No downloads, no LLM calls, no future labels. Raw monthly files are never modified.
The existing source excludes UTC weekends; this audit cannot establish full FX-session coverage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.ml.dataset import build_feature_frame
from fxai.research.partitions import file_sha256


def month_starts(start: date, end: date):
    while start < end:
        stop = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
        yield start, stop
        start = stop


def load_month(directory: Path, start: date, end: date, *, allow_gaps: bool):
    stem = f"AUDJPY_M15_{start}_{end}"
    source = directory / f"{stem}.parquet"
    quality = json.loads((directory / f"{stem}_quality.json").read_text(encoding="utf-8"))
    if quality.get("start") != str(start) or quality.get("end_exclusive") != str(end):
        raise ValueError(f"Wrong quality report for {stem}")
    if "failed_days" not in quality or quality["failed_days"] or quality.get("download_errors"):
        raise ValueError(f"Incomplete download: {stem}. Repair before building partitions.")
    for level in ("m1", "m15"):
        report = quality[level]
        if any(report.get(key, 0) for key in ("duplicate_timestamps", "invalid_bid_ohlc_rows",
                 "invalid_ask_ohlc_rows", "non_positive_price_rows", "negative_spread_rows")) or report.get("missing_values"):
            raise ValueError(f"Invalid source quality: {stem} {level}")
    data = pd.read_parquet(source)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)
    actual = pd.DatetimeIndex(data["timestamp"])
    expected = pd.date_range(str(start), str(end), freq="15min", inclusive="left", tz="UTC")
    expected = expected[expected.dayofweek < 5]
    if data.empty or actual.hasnans or actual.has_duplicates or len(actual.difference(expected)):
        raise ValueError(f"Invalid timestamps: {stem}")
    if len(data) != quality["m15"]["rows"]:
        raise ValueError(f"Quality report row count mismatch: {stem}")
    required = ["spread_pips"] + [f"{field}_{side}" for field in ("open","high","low","close") for side in ("bid","ask","mid")]
    prices = data[required].astype(float)
    if not np.isfinite(prices).all().all() or (prices.drop(columns="spread_pips") <= 0).any().any() or (prices["spread_pips"] < 0).any():
        raise ValueError(f"Invalid prices: {stem}")
    for side in ("bid","ask","mid"):
        o,h,l,c = (prices[f"{field}_{side}"] for field in ("open","high","low","close"))
        if ((h < l) | (o > h) | (o < l) | (c > h) | (c < l)).any():
            raise ValueError(f"Invalid {side} OHLC: {stem}")
    if ((prices["open_ask"] < prices["open_bid"]) | (prices["close_ask"] < prices["close_bid"])).any():
        raise ValueError(f"Crossed executable prices: {stem}")
    missing = len(expected.difference(actual))
    missing_m1 = max(0, len(expected)*15-int(quality["m1"]["rows"]))
    if (missing or missing_m1) and not allow_gaps:
        raise ValueError(f"{stem}: missing UTC-weekday M15={missing}, M1 count deficit={missing_m1}. "
                         "Inspect actual gaps/holidays before using --allow-weekday-gaps.")
    audit = {"source": source.name, "rows": len(data), "missing_weekday_m15": missing,
             "weekday_m1_count_deficit": missing_m1,
             "flat_mid_bars": int(data["high_mid"].eq(data["low_mid"]).sum())}
    return data, audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--selection-start", default="2025-01-01")
    parser.add_argument("--final-start", default="2025-07-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / AUDJPY.symbol / "research_partitions")
    parser.add_argument("--allow-weekday-gaps", action="store_true")
    args = parser.parse_args()
    boundaries = [date.fromisoformat(x) for x in (args.start,args.selection_start,args.final_start,args.end)]
    if any(x.day != 1 for x in boundaries) or any(a >= b for a,b in zip(boundaries,boundaries[1:])):
        raise SystemExit("Require strictly increasing first-of-month boundaries.")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite immutable partition directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".partitions-", dir=output.parent))
    manifest = {"version": 1, "instrument": AUDJPY.symbol,
                "policy": "Independent contiguous-in-observed-bars partitions, UTC weekends excluded; no labels. Warmup within each partition.",
                "holdout_warning": "A final period is genuinely untouched only if no previous research or human selection has used it.",
                "allow_weekday_gaps": args.allow_weekday_gaps, "partitions": {}, "monthly_audit": []}
    try:
        for role, first, last in zip(("research","selection","final"),boundaries,boundaries[1:]):
            frames = []
            for start,end in month_starts(first,last):
                frame,audit = load_month(PROCESSED_DIR / AUDJPY.symbol / "M15", start,end,allow_gaps=args.allow_weekday_gaps)
                frames.append(frame)
                manifest["monthly_audit"].append(audit)
            candles = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
            if candles["timestamp"].duplicated().any() or len(candles) < 1000:
                raise ValueError(f"Invalid or too short partition: {role}")
            features = build_feature_frame(candles,AUDJPY)
            candle_path = temp / f"{role}_candles.parquet"
            dataset_path = temp / f"{role}_features.parquet"
            candles.to_parquet(candle_path,index=False)
            features.to_parquet(dataset_path,index=False)
            manifest["partitions"][role] = {"start":str(first),"end_exclusive":str(last),
                "rows":len(candles),"candles":candle_path.name,"dataset":dataset_path.name,
                "candles_sha256":file_sha256(candle_path),"dataset_sha256":file_sha256(dataset_path)}
            print(f"{role}: {first} .. {last} ({len(candles):,} bars)",flush=True)
        (temp/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        temp.rename(output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"Saved: {output / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
