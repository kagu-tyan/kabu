from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.ml.dataset import build_feature_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an ML-ready dataset from AUD/JPY M15 candles.")
    parser.add_argument("--data", help="Path to a M15 parquet file. Defaults to the newest AUDJPY M15 file.")
    parser.add_argument("--horizon-bars", type=int, default=4, help="Prediction horizon in M15 bars.")
    parser.add_argument("--threshold-pips", type=float, default=3.0, help="BUY/SELL threshold in pips.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data) if args.data else _latest_m15_file()
    candles = pd.read_parquet(data_path)
    dataset = build_feature_dataset(
        candles,
        AUDJPY,
        horizon_bars=args.horizon_bars,
        threshold_pips=args.threshold_pips,
    )

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{data_path.stem}_h{args.horizon_bars}_t{args.threshold_pips:g}"
    dataset_path = output_dir / f"{stem}_dataset.parquet"
    report_path = output_dir / f"{stem}_dataset_report.json"

    dataset.to_parquet(dataset_path, index=False)
    target_counts = {str(key): int(value) for key, value in dataset["target"].value_counts().sort_index().items()}
    report = {
        "instrument": AUDJPY.symbol,
        "source_data": str(data_path),
        "rows": int(len(dataset)),
        "horizon_bars": args.horizon_bars,
        "horizon_minutes": args.horizon_bars * 15,
        "threshold_pips": args.threshold_pips,
        "target_counts": target_counts,
        "feature_columns": [
            column
            for column in dataset.columns
            if column not in {"timestamp", "future_return_pips", "target"}
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Source: {data_path}")
    print(f"Rows: {len(dataset):,}")
    print(f"Target counts: {target_counts}")
    print(f"Saved dataset: {dataset_path}")
    print(f"Saved report:  {report_path}")
    return 0


def _latest_m15_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet"))
    if not candidates:
        raise SystemExit("No M15 parquet found. Run scripts/download_audjpy.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
