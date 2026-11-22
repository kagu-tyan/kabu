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
    parser = argparse.ArgumentParser(description="Rebuild research datasets from AUD/JPY M15 candles.")
    parser.add_argument("--horizon-bars", type=int, default=8)
    parser.add_argument("--threshold-pips", type=float, default=5.0)
    parser.add_argument("--include-yfinance", action="store_true", help="Also rebuild yfinance-derived datasets.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candle_paths = _m15_files(include_yfinance=args.include_yfinance)
    if not candle_paths:
        raise SystemExit("No M15 parquet files found.")

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for candle_path in candle_paths:
        candles = pd.read_parquet(candle_path)
        dataset = build_feature_dataset(
            candles,
            AUDJPY,
            horizon_bars=args.horizon_bars,
            threshold_pips=args.threshold_pips,
        )
        stem = f"{candle_path.stem}_h{args.horizon_bars}_t{args.threshold_pips:g}"
        dataset_path = output_dir / f"{stem}_dataset.parquet"
        report_path = output_dir / f"{stem}_dataset_report.json"
        dataset.to_parquet(dataset_path, index=False)
        feature_columns = [
            column for column in dataset.columns if column not in {"timestamp", "future_return_pips", "target"}
        ]
        target_counts = (
            {str(key): int(value) for key, value in dataset["target"].value_counts().sort_index().items()}
            if "target" in dataset.columns
            else {}
        )
        report = {
            "instrument": AUDJPY.symbol,
            "source_data": str(candle_path),
            "rows": int(len(dataset)),
            "source_rows": int(len(candles)),
            "horizon_bars": args.horizon_bars,
            "horizon_minutes": args.horizon_bars * 15,
            "threshold_pips": args.threshold_pips,
            "target_counts": target_counts,
            "feature_columns": feature_columns,
            "note": "Rebuilt by scripts/rebuild_research_datasets.py for comparable research runs.",
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(
            {
                "source": str(candle_path),
                "source_rows": len(candles),
                "dataset": str(dataset_path),
                "dataset_rows": len(dataset),
                "feature_count": len(feature_columns),
            }
        )

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    print(f"Rebuilt datasets: {len(result)}")
    return 0


def _m15_files(*, include_yfinance: bool) -> list[Path]:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    paths = sorted(data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet"))
    if include_yfinance:
        return paths
    return [path for path in paths if "yfinance" not in path.name.lower()]


if __name__ == "__main__":
    raise SystemExit(main())
