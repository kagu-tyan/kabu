"""Offline market context analysis; use training data only for outcome statistics."""
import argparse
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import pandas as pd
from fxai.research.market_context import build_market_context, summarize_outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--train-end", required=True, help="Exclusive UTC training cutoff")
    parser.add_argument("--output", type=Path, default=Path("data/processed/AUDJPY/market_context"))
    args = parser.parse_args()
    frames = [pd.read_parquet(path) for path in args.data]
    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)
    if data["timestamp"].duplicated().any():
        raise ValueError("Overlapping input files")
    train = data.loc[data["timestamp"] < pd.to_datetime(args.train_end, utc=True)].reset_index(drop=True)
    if len(train) < 500:
        raise ValueError("Insufficient training history")
    context = build_market_context(train)
    outcomes = summarize_outcomes(train)
    args.output.mkdir(parents=True, exist_ok=True)
    context.to_parquet(args.output / "training_context.parquet", index=False)
    outcomes.to_csv(args.output / "training_outcomes.csv", index=False)
    print("Training bars:", len(train))
    print("Latest training context:")
    print(context.tail(1).to_string(index=False))
    print("Outcome frequencies (training only):")
    print(outcomes.to_string(index=False))


if __name__ == "__main__":
    main()
