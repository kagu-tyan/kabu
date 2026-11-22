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
from fxai.research.registry import get_strategy


SIGNAL_NAME = {-1: "SELL", 0: "WAIT", 1: "BUY"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show the latest signal from a research strategy.")
    parser.add_argument("--strategy-id", default="range_reversion_sweep_best_v1")
    parser.add_argument("--dataset", help="Feature dataset parquet.")
    parser.add_argument("--candles", help="M15 candle parquet.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset) if args.dataset else _latest_dataset_file()
    candles_path = Path(args.candles) if args.candles else _latest_m15_file()
    strategy = get_strategy(args.strategy_id)
    features = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    signals = strategy.generate_signals(features)
    latest = signals.iloc[-1]
    latest_time = pd.Timestamp(latest["timestamp"])
    candle = _matching_candle(candles, latest_time)
    signal = int(latest["signal"])
    payload = {
        "instrument": AUDJPY.symbol,
        "strategy_id": strategy.strategy_id,
        "strategy_name": strategy.name,
        "timestamp": latest_time.isoformat(),
        "signal": SIGNAL_NAME[signal],
        "signal_value": signal,
        "reference_mid": _mid_price(candle),
        "spread_pips": float(candle["spread_pips"]) if candle is not None and "spread_pips" in candle else None,
        "reason": latest["reason"],
        "hypothesis": strategy.hypothesis,
        "dataset": str(dataset_path),
        "candles": str(candles_path),
        "note": "Research signal only. No automatic order execution.",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _matching_candle(candles: pd.DataFrame, timestamp: pd.Timestamp) -> pd.Series | None:
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    rows = data[data["timestamp"] <= timestamp]
    if rows.empty:
        return None
    return rows.iloc[-1]


def _mid_price(candle: pd.Series | None) -> float | None:
    if candle is None:
        return None
    if "close_mid" in candle:
        return float(candle["close_mid"])
    if {"close_bid", "close_ask"}.issubset(candle.index):
        return float((candle["close_bid"] + candle["close_ask"]) / 2)
    return None


def _latest_dataset_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*_dataset.parquet"))
    if not candidates:
        raise SystemExit("No dataset parquet found. Run scripts/build_dataset.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _latest_m15_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet"))
    if not candidates:
        raise SystemExit("No M15 parquet found. Run a data build/download script first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
