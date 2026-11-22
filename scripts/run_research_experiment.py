from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.research.registry import get_strategy
from fxai.research.runner import ResearchRunConfig, run_research_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one research strategy experiment.")
    parser.add_argument("--strategy-id", default="trend_pullback_v1")
    parser.add_argument("--dataset", help="Feature dataset parquet.")
    parser.add_argument("--candles", help="M15 candle parquet.")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--slippage-pips", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset) if args.dataset else _latest_dataset_file()
    candles_path = Path(args.candles) if args.candles else _latest_m15_file()
    strategy = get_strategy(args.strategy_id)
    record = run_research_strategy(
        strategy,
        dataset_path=dataset_path,
        candles_path=candles_path,
        output_dir=PROJECT_ROOT / "research" / "experiments",
        config=ResearchRunConfig(
            units=args.units,
            monthly_target_yen=args.monthly_target_yen,
            max_drawdown_yen=args.max_drawdown_yen,
            slippage_pips=args.slippage_pips,
        ),
    )
    evaluation = record["evaluation"]
    print(f"Strategy: {strategy.strategy_id}")
    print(f"Verdict: {evaluation['verdict']}")
    print(f"Total PnL: {evaluation['total_pnl']:.0f} JPY")
    print(f"Monthly pace: {evaluation['monthly_pace']:.0f} JPY")
    print(f"Max drawdown: {evaluation['max_drawdown']:.0f} JPY")
    print(f"Trades: {evaluation['trade_count']}")
    print(f"Record: {record['record_path']}")
    print(json.dumps({"evaluation": evaluation}, ensure_ascii=False, indent=2))
    return 0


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
