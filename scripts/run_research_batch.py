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
from fxai.research.registry import built_in_strategies
from fxai.research.runner import ResearchRunConfig, run_research_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all registered research strategies.")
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
    batch_dir = PROJECT_ROOT / "research" / "experiments"
    config = ResearchRunConfig(
        units=args.units,
        monthly_target_yen=args.monthly_target_yen,
        max_drawdown_yen=args.max_drawdown_yen,
        slippage_pips=args.slippage_pips,
    )

    rows = []
    for strategy in built_in_strategies():
        record = run_research_strategy(
            strategy,
            dataset_path=dataset_path,
            candles_path=candles_path,
            output_dir=batch_dir,
            config=config,
        )
        evaluation = record["evaluation"]
        rows.append(
            {
                "strategy_id": strategy.strategy_id,
                "name": strategy.name,
                "verdict": evaluation["verdict"],
                "passed": evaluation["passed"],
                "total_pnl": evaluation["total_pnl"],
                "monthly_pace": evaluation["monthly_pace"],
                "max_drawdown": evaluation["max_drawdown"],
                "trade_count": evaluation["trade_count"],
                "win_rate": evaluation["win_rate"],
                "profit_factor": evaluation["profit_factor"],
                "record_path": record["record_path"],
            }
        )

    leaderboard = pd.DataFrame(rows).sort_values(
        ["passed", "monthly_pace", "max_drawdown", "profit_factor"],
        ascending=[False, False, False, False],
    )
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_path.stem}_research_batch"
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"
    leaderboard.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(leaderboard.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")

    print(leaderboard.to_string(index=False))
    print(f"Saved leaderboard CSV: {csv_path}")
    print(f"Saved leaderboard JSON: {json_path}")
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
