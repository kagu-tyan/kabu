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
from fxai.research.runner import ResearchRunConfig, run_research_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress test one strategy under slippage assumptions.")
    parser.add_argument("--strategy-id", default="range_reversion_sweep_best_v1")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--slippage-pips", default="0,0.1,0.2,0.5")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    strategy = get_strategy(args.strategy_id)
    dataset_path = Path(args.dataset)
    candles_path = Path(args.candles)
    values = [float(part.strip()) for part in args.slippage_pips.split(",") if part.strip()]
    rows = []
    for slippage in values:
        record = run_research_strategy(
            strategy,
            dataset_path=dataset_path,
            candles_path=candles_path,
            output_dir=PROJECT_ROOT / "research" / "experiments",
            config=ResearchRunConfig(
                units=args.units,
                max_drawdown_yen=args.max_drawdown_yen,
                slippage_pips=slippage,
            ),
        )
        evaluation = record["evaluation"]
        rows.append(
            {
                "strategy_id": strategy.strategy_id,
                "slippage_pips": slippage,
                "total_pnl": evaluation["total_pnl"],
                "monthly_pace": evaluation["monthly_pace"],
                "max_drawdown": evaluation["max_drawdown"],
                "trade_count": evaluation["trade_count"],
                "win_rate": evaluation["win_rate"],
                "profit_factor": evaluation["profit_factor"],
                "passed": evaluation["passed"],
                "verdict": evaluation["verdict"],
                "record_path": record["record_path"],
            }
        )

    result = pd.DataFrame(rows)
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_path.stem}_{strategy.strategy_id}_cost_stress"
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(result.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")

    print(result.to_string(index=False))
    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
