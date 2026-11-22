from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.research.runner import ResearchRunConfig, run_research_strategy
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fixed autonomous strategy on the final holdout only.")
    parser.add_argument("--record", required=True, help="Path to an autonomous research record JSON.")
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--force", action="store_true", help="Allow re-evaluating the same strategy on final holdout.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    record_path = Path(args.record)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    final = record.get("data_split", {}).get("final_holdout")
    if not final:
        raise SystemExit("Record does not contain a final_holdout data split.")
    strategy = _strategy_from_dict(record["strategy"])
    output_dir = PROJECT_ROOT / "research" / "final_evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "final_evaluation_index.jsonl"
    output_path = output_dir / f"{strategy.strategy_id}_final_holdout.json"
    if output_path.exists() and not args.force:
        raise SystemExit(
            "Final holdout output already exists for this strategy. "
            "Use --force only if you intentionally accept the overfitting risk."
        )
    _reject_duplicate_final_eval(index_path, strategy.strategy_id, str(record_path), force=args.force)
    result = run_research_strategy(
        strategy,
        dataset_path=Path(final["dataset"]),
        candles_path=Path(final["candles"]),
        output_dir=output_dir,
        config=ResearchRunConfig(
            units=args.units,
            monthly_target_yen=args.monthly_target_yen,
            max_drawdown_yen=args.max_drawdown_yen,
            slippage_pips=args.slippage_pips,
        ),
    )
    output = {
        "source_record": str(record_path),
        "strategy": strategy.to_dict(),
        "final_holdout": final,
        "evaluation": result["evaluation"],
        "backtest_metrics": result["backtest_metrics"],
        "experiment_record_path": result["record_path"],
        "note": "Final holdout evaluation. Do not feed this result back into research prompts.",
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    "strategy_id": strategy.strategy_id,
                    "source_record": str(record_path),
                    "output_path": str(output_path),
                    "total_pnl": result["evaluation"]["total_pnl"],
                    "verdict": result["evaluation"]["verdict"],
                    "forced": bool(args.force),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    evaluation = result["evaluation"]
    print(f"Strategy: {strategy.strategy_id}")
    print(f"Final Total PnL: {evaluation['total_pnl']:.0f} JPY")
    print(f"Final positive month rate: {evaluation.get('positive_month_rate', 0):.1f}%")
    print(f"Final worst month: {evaluation.get('worst_month_pnl', 0):.0f} JPY")
    print(f"Final max drawdown: {evaluation['max_drawdown']:.0f} JPY")
    print(f"Final verdict: {evaluation['verdict']}")
    print(f"Saved final evaluation: {output_path}")
    return 0


def _strategy_from_dict(payload: dict) -> StrategySpec:
    return StrategySpec(
        strategy_id=payload["strategy_id"],
        name=payload["name"],
        hypothesis=payload["hypothesis"],
        rules=[
            SignalRule(
                side=rule["side"],
                conditions=[
                    FeatureCondition(
                        feature=condition["feature"],
                        comparator=condition["comparator"],
                        value=condition["value"],
                    )
                    for condition in rule["conditions"]
                ],
            )
            for rule in payload["rules"]
        ],
        metadata=payload.get("metadata", {}),
    )


def _reject_duplicate_final_eval(index_path: Path, strategy_id: str, source_record: str, *, force: bool) -> None:
    if force or not index_path.exists():
        return
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("strategy_id") == strategy_id or record.get("source_record") == source_record:
            raise SystemExit(
                "Final holdout was already evaluated for this strategy or source record. "
                "Use --force only if you intentionally accept the overfitting risk."
            )


if __name__ == "__main__":
    raise SystemExit(main())
