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

from fxai.research.partitions import file_sha256
from fxai.research.runner import ResearchRunConfig, run_research_strategy
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fixed autonomous strategy on the final holdout only.")
    parser.add_argument("--record", required=True, help="Path to an autonomous research record JSON.")
    parser.add_argument("--slippage-pips", type=float, default=None)
    parser.add_argument("--units", type=int, default=None)
    parser.add_argument("--monthly-target-yen", type=float, default=None)
    parser.add_argument("--max-drawdown-yen", type=float, default=None)
    parser.add_argument("--force", action="store_true", help="Allow re-evaluating the same strategy on final holdout.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    record_path = Path(args.record)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("data_role") != "research" or record.get("llm_model") == "template":
        raise SystemExit("Only a completed non-template research record can enter final evaluation.")
    final = record.get("data_split", {}).get("final_holdout")
    if not final:
        raise SystemExit("Record does not contain a final_holdout data split.")
    strategy = _strategy_from_dict(record["strategy"])
    identity = {"candles_sha256": file_sha256(Path(final["candles"])),
                "dataset_sha256": file_sha256(Path(final["dataset"]))}
    if record.get("final_identity") and identity != record["final_identity"]:
        raise SystemExit("Final partition changed after strategy research; evaluation refused.")
    if not record.get("final_identity") and not args.force:
        raise SystemExit("Legacy record lacks a frozen final identity; use a new research record.")
    if not record.get("selection_evaluation", {}).get("passed") and not args.force:
        raise SystemExit("Candidate did not pass the selection gate; preserve the final period.")
    defaults = {"units": 10000, "monthly_target_yen": 0.0, "max_drawdown_yen": 10000.0, "slippage_pips": 0.2}
    frozen = {**defaults, **record.get("run_config", {})}
    for key in defaults:
        requested = getattr(args, key)
        if requested is not None and requested != frozen[key] and not args.force:
            raise SystemExit(f"Final evaluation must use frozen research config: {key}={frozen[key]}")
        setattr(args, key, frozen[key] if requested is None else requested)
    output_dir = PROJECT_ROOT / "research" / "final_evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "final_evaluation_index.jsonl"
    output_path = output_dir / f"{strategy.strategy_id}_final_holdout.json"
    if output_path.exists() and not args.force:
        raise SystemExit(
            "Final holdout output already exists for this strategy. "
            "Use --force only if you intentionally accept the overfitting risk."
        )
    _reject_duplicate_final_eval(index_path, strategy.strategy_id, str(record_path), final, identity, force=args.force)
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
        "final_identity": identity,
        "forced": bool(args.force),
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
                    "final_holdout": final,
                    "final_identity": identity,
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


def _reject_duplicate_final_eval(index_path: Path, strategy_id: str, source_record: str, final: dict, identity: dict, *, force: bool) -> None:
    if force or not index_path.exists():
        return
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        previous = record.get("final_holdout")
        if not previous and record.get("output_path"):
            old_output = Path(record["output_path"])
            if old_output.exists():
                previous = json.loads(old_output.read_text(encoding="utf-8")).get("final_holdout")
        overlap = bool(previous and previous.get("start") and previous.get("end")
                       and final.get("start") and final.get("end")
                       and previous["start"] <= final["end"] and final["start"] <= previous["end"])
        same_data = record.get("final_identity", {}).get("candles_sha256") == identity["candles_sha256"]
        if overlap or same_data or record.get("strategy_id") == strategy_id or record.get("source_record") == source_record:
            raise SystemExit(
                "Final holdout overlaps a previously evaluated period, or the strategy was already evaluated. "
                "Use --force only if you intentionally accept the overfitting risk."
            )


if __name__ == "__main__":
    raise SystemExit(main())
