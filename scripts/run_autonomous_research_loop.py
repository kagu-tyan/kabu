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
from fxai.research.autonomous import (
    build_research_prompt,
    feature_columns_from_dataset,
    save_autonomous_research_record,
    strategy_from_llm_json,
)
from fxai.research.llm import generate_json
from fxai.research.runner import ResearchRunConfig, run_research_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one autonomous LLM research iteration.")
    parser.add_argument("--dataset", help="Validation feature dataset parquet. Defaults to latest suitable h8_t5 dataset.")
    parser.add_argument("--candles", help="Validation M15 candle parquet. Must match --dataset when provided.")
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--min-dataset-rows", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=1, help="Number of autonomous research iterations to run.")
    parser.add_argument(
        "--use-template-proposal",
        action="store_true",
        help="Smoke-test the validation loop without calling an LLM. Do not use as research evidence.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.iterations <= 0:
        raise SystemExit("--iterations must be positive.")
    dataset_path, candles_path = _validation_pair(args)
    feature_columns = feature_columns_from_dataset(dataset_path)
    summary_path = PROCESSED_DIR / AUDJPY.symbol / "reports" / f"{AUDJPY.symbol}_research_strategy_comparison_summary.csv"
    detail_path = PROCESSED_DIR / AUDJPY.symbol / "reports" / f"{AUDJPY.symbol}_research_strategy_comparison_detail.csv"
    autonomous_dir = PROJECT_ROOT / "research" / "autonomous_runs"

    for iteration in range(1, args.iterations + 1):
        print(f"=== Autonomous iteration {iteration}/{args.iterations} ===")
        prompt = build_research_prompt(
            summary_path=summary_path,
            detail_path=detail_path,
            autonomous_dir=autonomous_dir,
            validation_candles_path=candles_path,
            feature_columns=feature_columns,
        )
        proposal = _template_proposal() if args.use_template_proposal else generate_json(_system_prompt(), prompt)
        strategy = strategy_from_llm_json(proposal, feature_columns)
        record = run_research_strategy(
            strategy,
            dataset_path=dataset_path,
            candles_path=candles_path,
            output_dir=autonomous_dir,
            config=ResearchRunConfig(
                units=args.units,
                monthly_target_yen=args.monthly_target_yen,
                max_drawdown_yen=args.max_drawdown_yen,
                slippage_pips=args.slippage_pips,
            ),
        )

        autonomous_record = {
            "proposal": proposal,
            "strategy": strategy.to_dict(),
            "validation_dataset": str(dataset_path),
            "validation_candles": str(candles_path),
            "slippage_pips": args.slippage_pips,
            "evaluation": record["evaluation"],
            "backtest_metrics": record["backtest_metrics"],
            "experiment_record_path": record["record_path"],
            "note": "Generated strategy was evaluated on the selected validation window only. It is not production-approved.",
        }
        saved_path = save_autonomous_research_record(autonomous_record, autonomous_dir)

        print(f"Generated strategy: {strategy.strategy_id} - {strategy.name}")
        print(f"Hypothesis: {strategy.hypothesis}")
        print(f"Validation dataset: {dataset_path}")
        print(f"Validation candles: {candles_path}")
        print(f"Total PnL: {record['evaluation']['total_pnl']:.0f} JPY")
        print(f"Monthly pace: {record['evaluation']['monthly_pace']:.0f} JPY")
        print(f"Max drawdown: {record['evaluation']['max_drawdown']:.0f} JPY")
        print(f"Trades: {record['evaluation']['trade_count']}")
        print(f"Win rate: {record['evaluation']['win_rate']:.1f}%")
        print(f"Verdict: {record['evaluation']['verdict']}")
        print(f"Saved autonomous record: {saved_path}")
    return 0


def _validation_pair(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.dataset or args.candles:
        if not args.dataset or not args.candles:
            raise SystemExit("--dataset and --candles must be provided together.")
        return Path(args.dataset), Path(args.candles)

    pairs = _discover_dataset_pairs(min_dataset_rows=args.min_dataset_rows)
    if not pairs:
        raise SystemExit("No suitable validation dataset found. Rebuild research datasets first.")
    return pairs[-1]["dataset"], pairs[-1]["candles"]


def _discover_dataset_pairs(*, min_dataset_rows: int) -> list[dict]:
    dataset_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    rows = []
    for dataset_path in sorted(dataset_dir.glob(f"{AUDJPY.symbol}_M15_*_h8_t5_dataset.parquet")):
        if "yfinance" in dataset_path.name.lower():
            continue
        report_path = dataset_path.with_name(f"{dataset_path.stem}_report.json")
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if int(report.get("rows", 0)) < min_dataset_rows:
            continue
        candles_path = Path(report["source_data"])
        if not candles_path.is_absolute():
            candles_path = PROJECT_ROOT / candles_path
        if not candles_path.exists():
            continue
        candle_times = pd.read_parquet(candles_path, columns=["timestamp"])["timestamp"]
        rows.append(
            {
                "dataset": dataset_path,
                "candles": candles_path,
                "start": pd.to_datetime(candle_times.min(), utc=True),
                "end": pd.to_datetime(candle_times.max(), utc=True),
                "rows": int(report.get("rows", 0)),
            }
        )
    return sorted(rows, key=lambda row: (row["end"], row["start"], row["rows"]))


def _system_prompt() -> str:
    return (
        "You are an autonomous quantitative FX research agent. "
        "Generate one executable AUD/JPY strategy hypothesis as strict JSON. "
        "You must separate tested facts from hypotheses, avoid future leakage, and prioritize monthly PnL robustness."
    )


def _template_proposal() -> dict:
    return {
        "strategy_id": "ai_smoke_range_filter_v1",
        "name": "AI Smoke Range Filter V1",
        "hypothesis": "Weak trend reversions should be ignored when spread is wide or volatility is too compressed.",
        "failure_analysis": "This is a smoke-test proposal for plumbing only, not LLM research evidence.",
        "research_direction": "Validate that generated JSON can become a StrategySpec and run through the backtester.",
        "feature_ideas": ["future generated feature: recent failed-breakout count"],
        "rules": [
            {
                "side": "BUY",
                "conditions": [
                    {"feature": "adx_14", "comparator": "<=", "value": 20},
                    {"feature": "bb_position", "comparator": "<=", "value": 0.16},
                    {"feature": "rsi_14", "comparator": "<=", "value": 39},
                    {"feature": "volatility_20_pips", "comparator": ">=", "value": 2.0},
                    {"feature": "spread_pips", "comparator": "<=", "value": 1.0},
                ],
            },
            {
                "side": "SELL",
                "conditions": [
                    {"feature": "adx_14", "comparator": "<=", "value": 20},
                    {"feature": "bb_position", "comparator": ">=", "value": 0.84},
                    {"feature": "rsi_14", "comparator": ">=", "value": 61},
                    {"feature": "volatility_20_pips", "comparator": ">=", "value": 2.0},
                    {"feature": "spread_pips", "comparator": "<=", "value": 1.0},
                ],
            },
        ],
        "metadata": {"family": "mean_reversion", "novelty": "Smoke-test adds a minimum short-term volatility filter."},
    }


if __name__ == "__main__":
    raise SystemExit(main())
