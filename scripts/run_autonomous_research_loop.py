from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
from fxai.research.context_features import PHASES, REGIMES, training_context_evidence
from fxai.research.research_memory import build_memory_packet, validate_focus
from fxai.research.data_split import build_manual_research_data_split, build_research_data_split
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.runner import ResearchRunConfig, run_research_strategy
from fxai.research.partitions import file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one autonomous LLM research iteration.")
    parser.add_argument("--dataset", help="Deprecated. Use --research-dataset/--selection-dataset/--final-dataset.")
    parser.add_argument("--candles", help="Deprecated. Use --research-candles/--selection-candles/--final-candles.")
    parser.add_argument("--split-manifest", type=Path, help="Use explicit continuous research/selection/final partitions.")
    parser.add_argument("--research-dataset")
    parser.add_argument("--research-candles")
    parser.add_argument("--selection-dataset")
    parser.add_argument("--selection-candles")
    parser.add_argument("--final-dataset")
    parser.add_argument("--final-candles")
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--min-dataset-rows", type=int, default=80)
    parser.add_argument("--iterations", type=int, default=1, help="Target number of completed research evaluations; invalid proposals do not count.")
    parser.add_argument("--research-regime", choices=[r for r in REGIMES if r != "mixed"], help="Optional research direction override; not live market state.")
    parser.add_argument("--research-phase", choices=[p for p in PHASES if p != "uncertain"], help="Optional research phase override.")
    parser.add_argument("--max-api-calls", type=int, default=5)
    parser.add_argument("--max-runtime-seconds", type=int, default=900)
    parser.add_argument("--max-errors", type=int, default=5)
    parser.add_argument("--max-estimated-cost-usd", type=float, default=0.25)
    parser.add_argument("--estimated-cost-per-1k-tokens", type=float, default=0.0006)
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
    if args.max_api_calls <= 0 or args.max_errors <= 0 or args.max_runtime_seconds <= 0 or args.max_estimated_cost_usd <= 0:
        raise SystemExit("Research limits must be positive.")
    llm_config = None if args.use_template_proposal else LLMConfig.from_env()
    data_split = _data_split(args)
    research_pairs = data_split.research
    research_pair = research_pairs[-1]
    selection_pair = data_split.selection
    context_evidence = training_context_evidence([pair.candles for pair in research_pairs])
    final_identity = {"candles_sha256": file_sha256(data_split.final_holdout.candles),
                      "dataset_sha256": file_sha256(data_split.final_holdout.dataset)}
    research_identity = [{"candles_sha256": file_sha256(pair.candles),
                          "dataset_sha256": file_sha256(pair.dataset)} for pair in research_pairs]
    run_config = {"units": args.units, "monthly_target_yen": args.monthly_target_yen,
                  "max_drawdown_yen": args.max_drawdown_yen, "slippage_pips": args.slippage_pips}
    feature_columns = feature_columns_from_dataset(research_pair.dataset, include_context=True)
    summary_path = PROCESSED_DIR / AUDJPY.symbol / "reports" / f"{AUDJPY.symbol}_research_strategy_comparison_summary.csv"
    detail_path = PROCESSED_DIR / AUDJPY.symbol / "reports" / f"{AUDJPY.symbol}_research_strategy_comparison_detail.csv"
    autonomous_dir = PROJECT_ROOT / "research" / ("smoke_runs" if args.use_template_proposal else "autonomous_runs")
    started_at = time.monotonic()
    api_calls = 0
    errors = 0
    cumulative_cost_usd = 0.0
    seen_fingerprints = _load_seen_fingerprints(autonomous_dir)
    completed = 0
    attempts = 0
    feedback = ""
    memory_packet = None

    print("Data split:")
    print(json.dumps(data_split.to_dict(), ensure_ascii=False, indent=2))

    while completed < args.iterations:
        iteration = completed + 1
        if time.monotonic() - started_at > args.max_runtime_seconds:
            print("Stopping: max runtime reached.")
            break
        if api_calls >= args.max_api_calls:
            print("Stopping: max API call count reached.")
            break
        attempts += 1
        print(f"=== Autonomous iteration {iteration}/{args.iterations} (attempt {attempts}) ===")
        proposal = None
        usage = {}
        model = "unknown"
        actual_cost = 0.0
        estimated_cost = 0.0
        if memory_packet is None:
            memory_packet = build_memory_packet(
                autonomous_dir, [pair.candles for pair in research_pairs], context_evidence,
                research_identity=research_identity, run_config=run_config,
                regime=getattr(args, "research_regime", None), phase=getattr(args, "research_phase", None),
            )
        focus = memory_packet["focus"]
        if not args.use_template_proposal:
            if focus is None:
                print("Stopping: no supported research context for the requested focus.")
                break
            print(f"Research focus: {focus['regime']} / {focus['phase']} (observations={focus['observations']}, prior exact tests={focus['prior_exact_tests']})")
            print(f"Research memories: {len(memory_packet['memories'])}/{memory_packet['memory_pool_size']} selected")
            for memory in memory_packet["memories"]:
                print(f"  {memory['memory_id']} [{memory['retrieval_relation']}, trades={memory['trade_support']}]")
        prompt = build_research_prompt(
            summary_path=summary_path,
            detail_path=detail_path,
            autonomous_dir=autonomous_dir,
            research_candles_paths=[pair.candles for pair in data_split.research],
            feature_columns=feature_columns,
            context_evidence=context_evidence,
            memory_packet=memory_packet,
        )
        if feedback:
            prompt += "\n\nPrevious proposal rejected by the validator (not a market result):\n" + feedback
            prompt += "\nCorrect the error. If a generated feature is unnecessary or difficult to express, use generated_features: [] and existing columns. Do not weaken safety constraints."
        estimated_cost = _estimate_prompt_cost(prompt, args.estimated_cost_per_1k_tokens)
        if cumulative_cost_usd + estimated_cost > args.max_estimated_cost_usd:
            print(
                "Stopping: estimated cumulative cost "
                f"{cumulative_cost_usd + estimated_cost:.4f} exceeds cap {args.max_estimated_cost_usd:.4f}."
            )
            break
        stage = "proposal"
        try:
            model = "template"
            if args.use_template_proposal:
                proposal = _template_proposal()
            else:
                api_calls += 1  # Count attempted requests, including failures.
                cumulative_cost_usd += estimated_cost  # Reserve estimated cost before request.
                llm_result = generate_json_with_usage(_system_prompt(), prompt, llm_config)
                proposal = llm_result.payload
                usage = llm_result.usage
                model = llm_result.model
                actual_cost = _cost_from_usage(model, usage, fallback_cost=estimated_cost)
                cumulative_cost_usd += actual_cost - estimated_cost
            stage = "validation"
            strategy = strategy_from_llm_json(proposal, feature_columns)
            if not args.use_template_proposal:
                validate_focus(strategy.to_dict(), focus)
            fingerprint = _strategy_fingerprint(strategy.to_dict())
            if not args.use_template_proposal and fingerprint in seen_fingerprints:
                raise ValueError("Duplicate executable strategy detected. Change the market hypothesis or entry conditions, not just its name.")
            stage = "evaluation"
            research_record = _evaluate_research_pairs(args, strategy, research_pairs, autonomous_dir)
            selection_record = _evaluate_pair(args, strategy, selection_pair, autonomous_dir)
        except Exception as exc:
            errors += 1
            saved_path = save_autonomous_research_record(
                {
                    "data_role": "research_error",
                    "data_split": data_split.to_dict(),
                    "proposal": proposal,
                    "llm_model": model,
                    "llm_usage": usage,
                    "llm_actual_or_estimated_cost_usd": actual_cost,
                    "error": f"{type(exc).__name__}: {exc}",
                    "iteration": iteration,
                    "attempt": attempts,
                    "stage": stage,
                    "research_focus": focus,
                    "retrieved_memory_ids": [m["memory_id"] for m in memory_packet["memories"]],
                    "note": "Autonomous iteration failed before a complete research/selection evaluation.",
                },
                autonomous_dir,
            )
            print(f"Iteration failed: {type(exc).__name__}: {exc}")
            print(f"Saved error record: {saved_path}")
            if errors >= args.max_errors:
                print("Stopping: max error count reached.")
                break
            if args.use_template_proposal or stage == "evaluation" or not isinstance(exc, ValueError):
                print("Stopping: API/configuration or evaluation error requires inspection.")
                break
            feedback = f"{type(exc).__name__}: {str(exc)[:800]}"
            print("Retrying with validation feedback, within remaining API/cost limits.")
            continue

        autonomous_record = {
            "data_role": "research",
            "proposal": proposal,
            "strategy": strategy.to_dict(),
            "data_split": data_split.to_dict(),
            "research_datasets": [str(pair.dataset) for pair in research_pairs],
            "research_candles": [str(pair.candles) for pair in research_pairs],
            "selection_dataset": str(selection_pair.dataset),
            "selection_candles": str(selection_pair.candles),
            "slippage_pips": args.slippage_pips,
            "final_identity": final_identity,
            "run_config": run_config,
            "research_identity": research_identity,
            "research_focus": focus if not args.use_template_proposal else None,
            "memory_retrieval": {"policy": memory_packet["policy"], "pool_size": memory_packet["memory_pool_size"],
                                 "selected": [{k: m[k] for k in ("memory_id", "retrieval_relation", "relevance", "trade_support", "identity_status")}
                                              for m in memory_packet["memories"]]},
            "evaluation": research_record["evaluation"],
            "selection_evaluation": selection_record["evaluation"],
            "backtest_metrics": research_record["backtest_metrics"],
            "selection_backtest_metrics": selection_record["backtest_metrics"],
            "research_context_diagnostics": [r.get("context_diagnostics") for r in research_record["records"]],
            "selection_context_diagnostics": selection_record.get("context_diagnostics"),
            "research_experiment_record_paths": research_record["record_paths"],
            "selection_experiment_record_path": selection_record["record_path"],
            "strategy_fingerprint": fingerprint,
            "research_stability_score": _stability_score(research_record["evaluation"]),
            "selection_stability_score": _stability_score(selection_record["evaluation"]),
            "estimated_prompt_cost_usd": estimated_cost,
            "llm_model": model,
            "llm_usage": usage,
            "llm_actual_or_estimated_cost_usd": actual_cost,
            "cumulative_cost_usd": cumulative_cost_usd,
            "note": "Generated strategy was evaluated on research and selection windows only. Final holdout is not touched.",
        }
        saved_path = save_autonomous_research_record(autonomous_record, autonomous_dir)
        seen_fingerprints.add(fingerprint)
        completed += 1
        feedback = ""
        memory_packet = None

        print(f"Generated strategy: {strategy.strategy_id} - {strategy.name}")
        print(f"Hypothesis: {strategy.hypothesis}")
        _print_eval("Research", research_record["evaluation"])
        _print_eval("Selection", selection_record["evaluation"])
        print(f"Research Stability score: {_stability_score(research_record['evaluation']):.1f}")
        print(f"Selection Stability score: {_stability_score(selection_record['evaluation']):.1f}")
        print(f"Saved autonomous record: {saved_path}")
    print(f"Research summary: completed={completed}/{args.iterations}; attempts={attempts}; "
          f"errors={errors}; API calls={api_calls}; estimated cost USD={cumulative_cost_usd:.6f}")
    return 0 if completed == args.iterations else 1


def _data_split(args: argparse.Namespace):
    if args.dataset or args.candles:
        raise SystemExit("--dataset/--candles are no longer allowed because they can leak validation data. Use explicit 3-way split args.")
    manual_values = [
        args.research_dataset,
        args.research_candles,
        args.selection_dataset,
        args.selection_candles,
        args.final_dataset,
        args.final_candles,
    ]
    if args.split_manifest:
        if any(manual_values):
            raise SystemExit("Choose either --split-manifest or manual split paths.")
        from fxai.research.partitions import load_partition_manifest
        paths = load_partition_manifest(args.split_manifest)
        return build_manual_research_data_split(**paths)
    if any(manual_values):
        if not all(manual_values):
            raise SystemExit("Manual split requires all research/selection/final dataset and candles arguments.")
        return build_manual_research_data_split(
            research_dataset=Path(args.research_dataset),
            research_candles=Path(args.research_candles),
            selection_dataset=Path(args.selection_dataset),
            selection_candles=Path(args.selection_candles),
            final_dataset=Path(args.final_dataset),
            final_candles=Path(args.final_candles),
        )
    return build_research_data_split(min_dataset_rows=args.min_dataset_rows)


def _evaluate_pair(args: argparse.Namespace, strategy, pair: DatasetPair, output_dir: Path) -> dict:
    return run_research_strategy(
        strategy,
        dataset_path=pair.dataset,
        candles_path=pair.candles,
        output_dir=output_dir,
        config=ResearchRunConfig(
            units=args.units,
            monthly_target_yen=args.monthly_target_yen,
            max_drawdown_yen=args.max_drawdown_yen,
            slippage_pips=args.slippage_pips,
            compare_without_context=pair.role == "research",
        ),
    )


def _evaluate_research_pairs(args: argparse.Namespace, strategy, pairs: list[DatasetPair], output_dir: Path) -> dict:
    records = [_evaluate_pair(args, strategy, pair, output_dir) for pair in pairs]
    return {
        "evaluation": _combine_evaluations(
            [record["evaluation"] for record in records],
            monthly_target_yen=args.monthly_target_yen,
            max_drawdown_yen=args.max_drawdown_yen,
        ),
        "backtest_metrics": _combine_backtest_metrics([record["backtest_metrics"] for record in records]),
        "records": records,
        "record_paths": [record["record_path"] for record in records],
    }


def _combine_evaluations(evaluations: list[dict], *, monthly_target_yen: float, max_drawdown_yen: float) -> dict:
    total_pnl = sum(float(item.get("total_pnl", 0.0)) for item in evaluations)
    period_months = sum(float(item.get("period_months", 0.0)) for item in evaluations)
    monthly_pace = total_pnl / period_months if period_months else 0.0
    max_drawdown = min(float(item.get("max_drawdown", 0.0)) for item in evaluations) if evaluations else 0.0
    trade_count = sum(int(item.get("trade_count", 0)) for item in evaluations)
    wins = sum(float(item.get("trade_count", 0)) * float(item.get("win_rate", 0.0)) / 100 for item in evaluations)
    monthly_pnl = _merge_monthly_pnl(evaluations)
    monthly_values = [monthly_pnl[month] for month in sorted(monthly_pnl)]
    threshold = monthly_target_yen if monthly_target_yen > 0 else 0.0
    positive_month_rate = float(sum(value > 0 for value in monthly_values) / len(monthly_values) * 100) if monthly_values else 0.0
    negative_flags = [value < 0 for value in monthly_values]
    passed_profit = bool(trade_count > 0 and total_pnl > 0) if monthly_target_yen <= 0 else monthly_pace >= monthly_target_yen
    passed_calendar_months = bool(monthly_values and all(value > threshold for value in monthly_values))
    passed_drawdown = abs(max_drawdown) <= max_drawdown_yen
    return {
        "period_months": float(period_months),
        "total_pnl": float(total_pnl),
        "monthly_pace": float(monthly_pace),
        "monthly_target_yen": float(monthly_target_yen),
        "max_drawdown": float(max_drawdown),
        "max_drawdown_limit_yen": float(max_drawdown_yen),
        "trade_count": int(trade_count),
        "win_rate": float(wins / trade_count * 100) if trade_count else 0.0,
        "profit_factor": _combined_profit_factor(evaluations),
        "monthly_pnl": monthly_pnl,
        "positive_month_rate": positive_month_rate,
        "negative_month_count": int(sum(negative_flags)),
        "max_consecutive_negative_months": int(_max_consecutive_true(negative_flags)),
        "worst_month_pnl": float(min(monthly_values)) if monthly_values else 0.0,
        "monthly_profit_threshold_yen": float(threshold),
        "passed_calendar_months": passed_calendar_months,
        "passed_profit": bool(passed_profit),
        "passed_drawdown": bool(passed_drawdown),
        "passed": bool(passed_profit and passed_drawdown and passed_calendar_months),
        "verdict": _verdict(passed_profit, passed_drawdown, passed_calendar_months),
        "monthly_pnl_policy": (
            "Research windows are backtested separately and monthly realized PnL is merged by exit month. "
            "Final holdout remains excluded from autonomous research."
        ),
    }


def _combine_backtest_metrics(metrics: list[dict]) -> dict:
    trade_count = sum(int(item.get("trade_count", 0)) for item in metrics)
    gross_profit = sum(float(item.get("gross_profit", 0.0)) for item in metrics)
    gross_loss = sum(float(item.get("gross_loss", 0.0)) for item in metrics)
    total_pnl = sum(float(item.get("total_pnl", 0.0)) for item in metrics)
    wins = sum(float(item.get("trade_count", 0)) * float(item.get("win_rate", 0.0)) / 100 for item in metrics)
    return {
        "total_pnl": float(total_pnl),
        "trade_count": int(trade_count),
        "win_rate": float(wins / trade_count * 100) if trade_count else 0.0,
        "profit_factor": gross_profit / abs(gross_loss) if gross_loss < 0 else None,
        "max_drawdown": min(float(item.get("max_drawdown", 0.0)) for item in metrics) if metrics else 0.0,
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
    }


def _merge_monthly_pnl(evaluations: list[dict]) -> dict[str, float]:
    monthly: dict[str, float] = {}
    for evaluation in evaluations:
        for month, pnl in evaluation.get("monthly_pnl", {}).items():
            monthly[month] = monthly.get(month, 0.0) + float(pnl)
    return {month: float(monthly[month]) for month in sorted(monthly)}


def _combined_profit_factor(evaluations: list[dict]) -> float | None:
    # Evaluation records do not carry gross profit/loss, so keep the field nullable here.
    factors = [float(item["profit_factor"]) for item in evaluations if item.get("profit_factor") is not None]
    return float(sum(factors) / len(factors)) if factors else None


def _stability_score(evaluation: dict) -> float:
    return float(
        evaluation.get("total_pnl", 0.0)
        + evaluation.get("positive_month_rate", 0.0) * 20
        + min(evaluation.get("worst_month_pnl", 0.0), 0.0)
        + evaluation.get("max_drawdown", 0.0) * 0.5
    )


def _max_consecutive_true(values: list[bool]) -> int:
    max_count = 0
    current = 0
    for value in values:
        if value:
            current += 1
            max_count = max(max_count, current)
        else:
            current = 0
    return max_count


def _verdict(passed_profit: bool, passed_drawdown: bool, passed_calendar_months: bool) -> str:
    failed = []
    if not passed_profit:
        failed.append("PROFIT")
    if not passed_drawdown:
        failed.append("DRAWDOWN")
    if not passed_calendar_months:
        failed.append("CALENDAR_MONTHS")
    if not failed:
        return "PASS"
    return "FAIL_" + "_AND_".join(failed)


def _estimate_prompt_cost(prompt: str, cost_per_1k_tokens: float) -> float:
    estimated_tokens = len(prompt) / 4 + 1500
    return estimated_tokens / 1000 * cost_per_1k_tokens


def _cost_from_usage(model: str, usage: dict, *, fallback_cost: float) -> float:
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(prompt_tokens, (int, float)) or not isinstance(completion_tokens, (int, float)):
        return fallback_cost
    input_per_1k, output_per_1k = _model_prices(model)
    return prompt_tokens / 1000 * input_per_1k + completion_tokens / 1000 * output_per_1k


def _model_prices(model: str) -> tuple[float, float]:
    normalized = model.lower()
    if "gpt-4o-mini" in normalized:
        return 0.00015, 0.0006
    if "gpt-4o" in normalized:
        return 0.0025, 0.01
    return 0.0006, 0.0006


def _strategy_fingerprint(strategy: dict) -> str:
    """Compare executable rules, independent of generated-feature aliases."""
    formulas = {}
    def expand(node):
        if isinstance(node, dict):
            if node.get("op") == "column" and node.get("name") in formulas:
                return formulas[node["name"]]
            return {key: expand(value) for key, value in node.items()}
        if isinstance(node, list):
            return [expand(value) for value in node]
        return node
    for item in strategy.get("metadata", {}).get("generated_features", []):
        formulas[item["name"]] = expand(item["formula"])
    normalized = []
    for rule in strategy.get("rules", []):
        conditions = [
            {"feature": formulas.get(item["feature"], item["feature"]),
             "comparator": item["comparator"], "value": float(item["value"])}
            for item in rule.get("conditions", [])
        ]
        normalized.append({"side": rule.get("side"),
                           "conditions": sorted(conditions, key=lambda item: json.dumps(item, sort_keys=True))})
    return json.dumps(
        {"context_policy": strategy.get("metadata", {}).get("context_policy"),
         "rules": sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))},
        sort_keys=True,
    )


def _load_seen_fingerprints(autonomous_dir: Path) -> set[str]:
    fingerprints = set()
    if not autonomous_dir.exists():
        return fingerprints
    for path in autonomous_dir.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("data_role") == "research" and record.get("llm_model") != "template":
                fingerprints.add(_strategy_fingerprint(record["strategy"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return fingerprints


def _print_eval(label: str, evaluation: dict) -> None:
    print(f"{label} Total PnL: {evaluation['total_pnl']:.0f} JPY")
    print(f"{label} Monthly pace: {evaluation['monthly_pace']:.0f} JPY")
    print(f"{label} Worst month: {evaluation.get('worst_month_pnl', 0):.0f} JPY")
    print(f"{label} Positive month rate: {evaluation.get('positive_month_rate', 0):.1f}%")
    print(f"{label} Max drawdown: {evaluation['max_drawdown']:.0f} JPY")
    print(f"{label} Trades: {evaluation['trade_count']}")
    print(f"{label} Win rate: {evaluation['win_rate']:.1f}%")
    print(f"{label} Verdict: {evaluation['verdict']}")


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
        "generated_features": [
            {
                "name": "ai_feat_volatility_impulse_z",
                "description": "Z-score of the one-bar change in short-term volatility.",
                "rationale": "Avoids mean-reversion entries when volatility is making an abnormal impulse.",
                "formula": {
                    "op": "zscore",
                    "window": 20,
                    "value": {
                        "op": "diff",
                        "periods": 1,
                        "value": {"op": "column", "name": "volatility_20_pips"},
                    },
                },
            }
        ],
        "rules": [
            {
                "side": "BUY",
                "conditions": [
                    {"feature": "ctx_regime_range", "comparator": "==", "value": 1},
                    {"feature": "bb_position", "comparator": "<=", "value": 0.16},
                    {"feature": "rsi_14", "comparator": "<=", "value": 39},
                    {"feature": "volatility_20_pips", "comparator": ">=", "value": 2.0},
                    {"feature": "ai_feat_volatility_impulse_z", "comparator": "<=", "value": 1.5},
                    {"feature": "spread_pips", "comparator": "<=", "value": 1.0},
                ],
            },
            {
                "side": "SELL",
                "conditions": [
                    {"feature": "ctx_regime_range", "comparator": "==", "value": 1},
                    {"feature": "bb_position", "comparator": ">=", "value": 0.84},
                    {"feature": "rsi_14", "comparator": ">=", "value": 61},
                    {"feature": "volatility_20_pips", "comparator": ">=", "value": 2.0},
                    {"feature": "ai_feat_volatility_impulse_z", "comparator": "<=", "value": 1.5},
                    {"feature": "spread_pips", "comparator": "<=", "value": 1.0},
                ],
            },
        ],
        "metadata": {"family": "mean_reversion", "novelty": "Smoke-test adds a minimum short-term volatility filter."},
    }


if __name__ == "__main__":
    raise SystemExit(main())
