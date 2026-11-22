from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.research.data_split import DatasetPair, build_research_data_split
from fxai.research.runner import ResearchRunConfig, run_research_strategy
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search executable strategy candidates without touching final holdout.")
    parser.add_argument("--max-candidates", type=int, default=250)
    parser.add_argument("--start-at", type=int, default=1, help="1-based candidate number to start from.")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--min-dataset-rows", type=int, default=80)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--progress-every", type=int, default=1, help="Print progress every N candidates. Use 0 to print only the final table.")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Save partial results every N candidates. Use 0 to save only at the end.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    split = build_research_data_split(min_dataset_rows=args.min_dataset_rows)
    config = ResearchRunConfig(
        units=args.units,
        monthly_target_yen=args.monthly_target_yen,
        max_drawdown_yen=args.max_drawdown_yen,
        slippage_pips=args.slippage_pips,
    )
    output_dir = PROJECT_ROOT / "research" / "strategy_search"
    rows = []
    interrupted = False
    try:
        candidates = itertools.islice(_candidate_strategies(), args.start_at - 1, args.start_at - 1 + args.max_candidates)
        for index, strategy in enumerate(candidates, start=args.start_at):
            try:
                research = _evaluate_pairs(strategy, split.research, output_dir, config)
                selection = _evaluate_pairs(strategy, [split.selection], output_dir, config)
                rows.append(_row(index, strategy, research, selection))
                if _should_print_progress(args.progress_every, index):
                    print(
                        f"{index:04d} {strategy.strategy_id} "
                        f"research={research['total_pnl']:.0f} selection={selection['total_pnl']:.0f} "
                        f"sel_score={_stability_score(selection):.1f}"
                    )
            except Exception as exc:
                rows.append(
                    {
                        "candidate_no": index,
                        "strategy_id": strategy.strategy_id,
                        "family": strategy.metadata.get("family"),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if _should_print_progress(args.progress_every, index):
                    print(f"{index:04d} {strategy.strategy_id} ERROR {type(exc).__name__}: {exc}")
            if _should_checkpoint(args.checkpoint_every, index):
                _save_results(rows, args.top)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Saving partial strategy search results...")

    result, csv_path, json_path = _save_results(rows, args.top)
    _print_top(result, args.top)
    print(f"Saved CSV: {csv_path}")
    print(f"Saved top JSON: {json_path}")
    if interrupted:
        print("Search was interrupted; saved partial results only.")
    print("Final holdout was not evaluated.")
    return 0


def _save_results(rows: list[dict], top: int) -> tuple[pd.DataFrame, Path, Path]:
    result = pd.DataFrame(rows)
    if not result.empty and "selection_stability_score" in result.columns:
        result = result.sort_values(
            [
                "selection_passed",
                "selection_positive_month_rate",
                "selection_stability_score",
                "research_positive_month_rate",
                "research_stability_score",
            ],
            ascending=[False, False, False, False, False],
        )
    report_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "strategy_candidate_search.csv"
    json_path = report_dir / "strategy_candidate_search_top.json"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(result.head(top).to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result, csv_path, json_path


def _candidate_strategies():
    yield from _range_reversion_candidates()
    yield from _range_position_candidates()
    yield from _trend_pullback_candidates()
    yield from _volatility_breakout_candidates()


def _range_reversion_candidates():
    for adx, bb, rsi, spread in itertools.product(
        [14, 16, 18, 20, 22, 25],
        [0.08, 0.10, 0.12, 0.15, 0.18, 0.20],
        [30, 34, 38, 42],
        [0.8, 1.0, 1.2, 1.5],
    ):
        yield StrategySpec(
            strategy_id=f"search_range_adx{adx:g}_bb{bb:g}_rsi{rsi:g}_spr{spread:g}",
            name="Search Range Reversion",
            hypothesis="Weak-trend Bollinger and RSI extremes may revert enough to pay spread costs.",
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", adx),
                        FeatureCondition("bb_position", "<=", bb),
                        FeatureCondition("rsi_14", "<=", rsi),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", adx),
                        FeatureCondition("bb_position", ">=", 1.0 - bb),
                        FeatureCondition("rsi_14", ">=", 100.0 - rsi),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
            ],
            metadata={"family": "range_reversion", "search_params": {"adx": adx, "bb": bb, "rsi": rsi, "spread": spread}},
        )


def _range_position_candidates():
    for adx, bb, pos, spread in itertools.product(
        [16, 18, 20, 22],
        [0.10, 0.15, 0.20],
        [0.12, 0.18, 0.25],
        [0.8, 1.0, 1.2],
    ):
        yield StrategySpec(
            strategy_id=f"search_pos_adx{adx:g}_bb{bb:g}_pos{pos:g}_spr{spread:g}",
            name="Search Range Boundary Reversion",
            hypothesis="Bollinger extremes near the recent 96-bar range boundary may identify cleaner reversions.",
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", adx),
                        FeatureCondition("bb_position", "<=", bb),
                        FeatureCondition("range_position_96", "<=", pos),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", adx),
                        FeatureCondition("bb_position", ">=", 1.0 - bb),
                        FeatureCondition("range_position_96", ">=", 1.0 - pos),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
            ],
            metadata={"family": "range_boundary", "search_params": {"adx": adx, "bb": bb, "pos": pos, "spread": spread}},
        )


def _trend_pullback_candidates():
    for rsi, macd_floor, spread in itertools.product([40, 45, 50], [-1.0, -0.5, 0.0], [0.8, 1.0, 1.2]):
        yield StrategySpec(
            strategy_id=f"search_pullback_rsi{rsi:g}_macd{macd_floor:g}_spr{spread:g}",
            name="Search Trend Pullback",
            hypothesis="In an established regime, shallow pullbacks may resume with lower reversal risk.",
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("regime_up", "==", 1),
                        FeatureCondition("rsi_14", "<=", rsi),
                        FeatureCondition("macd_hist_pips", ">=", macd_floor),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("regime_down", "==", 1),
                        FeatureCondition("rsi_14", ">=", 100.0 - rsi),
                        FeatureCondition("macd_hist_pips", "<=", -macd_floor),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
            ],
            metadata={"family": "trend_pullback", "search_params": {"rsi": rsi, "macd_floor": macd_floor, "spread": spread}},
        )


def _volatility_breakout_candidates():
    for adx, volatility, spread in itertools.product([18, 22, 26], [3.0, 4.5, 6.0], [0.8, 1.0, 1.2]):
        yield StrategySpec(
            strategy_id=f"search_breakout_adx{adx:g}_vol{volatility:g}_spr{spread:g}",
            name="Search Volatility Breakout",
            hypothesis="Directional regimes with rising volatility may continue far enough to cover costs.",
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("regime_up", "==", 1),
                        FeatureCondition("adx_14", ">=", adx),
                        FeatureCondition("volatility_20_pips", ">=", volatility),
                        FeatureCondition("macd_hist_pips", ">", 0),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("regime_down", "==", 1),
                        FeatureCondition("adx_14", ">=", adx),
                        FeatureCondition("volatility_20_pips", ">=", volatility),
                        FeatureCondition("macd_hist_pips", "<", 0),
                        FeatureCondition("spread_pips", "<=", spread),
                    ],
                ),
            ],
            metadata={"family": "volatility_breakout", "search_params": {"adx": adx, "volatility": volatility, "spread": spread}},
        )


def _evaluate_pairs(strategy: StrategySpec, pairs: list[DatasetPair], output_dir: Path, config: ResearchRunConfig) -> dict:
    evaluations = []
    metrics = []
    for pair in pairs:
        record = run_research_strategy(strategy, dataset_path=pair.dataset, candles_path=pair.candles, output_dir=output_dir, config=config)
        evaluations.append(record["evaluation"])
        metrics.append(record["backtest_metrics"])
    return _combine(evaluations, metrics, monthly_target_yen=config.monthly_target_yen, max_drawdown_yen=config.max_drawdown_yen)


def _combine(evaluations: list[dict], metrics: list[dict], *, monthly_target_yen: float, max_drawdown_yen: float) -> dict:
    monthly = _merge_monthly_pnl(evaluations)
    values = [monthly[month] for month in sorted(monthly)]
    total_pnl = sum(float(item.get("total_pnl", 0.0)) for item in evaluations)
    period_months = sum(float(item.get("period_months", 0.0)) for item in evaluations)
    max_drawdown = min(float(item.get("max_drawdown", 0.0)) for item in evaluations) if evaluations else 0.0
    trade_count = sum(int(item.get("trade_count", 0)) for item in evaluations)
    wins = sum(float(item.get("trade_count", 0)) * float(item.get("win_rate", 0.0)) / 100 for item in evaluations)
    gross_profit = sum(float(item.get("gross_profit", 0.0)) for item in metrics)
    gross_loss = sum(float(item.get("gross_loss", 0.0)) for item in metrics)
    threshold = monthly_target_yen if monthly_target_yen > 0 else 0.0
    positive_month_rate = float(sum(value > 0 for value in values) / len(values) * 100) if values else 0.0
    negative_flags = [value < 0 for value in values]
    passed_profit = bool(trade_count > 0 and total_pnl > 0) if monthly_target_yen <= 0 else total_pnl / period_months >= monthly_target_yen
    passed_calendar_months = bool(values and all(value > threshold for value in values))
    passed_drawdown = abs(max_drawdown) <= max_drawdown_yen
    return {
        "total_pnl": float(total_pnl),
        "monthly_pace": float(total_pnl / period_months) if period_months else 0.0,
        "max_drawdown": float(max_drawdown),
        "trade_count": int(trade_count),
        "win_rate": float(wins / trade_count * 100) if trade_count else 0.0,
        "profit_factor": gross_profit / abs(gross_loss) if gross_loss < 0 else None,
        "monthly_pnl": monthly,
        "positive_month_rate": positive_month_rate,
        "negative_month_count": int(sum(negative_flags)),
        "max_consecutive_negative_months": int(_max_consecutive_true(negative_flags)),
        "worst_month_pnl": float(min(values)) if values else 0.0,
        "passed": bool(passed_profit and passed_calendar_months and passed_drawdown),
    }


def _row(index: int, strategy: StrategySpec, research: dict, selection: dict) -> dict:
    return {
        "candidate_no": index,
        "strategy_id": strategy.strategy_id,
        "family": strategy.metadata.get("family"),
        "search_params": json.dumps(strategy.metadata.get("search_params", {}), ensure_ascii=False),
        "research_total_pnl": research["total_pnl"],
        "research_positive_month_rate": research["positive_month_rate"],
        "research_worst_month_pnl": research["worst_month_pnl"],
        "research_max_drawdown": research["max_drawdown"],
        "research_trade_count": research["trade_count"],
        "research_stability_score": _stability_score(research),
        "research_monthly_pnl": json.dumps(research["monthly_pnl"], ensure_ascii=False),
        "selection_total_pnl": selection["total_pnl"],
        "selection_positive_month_rate": selection["positive_month_rate"],
        "selection_worst_month_pnl": selection["worst_month_pnl"],
        "selection_max_drawdown": selection["max_drawdown"],
        "selection_trade_count": selection["trade_count"],
        "selection_stability_score": _stability_score(selection),
        "selection_monthly_pnl": json.dumps(selection["monthly_pnl"], ensure_ascii=False),
        "selection_passed": selection["passed"],
        "error": None,
    }


def _merge_monthly_pnl(evaluations: list[dict]) -> dict[str, float]:
    monthly: dict[str, float] = {}
    for evaluation in evaluations:
        for month, pnl in evaluation.get("monthly_pnl", {}).items():
            monthly[month] = monthly.get(month, 0.0) + float(pnl)
    return {month: float(monthly[month]) for month in sorted(monthly)}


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


def _print_top(result: pd.DataFrame, top: int) -> None:
    if result.empty:
        print("No candidates evaluated.")
        return
    columns = [
        "strategy_id",
        "family",
        "research_total_pnl",
        "research_positive_month_rate",
        "selection_total_pnl",
        "selection_positive_month_rate",
        "selection_max_drawdown",
        "selection_stability_score",
        "selection_passed",
    ]
    print(result[columns].head(top).to_string(index=False))


def _should_print_progress(progress_every: int, index: int) -> bool:
    return progress_every > 0 and index % progress_every == 0


def _should_checkpoint(checkpoint_every: int, index: int) -> bool:
    return checkpoint_every > 0 and index % checkpoint_every == 0


if __name__ == "__main__":
    raise SystemExit(main())
