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

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.research.evaluator import evaluate_research_result
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


WINDOWS = [
    (
        "july",
        "data/processed/AUDJPY/datasets/AUDJPY_M15_cached_2026-07-06_2026-07-28_h8_t5_dataset.parquet",
        "data/processed/AUDJPY/M15/AUDJPY_M15_cached_2026-07-06_2026-07-28.parquet",
    ),
    (
        "aug",
        "data/processed/AUDJPY/datasets/AUDJPY_M15_cached_2026-08-18_2026-09-02_h8_t5_dataset.parquet",
        "data/processed/AUDJPY/M15/AUDJPY_M15_cached_2026-08-18_2026-09-02.parquet",
    ),
    (
        "oct_nov",
        "data/processed/AUDJPY/datasets/AUDJPY_M15_cached_2026-10-16_2026-11-21_h8_t5_dataset.parquet",
        "data/processed/AUDJPY/M15/AUDJPY_M15_cached_2026-10-16_2026-11-21.parquet",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep range-reversion rule parameters across cached windows.")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for adx, bb, rsi, spread in itertools.product(
        [16, 18, 20, 22],
        [0.10, 0.12, 0.15, 0.18, 0.20],
        [32, 35, 38, 40],
        [1.0, 1.2, 1.5],
    ):
        strategy = _strategy(adx=adx, bb=bb, rsi=rsi, spread=spread)
        window_results = [_evaluate_window(strategy, name, dataset, candles, args.units, args.max_drawdown_yen) for name, dataset, candles in WINDOWS]
        total_pnl = sum(item["total_pnl"] for item in window_results)
        total_trades = sum(item["trade_count"] for item in window_results)
        pass_windows = sum(1 for item in window_results if item["passed"])
        active_windows = sum(1 for item in window_results if item["trade_count"] > 0)
        worst_drawdown = min(item["max_drawdown"] for item in window_results)
        rows.append(
            {
                "adx_max": adx,
                "bb_edge": bb,
                "rsi_edge": rsi,
                "spread_max": spread,
                "total_pnl": total_pnl,
                "total_trades": total_trades,
                "pass_windows": pass_windows,
                "active_windows": active_windows,
                "worst_drawdown": worst_drawdown,
                "avg_pnl_per_trade": total_pnl / total_trades if total_trades else 0.0,
                "window_results": window_results,
            }
        )

    results = pd.DataFrame(rows).sort_values(
        ["pass_windows", "active_windows", "total_pnl", "worst_drawdown", "avg_pnl_per_trade"],
        ascending=[False, False, False, False, False],
    )
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "range_reversion_sweep.csv"
    json_path = output_dir / "range_reversion_sweep_top.json"
    results.drop(columns=["window_results"]).to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(results.head(20).to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")

    display_columns = [
        "adx_max",
        "bb_edge",
        "rsi_edge",
        "spread_max",
        "total_pnl",
        "total_trades",
        "pass_windows",
        "active_windows",
        "worst_drawdown",
        "avg_pnl_per_trade",
    ]
    print(results[display_columns].head(20).to_string(index=False))
    print(f"Saved CSV: {csv_path}")
    print(f"Saved top JSON: {json_path}")
    return 0


def _strategy(*, adx: float, bb: float, rsi: float, spread: float) -> StrategySpec:
    upper_bb = 1.0 - bb
    upper_rsi = 100.0 - rsi
    return StrategySpec(
        strategy_id=f"range_sweep_adx{adx:g}_bb{bb:g}_rsi{rsi:g}_spr{spread:g}",
        name="Range Reversion Sweep",
        hypothesis="Parameter sweep candidate for weak-trend Bollinger/RSI mean reversion.",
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
                    FeatureCondition("bb_position", ">=", upper_bb),
                    FeatureCondition("rsi_14", ">=", upper_rsi),
                    FeatureCondition("spread_pips", "<=", spread),
                ],
            ),
        ],
    )


def _evaluate_window(
    strategy: StrategySpec,
    name: str,
    dataset_path: str,
    candles_path: str,
    units: int,
    max_drawdown_yen: float,
) -> dict:
    features = pd.read_parquet(PROJECT_ROOT / dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(PROJECT_ROOT / candles_path).sort_values("timestamp").reset_index(drop=True)
    signals_df = strategy.generate_signals(features)
    signal_by_time = {
        timestamp: signal
        for timestamp, signal in zip(pd.to_datetime(signals_df["timestamp"], utc=True), signals_df["signal"].astype(int))
    }
    candle_times = pd.to_datetime(candles["timestamp"], utc=True)
    signals = pd.Series([signal_by_time.get(timestamp, 0) for timestamp in candle_times], index=candles.index)
    result = run_backtest(candles, signals, AUDJPY, BacktestConfig(units=units))
    evaluation = evaluate_research_result(
        result.trades,
        result.equity_curve,
        signals_df["timestamp"],
        monthly_target_yen=0.0,
        max_drawdown_yen=max_drawdown_yen,
    )
    return {
        "window": name,
        "total_pnl": evaluation["total_pnl"],
        "trade_count": evaluation["trade_count"],
        "monthly_pace": evaluation["monthly_pace"],
        "max_drawdown": evaluation["max_drawdown"],
        "passed": evaluation["passed"],
        "verdict": evaluation["verdict"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
