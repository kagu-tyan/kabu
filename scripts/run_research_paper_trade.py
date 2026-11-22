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

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.research.registry import get_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a research strategy as paper trades.")
    parser.add_argument("--strategy-id", default="range_reversion_sweep_best_v1")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--slippage-pips", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    candles_path = Path(args.candles)
    strategy = get_strategy(args.strategy_id)
    features = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    signals_df = strategy.generate_signals(features)
    signals = _signals_to_candles(candles, signals_df)
    result = run_backtest(
        candles,
        signals,
        AUDJPY,
        BacktestConfig(
            initial_cash=args.initial_cash,
            units=args.units,
            slippage_pips=args.slippage_pips,
        ),
    )

    output_dir = PROJECT_ROOT / "research" / "paper_trades"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_path.stem}_{strategy.strategy_id}_paper_u{args.units}_slip{args.slippage_pips:g}"
    report_path = output_dir / f"{stem}_report.json"
    trades_path = output_dir / f"{stem}_trades.csv"
    equity_path = output_dir / f"{stem}_equity.csv"
    signals_path = output_dir / f"{stem}_signals.csv"
    report = {
        "instrument": AUDJPY.symbol,
        "strategy_id": strategy.strategy_id,
        "strategy_name": strategy.name,
        "hypothesis": strategy.hypothesis,
        "dataset": str(dataset_path),
        "candles": str(candles_path),
        "initial_cash": args.initial_cash,
        "units": args.units,
        "slippage_pips": args.slippage_pips,
        "metrics": result.metrics,
        "note": "Paper-trade replay only. No broker connection or live order execution.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    result.trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(equity_path, index=False, encoding="utf-8-sig")
    signals_df.to_csv(signals_path, index=False, encoding="utf-8-sig")

    print(f"Strategy: {strategy.strategy_id}")
    print(f"Total PnL: {result.metrics['total_pnl']:.0f} JPY")
    print(f"Trades: {result.metrics['trade_count']}")
    print(f"Win rate: {result.metrics['win_rate']:.1f}%")
    print(f"Max drawdown: {result.metrics['max_drawdown']:.0f} JPY")
    print(f"Saved report: {report_path}")
    print(f"Saved trades: {trades_path}")
    return 0


def _signals_to_candles(candles: pd.DataFrame, signals: pd.DataFrame) -> pd.Series:
    candle_times = pd.to_datetime(candles["timestamp"], utc=True)
    signal_by_time = {
        timestamp: signal
        for timestamp, signal in zip(pd.to_datetime(signals["timestamp"], utc=True), signals["signal"].astype(int))
    }
    return pd.Series([signal_by_time.get(timestamp, 0) for timestamp in candle_times], index=candles.index)


if __name__ == "__main__":
    raise SystemExit(main())
