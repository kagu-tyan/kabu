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
from fxai.backtest.strategies import moving_average_signal, wait_signal
from fxai.config import AUDJPY, PROCESSED_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a baseline backtest on AUD/JPY M15 data.")
    parser.add_argument("--data", help="Path to a M15 parquet file. Defaults to the newest AUDJPY M15 file.")
    parser.add_argument("--strategy", choices=["ma", "wait"], default="ma")
    parser.add_argument("--fast", type=int, default=8, help="Fast MA period for --strategy ma.")
    parser.add_argument("--slow", type=int, default=32, help="Slow MA period for --strategy ma.")
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--units", type=int, default=1_000, help="AUD units per trade.")
    parser.add_argument("--slippage-pips", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data) if args.data else _latest_m15_file()
    candles = pd.read_parquet(data_path).sort_values("timestamp").reset_index(drop=True)

    if args.strategy == "ma":
        signals = moving_average_signal(candles, fast=args.fast, slow=args.slow)
        strategy_name = f"ma_fast{args.fast}_slow{args.slow}"
    else:
        signals = wait_signal(candles)
        strategy_name = "wait"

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

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "backtests"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{data_path.stem}_{strategy_name}"
    metrics_path = output_dir / f"{stem}_metrics.json"
    trades_path = output_dir / f"{stem}_trades.csv"
    equity_path = output_dir / f"{stem}_equity.csv"

    metrics_payload = {
        "instrument": AUDJPY.symbol,
        "data": str(data_path),
        "strategy": strategy_name,
        "units": args.units,
        "slippage_pips": args.slippage_pips,
        "metrics": result.metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    result.trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(equity_path, index=False, encoding="utf-8-sig")

    print(f"Data: {data_path}")
    print(f"Strategy: {strategy_name}")
    print(f"Total PnL: {result.metrics['total_pnl']:.0f} JPY")
    print(f"Ending equity: {result.metrics['ending_equity']:.0f} JPY")
    print(f"Return: {result.metrics['return_pct']:.2f}%")
    print(f"Trades: {result.metrics['trade_count']}")
    print(f"Win rate: {result.metrics['win_rate']:.1f}%")
    print(f"Profit factor: {result.metrics['profit_factor']}")
    print(f"Max drawdown: {result.metrics['max_drawdown']:.0f} JPY")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved trades:  {trades_path}")
    print(f"Saved equity:  {equity_path}")
    return 0


def _latest_m15_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = [
        path
        for path in data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet")
        if not path.name.endswith("_quality.parquet")
    ]
    if not candidates:
        raise SystemExit("No M15 parquet found. Run scripts/download_audjpy.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
