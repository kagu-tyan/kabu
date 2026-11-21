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

from fxai.backtest.bracket import run_bracket_backtest
from fxai.config import AUDJPY, PROCESSED_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bracket backtest from decision predictions.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--max-hold-bars", type=int, default=4)
    parser.add_argument("--risk-pips", type=float, default=8.0)
    parser.add_argument("--reward-pips", type=float, default=12.0)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--units", type=int, default=1_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictions_path = Path(args.predictions)
    candles_path = Path(args.candles)
    predictions = pd.read_csv(predictions_path)
    candles = pd.read_parquet(candles_path)
    trades, equity, metrics = run_bracket_backtest(
        candles,
        predictions,
        AUDJPY,
        initial_cash=args.initial_cash,
        units=args.units,
        max_hold_bars=args.max_hold_bars,
        default_risk_pips=args.risk_pips,
        default_reward_pips=args.reward_pips,
    )

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "bracket_backtests"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{predictions_path.stem}_bracket_h{args.max_hold_bars}"
        f"_r{args.risk_pips:g}_tp{args.reward_pips:g}"
    )
    report_path = output_dir / f"{stem}_report.json"
    trades_path = output_dir / f"{stem}_trades.csv"
    equity_path = output_dir / f"{stem}_equity.csv"
    report_path.write_text(
        json.dumps(
            {
                "instrument": AUDJPY.symbol,
                "predictions": str(predictions_path),
                "candles": str(candles_path),
                "max_hold_bars": args.max_hold_bars,
                "risk_pips": args.risk_pips,
                "reward_pips": args.reward_pips,
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    equity.to_csv(equity_path, index=False, encoding="utf-8-sig")

    print(f"Total PnL: {metrics['total_pnl']:.0f} JPY")
    print(f"Trades: {metrics['trade_count']}")
    print(f"Win rate: {metrics['win_rate']:.1f}%")
    print(f"Max drawdown: {metrics['max_drawdown']:.0f} JPY")
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
