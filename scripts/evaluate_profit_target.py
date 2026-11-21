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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate whether a backtest meets the profit target.")
    parser.add_argument("--trades", help="Trades CSV. Defaults to newest bracket backtest trades.")
    parser.add_argument(
        "--period-source",
        help="Optional CSV with a timestamp column, such as predictions or equity. Use this to include no-trade periods.",
    )
    parser.add_argument("--monthly-target-yen", type=float, default=5_000.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=5_000.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trades_path = Path(args.trades) if args.trades else _latest_bracket_trades()
    trades = pd.read_csv(trades_path)
    if trades.empty:
        raise SystemExit(f"No trades found: {trades_path}")

    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
    if args.period_source:
        period_source = pd.read_csv(args.period_source)
        if "timestamp" not in period_source.columns:
            raise SystemExit(f"period-source must have a timestamp column: {args.period_source}")
        period_times = pd.to_datetime(period_source["timestamp"], utc=True)
        start = period_times.min()
        end = period_times.max()
    else:
        start = trades["entry_time"].min()
        end = trades["exit_time"].max()
    days = max((end - start).total_seconds() / 86400, 1)
    months = days / 30.4375
    total_pnl = float(trades["pnl"].sum())
    required_pnl = args.monthly_target_yen * months
    monthly_pace = total_pnl / months if months else 0.0
    max_drawdown = _max_drawdown_from_trades(trades)
    passed_profit = total_pnl >= required_pnl
    passed_drawdown = abs(max_drawdown) <= args.max_drawdown_yen
    passed = passed_profit and passed_drawdown

    report = {
        "instrument": AUDJPY.symbol,
        "trades": str(trades_path),
        "period_source": args.period_source,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days": float(days),
        "months": float(months),
        "total_pnl": total_pnl,
        "required_pnl": float(required_pnl),
        "monthly_pace": float(monthly_pace),
        "monthly_target_yen": args.monthly_target_yen,
        "max_drawdown": float(max_drawdown),
        "max_drawdown_limit": args.max_drawdown_yen,
        "passed_profit": passed_profit,
        "passed_drawdown": passed_drawdown,
        "passed": passed,
    }

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{trades_path.stem}_profit_target.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Period: {days:.1f} days ({months:.2f} months)")
    print(f"Total PnL: {total_pnl:.0f} JPY")
    print(f"Required PnL: {required_pnl:.0f} JPY")
    print(f"Monthly pace: {monthly_pace:.0f} JPY")
    print(f"Max drawdown: {max_drawdown:.0f} JPY")
    print(f"Passed: {passed}")
    print(f"Saved report: {output_path}")
    return 0


def _max_drawdown_from_trades(trades: pd.DataFrame) -> float:
    equity = trades["pnl"].cumsum()
    peak = equity.cummax()
    return float((equity - peak).min()) if not equity.empty else 0.0


def _latest_bracket_trades() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "bracket_backtests"
    candidates = list(data_dir.glob("*_trades.csv"))
    if not candidates:
        raise SystemExit("No bracket trades found. Run scripts/backtest_bracket_from_predictions.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
