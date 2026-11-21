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
    parser = argparse.ArgumentParser(description="Evaluate trade performance by calendar period.")
    parser.add_argument("--trades", help="Trades CSV. Defaults to newest walk-forward trades file.")
    parser.add_argument("--monthly-target-yen", type=float, default=5_000.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trades_path = Path(args.trades) if args.trades else _latest_trades_file()
    trades = pd.read_csv(trades_path)
    if trades.empty:
        raise SystemExit(f"No trades found: {trades_path}")

    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
    trades["exit_month"] = trades["exit_time"].dt.strftime("%Y-%m")
    trades["exit_week"] = trades["exit_time"].dt.strftime("%G-W%V")

    month_report = _period_report(trades, "exit_month", args.monthly_target_yen, args.max_drawdown_yen)
    week_report = _period_report(trades, "exit_week", args.monthly_target_yen, args.max_drawdown_yen)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = trades_path.stem.replace("_trades", "")
    month_csv = output_dir / f"{stem}_by_month_target.csv"
    week_csv = output_dir / f"{stem}_by_week_target.csv"
    json_path = output_dir / f"{stem}_period_breakdown.json"

    month_report.to_csv(month_csv, index=False, encoding="utf-8-sig")
    week_report.to_csv(week_csv, index=False, encoding="utf-8-sig")
    payload = {
        "instrument": AUDJPY.symbol,
        "trades": str(trades_path),
        "monthly_target_yen": args.monthly_target_yen,
        "max_drawdown_yen": args.max_drawdown_yen,
        "months": month_report.to_dict(orient="records"),
        "weeks": week_report.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Monthly:")
    print(month_report.to_string(index=False))
    print("")
    print("Weekly:")
    print(week_report.to_string(index=False))
    print("")
    print(f"Saved month CSV: {month_csv}")
    print(f"Saved week CSV: {week_csv}")
    print(f"Saved JSON: {json_path}")
    return 0


def _period_report(
    trades: pd.DataFrame,
    period_column: str,
    monthly_target_yen: float,
    max_drawdown_yen: float,
) -> pd.DataFrame:
    rows = []
    for period, group in trades.groupby(period_column, sort=True):
        group = group.sort_values("exit_time").reset_index(drop=True)
        days = max((group["exit_time"].max() - group["entry_time"].min()).total_seconds() / 86400, 1.0)
        months = days / 30.4375
        total_pnl = float(group["pnl"].sum())
        monthly_pace = total_pnl / months if months else 0.0
        max_drawdown = _max_drawdown(group["pnl"])
        wins = group[group["pnl"] > 0]
        rows.append(
            {
                "period": str(period),
                "trade_count": int(len(group)),
                "total_pnl": total_pnl,
                "monthly_pace": monthly_pace,
                "max_drawdown": max_drawdown,
                "win_rate": float(len(wins) / len(group) * 100) if len(group) else 0.0,
                "passed_profit": bool(monthly_pace >= monthly_target_yen),
                "passed_drawdown": bool(abs(max_drawdown) <= max_drawdown_yen),
                "passed": bool(monthly_pace >= monthly_target_yen and abs(max_drawdown) <= max_drawdown_yen),
            }
        )
    return pd.DataFrame(rows)


def _max_drawdown(pnl: pd.Series) -> float:
    equity = pnl.cumsum()
    peak = equity.cummax()
    return float((equity - peak).min()) if not equity.empty else 0.0


def _latest_trades_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    candidates = list(data_dir.glob("*_trades.csv"))
    if not candidates:
        raise SystemExit("No walk-forward trades found. Run scripts/walk_forward_lightgbm.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
