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
    parser = argparse.ArgumentParser(description="Analyze latest AUD/JPY backtest or walk-forward trades.")
    parser.add_argument("--trades", help="Trades CSV. Defaults to newest walk-forward trades file.")
    parser.add_argument("--equity", help="Equity CSV. Defaults to matching equity file when available.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trades_path = Path(args.trades) if args.trades else _latest_trades_file()
    equity_path = Path(args.equity) if args.equity else _matching_equity_file(trades_path)

    trades = pd.read_csv(trades_path)
    if trades.empty:
        raise SystemExit(f"No trades found: {trades_path}")

    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
    trades["win"] = trades["pnl"] > 0
    trades["entry_hour_utc"] = trades["entry_time"].dt.hour
    trades["exit_date"] = trades["exit_time"].dt.date.astype(str)
    trades["exit_week"] = trades["exit_time"].dt.strftime("%G-W%V")
    trades["exit_month"] = trades["exit_time"].dt.strftime("%Y-%m")

    equity = pd.read_csv(equity_path) if equity_path and equity_path.exists() else pd.DataFrame()
    if not equity.empty:
        equity["timestamp"] = pd.to_datetime(equity["timestamp"], utc=True)

    report = {
        "instrument": AUDJPY.symbol,
        "trades": str(trades_path),
        "equity": str(equity_path) if equity_path else None,
        "summary": _summary(trades, equity),
        "by_side": _group_stats(trades, "side").to_dict(orient="records"),
        "by_entry_hour_utc": _group_stats(trades, "entry_hour_utc").to_dict(orient="records"),
        "by_exit_date": _group_stats(trades, "exit_date").to_dict(orient="records"),
        "by_exit_week": _group_stats(trades, "exit_week").to_dict(orient="records"),
        "by_exit_month": _group_stats(trades, "exit_month").to_dict(orient="records"),
        "worst_entry_hours_utc": _group_stats(trades, "entry_hour_utc")
        .sort_values(["total_pnl", "trade_count"], ascending=[True, False])
        .head(5)
        .to_dict(orient="records"),
    }

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = trades_path.stem.replace("_trades", "")
    report_path = output_dir / f"{stem}_analysis.json"
    side_path = output_dir / f"{stem}_by_side.csv"
    hour_path = output_dir / f"{stem}_by_entry_hour.csv"
    date_path = output_dir / f"{stem}_by_exit_date.csv"

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _group_stats(trades, "side").to_csv(side_path, index=False, encoding="utf-8-sig")
    _group_stats(trades, "entry_hour_utc").to_csv(hour_path, index=False, encoding="utf-8-sig")
    _group_stats(trades, "exit_date").to_csv(date_path, index=False, encoding="utf-8-sig")

    summary = report["summary"]
    print(f"Trades: {summary['trade_count']}")
    print(f"Total PnL: {summary['total_pnl']:.0f} JPY")
    print(f"Win rate: {summary['win_rate']:.1f}%")
    print(f"Max losing streak: {summary['max_losing_streak']}")
    print(f"Max drawdown: {summary['max_drawdown']:.0f} JPY")
    print(f"Worst hours UTC: {report['worst_entry_hours_utc']}")
    print(f"Saved report: {report_path}")
    return 0


def _summary(trades: pd.DataFrame, equity: pd.DataFrame) -> dict:
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] < 0]
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(losses["pnl"].sum()) if not losses.empty else 0.0
    profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else None

    max_drawdown = 0.0
    if not equity.empty and "equity" in equity.columns:
        max_drawdown = float((equity["equity"] - equity["equity"].cummax()).min())

    return {
        "trade_count": int(len(trades)),
        "total_pnl": float(trades["pnl"].sum()),
        "win_rate": float(trades["win"].mean() * 100),
        "profit_factor": profit_factor,
        "average_profit": float(wins["pnl"].mean()) if not wins.empty else 0.0,
        "average_loss": float(losses["pnl"].mean()) if not losses.empty else 0.0,
        "max_losing_streak": _max_losing_streak(trades["pnl"]),
        "max_drawdown": max_drawdown,
    }


def _group_stats(trades: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = (
        trades.groupby(column, dropna=False)
        .agg(
            trade_count=("pnl", "size"),
            total_pnl=("pnl", "sum"),
            average_pnl=("pnl", "mean"),
            win_rate=("win", "mean"),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["win_rate"] * 100
    return grouped.sort_values(column).reset_index(drop=True)


def _max_losing_streak(pnl: pd.Series) -> int:
    current = 0
    maximum = 0
    for value in pnl:
        if value < 0:
            current += 1
            maximum = max(maximum, current)
        else:
            current = 0
    return maximum


def _latest_trades_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    candidates = list(data_dir.glob("*_trades.csv"))
    if not candidates:
        raise SystemExit("No walk-forward trades found. Run scripts/walk_forward_lightgbm.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _matching_equity_file(trades_path: Path) -> Path | None:
    candidate = Path(str(trades_path).replace("_trades.csv", "_equity.csv"))
    return candidate if candidate.exists() else None


if __name__ == "__main__":
    raise SystemExit(main())
