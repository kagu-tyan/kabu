from __future__ import annotations

import pandas as pd


def evaluate_research_result(
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    period_timestamps: pd.Series,
    *,
    monthly_target_yen: float = 5_000.0,
    max_drawdown_yen: float = 10_000.0,
) -> dict:
    period_months = _period_months(period_timestamps)
    total_pnl = float(trades["pnl"].sum()) if not trades.empty else 0.0
    monthly_pace = total_pnl / period_months if period_months else 0.0
    max_drawdown = _max_drawdown(equity)
    wins = trades[trades["pnl"] > 0] if not trades.empty else pd.DataFrame()
    losses = trades[trades["pnl"] < 0] if not trades.empty else pd.DataFrame()
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(losses["pnl"].sum()) if not losses.empty else 0.0
    profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else None
    if monthly_target_yen <= 0:
        passed_profit = len(trades) > 0 and total_pnl > 0
    else:
        passed_profit = monthly_pace >= monthly_target_yen
    passed_drawdown = abs(max_drawdown) <= max_drawdown_yen

    return {
        "period_months": float(period_months),
        "total_pnl": total_pnl,
        "monthly_pace": float(monthly_pace),
        "monthly_target_yen": float(monthly_target_yen),
        "max_drawdown": float(max_drawdown),
        "max_drawdown_limit_yen": float(max_drawdown_yen),
        "trade_count": int(len(trades)),
        "win_rate": float(len(wins) / len(trades) * 100) if len(trades) else 0.0,
        "profit_factor": profit_factor,
        "passed_profit": bool(passed_profit),
        "passed_drawdown": bool(passed_drawdown),
        "passed": bool(passed_profit and passed_drawdown),
        "verdict": _verdict(passed_profit, passed_drawdown),
    }


def _period_months(timestamps: pd.Series) -> float:
    if timestamps.empty:
        return 0.0
    values = pd.to_datetime(timestamps, utc=True)
    days = max((values.max() - values.min()).total_seconds() / 86400, 1.0)
    return days / 30.4375


def _max_drawdown(equity: pd.DataFrame) -> float:
    if equity.empty or "equity" not in equity.columns:
        return 0.0
    peak = equity["equity"].cummax()
    return float((equity["equity"] - peak).min())


def _verdict(passed_profit: bool, passed_drawdown: bool) -> str:
    if passed_profit and passed_drawdown:
        return "PASS"
    if not passed_profit and not passed_drawdown:
        return "FAIL_PROFIT_AND_DRAWDOWN"
    if not passed_profit:
        return "FAIL_PROFIT"
    return "FAIL_DRAWDOWN"
