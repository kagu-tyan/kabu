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
    monthly_threshold = monthly_target_yen if monthly_target_yen > 0 else 0.0
    monthly = _monthly_pnl(trades, period_timestamps, threshold_yen=monthly_threshold)
    wins = trades[trades["pnl"] > 0] if not trades.empty else pd.DataFrame()
    losses = trades[trades["pnl"] < 0] if not trades.empty else pd.DataFrame()
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(losses["pnl"].sum()) if not losses.empty else 0.0
    profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else None
    if monthly_target_yen <= 0:
        passed_profit = len(trades) > 0 and total_pnl > 0
    else:
        passed_profit = monthly_pace >= monthly_target_yen
    passed_calendar_months = bool(monthly["all_months_above_threshold"])
    passed_drawdown = abs(max_drawdown) <= max_drawdown_yen

    passed = bool(passed_profit and passed_drawdown and passed_calendar_months)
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
        "monthly_pnl": monthly["monthly_pnl"],
        "positive_month_rate": monthly["positive_month_rate"],
        "negative_month_count": monthly["negative_month_count"],
        "max_consecutive_negative_months": monthly["max_consecutive_negative_months"],
        "worst_month_pnl": monthly["worst_month_pnl"],
        "monthly_profit_threshold_yen": float(monthly_threshold),
        "passed_calendar_months": passed_calendar_months,
        "passed_profit": bool(passed_profit),
        "passed_drawdown": bool(passed_drawdown),
        "passed": passed,
        "verdict": _verdict(passed_profit, passed_drawdown, passed_calendar_months),
        "monthly_pnl_policy": (
            "Realized PnL is assigned to the trade exit month. Open unrealized PnL is not counted in monthly PnL. "
            "Months with no closed trades are counted as 0 JPY and fail the positive-month condition."
        ),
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


def _monthly_pnl(trades: pd.DataFrame, period_timestamps: pd.Series, *, threshold_yen: float) -> dict:
    months = _calendar_months(period_timestamps)
    if not months:
        return {
            "monthly_pnl": {},
            "positive_month_rate": 0.0,
            "negative_month_count": 0,
            "max_consecutive_negative_months": 0,
            "worst_month_pnl": 0.0,
            "all_months_above_threshold": False,
        }

    pnl_by_month = {month: 0.0 for month in months}
    if not trades.empty and "exit_time" in trades.columns and "pnl" in trades.columns:
        data = trades.copy()
        data["exit_time"] = pd.to_datetime(data["exit_time"], utc=True)
        data["month"] = data["exit_time"].dt.strftime("%Y-%m")
        for month, pnl in data.groupby("month")["pnl"].sum().items():
            if month in pnl_by_month:
                pnl_by_month[month] = float(pnl)

    values = list(pnl_by_month.values())
    positive_count = sum(1 for value in values if value > 0)
    negative_flags = [value < 0 for value in values]
    return {
        "monthly_pnl": pnl_by_month,
        "positive_month_rate": float(positive_count / len(values) * 100),
        "negative_month_count": int(sum(negative_flags)),
        "max_consecutive_negative_months": int(_max_consecutive_true(negative_flags)),
        "worst_month_pnl": float(min(values)),
        "all_months_above_threshold": all(value > threshold_yen for value in values),
    }


def _calendar_months(timestamps: pd.Series) -> list[str]:
    if timestamps.empty:
        return []
    values = pd.to_datetime(timestamps, utc=True)
    start = values.min().tz_convert(None).to_period("M").to_timestamp()
    end = values.max().tz_convert(None).to_period("M").to_timestamp()
    return [str(month)[:7] for month in pd.period_range(start=start, end=end, freq="M")]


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
