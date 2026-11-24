"""Delayed, independent BUY/SELL shadows for a WAIT. Research only."""
from __future__ import annotations

from fxai.research.trader_replay import PIP, STEP, HORIZONS

POLICY = "wait_review_v1"
WARNING = (
    "Both directions are independent hypothetical trades, not a portfolio or an oracle strategy. "
    "Risk is fixed at the configured ceiling before looking at outcomes; no optimized stops, "
    "take profits, discretionary management, account drawdown or review-call budget simulation. "
    "Entry spread, gap, slippage, first hard stop and max hold use replay conventions. "
    "Gap fills can exceed nominal risk. No swap or commission beyond modeled spread/slippage. "
    "Positive hindsight PnL does not prove WAIT was wrong; overlapping decisions are not independent. "
    "No result is available until the original forecast horizon closes."
)


def review_wait(data, decision, config, as_of_index):
    """Return None until maturity, then evaluate both sides without future leakage."""
    if decision["action"] != "WAIT":
        raise ValueError("Only WAIT decisions can be reviewed")
    origin = decision["origin_index"]
    h = decision["forecast"]["horizon_bars"]
    if type(origin) is not int or origin < 0 or h not in HORIZONS:
        raise ValueError("Invalid WAIT origin or horizon")
    maturity = origin + h
    if as_of_index < maturity or maturity >= len(data):
        return None
    stamp = data.iloc[maturity]["timestamp"] + STEP
    risk = config.max_risk_pips
    result = {"policy": POLICY, "origin_index": origin,
              "decision_at": decision["known_at"], "known_at": stamp.isoformat(),
              "context": decision["observed_context"], "reason": decision["reason"],
              "forecast": decision["forecast"], "fixed_risk_pips": risk}
    if not data["timestamp"].iloc[origin:maturity+1].diff().iloc[1:].eq(STEP).all():
        return {**result, "status": "gap"}
    entry_i = origin + 1
    row = data.iloc[entry_i]
    spread = float((row["open_ask"] - row["open_bid"]) / PIP)
    gap = float(abs(row["open_mid"] - data.iloc[origin]["close_mid"]) / PIP)
    result.update(entry_spread_pips=round(spread, 6), entry_gap_pips=round(gap, 6),
                  actual_midpoint_pips=round(float((data.iloc[maturity]["close_mid"]
                                                   - data.iloc[origin]["close_mid"]) / PIP), 6))
    if spread > config.max_spread_pips or gap > config.max_entry_gap_pips:
        return {**result, "status": "entry_rejected", "rejection": "gap_or_spread"}
    if spread + 2 * config.slippage_pips >= risk:
        return {**result, "status": "entry_rejected", "rejection": "spread_vs_risk"}
    slip = config.slippage_pips * PIP
    target = min(maturity, entry_i + config.max_hold_bars - 1)

    def shadow(side):
        entry = float(row["open_ask" if side == 1 else "open_bid"]) + side * slip
        stop = entry - side * (risk * PIP - slip)
        quote = "bid" if side == 1 else "ask"
        terminal = float(data.iloc[target][f"close_{quote}"]) - side * slip
        exit_i, fill = target, terminal
        reason = "forecast_horizon" if target == maturity else "max_hold"
        for j in range(entry_i, target+1):
            candle = data.iloc[j]
            trigger = float(candle[f"{'low' if side == 1 else 'high'}_{quote}"])
            if side * (trigger - stop) <= 0:
                opening = float(candle[f"open_{quote}"])
                fill = (min(opening, stop) if side == 1 else max(opening, stop)) - side * slip
                exit_i, reason = j, "hard_stop"
                break
        return {"entry_index": entry_i, "entry_bar": row["timestamp"].isoformat(),
                "entry_price": entry, "initial_stop": stop, "exit_index": exit_i,
                "exit_bar": data.iloc[exit_i]["timestamp"].isoformat(),
                "exit_price": fill, "exit_reason": reason,
                "pnl_pips": round(side * (fill-entry) / PIP, 6),
                "pnl_yen": round(side * (fill-entry) * config.units, 6),
                "terminal_without_stop_pips": round(side * (terminal-entry) / PIP, 6)}

    buy, sell = shadow(1), shadow(-1)
    bp, sp = buy["pnl_pips"] > 0, sell["pnl_pips"] > 0
    classification = ("both_positive" if bp and sp else "buy_positive" if bp else
                      "sell_positive" if sp else "neither_positive")
    return {**result, "status": "completed", "buy": buy, "sell": sell,
            "classification": classification}


def summarize(waits, reviews):
    completed = [r for r in reviews if r["status"] == "completed"]
    return {"waits": len(waits), "completed": len(completed),
            "pending": len(waits)-len(reviews),
            "gap": sum(r["status"] == "gap" for r in reviews),
            "entry_rejected": sum(r["status"] == "entry_rejected" for r in reviews),
            **{k: sum(r["classification"] == k for r in completed)
               for k in ("buy_positive", "sell_positive", "both_positive", "neither_positive")},
            "by_side": {side: {
                "positive": sum(r[side]["pnl_pips"] > 0 for r in completed),
                "negative": sum(r[side]["pnl_pips"] < 0 for r in completed),
                "zero": sum(r[side]["pnl_pips"] == 0 for r in completed),
                "hard_stops": sum(r[side]["exit_reason"] == "hard_stop" for r in completed),
                "positive_terminal_but_stopped": sum(
                    r[side]["terminal_without_stop_pips"] > 0 and r[side]["exit_reason"] == "hard_stop"
                    for r in completed),
                "mean_pnl_pips": (round(sum(r[side]["pnl_pips"] for r in completed)/len(completed), 6)
                                  if completed else None)}
                for side in ("buy", "sell")}}
