"""Delayed, independent BUY/SELL shadows for a WAIT. Research only."""
from __future__ import annotations

import pandas as pd

from fxai.research.trader_replay import PIP, STEP, HORIZONS, KEYS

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


def review_wait(data, decision, config, as_of_index, *, scale=1):
    """Return None until maturity, then evaluate both sides without future leakage."""
    if decision["action"] != "WAIT":
        raise ValueError("Only WAIT decisions can be reviewed")
    origin = decision["origin_index"]
    h = decision["forecast"]["horizon_bars"]
    if type(origin) is not int or origin < 0 or h not in HORIZONS:
        raise ValueError("Invalid WAIT origin or horizon")
    step = STEP / scale
    maturity = origin + h*scale
    if as_of_index < maturity or maturity >= len(data):
        return None
    stamp = data.iloc[maturity]["timestamp"] + step
    risk = config.max_risk_pips
    result = {"policy": POLICY, "origin_index": origin,
              "decision_at": decision["known_at"], "known_at": stamp.isoformat(),
              "context": decision["observed_context"], "reason": decision["reason"],
              "forecast": decision["forecast"], "fixed_risk_pips": risk,
              **({"watch_plan": decision.get("watch_plan"), "execution_interval_minutes": 1} if scale == 15 else {})}
    if not data["timestamp"].iloc[origin:maturity+1].diff().iloc[1:].eq(step).all():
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
    target = min(maturity, entry_i + config.max_hold_bars*scale - 1)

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



LEARNING_PROMPT = """When wait_learning is supplied, inspect matured WAIT reviews. A WAIT has actual PnL zero; BUY and SELL shadows are separate fixed-risk hypothetical trades, not actions you could choose after seeing the future. Distinguish forecast direction, executable shadow PnL, first stop and terminal outcome without a stop. A profitable shadow does not prove WAIT was wrong, and an unprofitable shadow does not prove WAIT was right in all similar markets. Assess the original reason, what changed, and whether comparable evidence exists now. Explain the relevance or limitation of new WAIT evidence in learning_update while still interpreting forecast_feedback.required_review. Do not force an entry, widen risk, reverse a prediction mechanically, or treat overlapping samples as independent. A gap or entry rejection has no shadow PnL. No pending outcome is available. Research and historical frequencies are not mandatory rules."""


def learning_packet(reviews, current, known_at, previous_known_at=None):
    """Bounded, chronological recall; never rank examples by their outcomes."""
    now = pd.Timestamp(known_at)
    previous = pd.Timestamp(previous_known_at) if previous_known_at is not None else None
    available = sorted((r for r in reviews if pd.Timestamp(r["known_at"]) <= now),
                       key=lambda r: (pd.Timestamp(r["known_at"]), r["origin_index"]))
    new = [r for r in available if previous is None or pd.Timestamp(r["known_at"]) > previous]
    shown = new[-3:]
    shown_ids = {r["origin_index"] for r in shown}
    def relation(r):
        return sum(r["context"].get(k) == current.get(k) for k in KEYS
                   if current.get(k) is not None)
    related = sorted((r for r in available if r["status"] == "completed"
                      and r["origin_index"] not in shown_ids and relation(r) >= 2),
                     key=lambda r: (relation(r), pd.Timestamp(r["known_at"]), r["origin_index"]),
                     reverse=True)[:3]

    def compact(r):
        result = {k: r[k] for k in ("origin_index", "decision_at", "known_at", "context",
                                    "reason", "forecast", "fixed_risk_pips", "status")}
        for k in ("watch_plan", "execution_interval_minutes", "entry_spread_pips", "entry_gap_pips", "actual_midpoint_pips",
                  "classification", "rejection"):
            if k in r:
                result[k] = r[k]
        for side in ("buy", "sell"):
            if side in r:
                result[side] = {k: r[side][k] for k in ("exit_reason", "pnl_pips",
                                                       "terminal_without_stop_pips")}
        return result

    return {"warning": WARNING, "newly_available_count": len(new),
            "newly_available": [compact(r) for r in shown],
            "related": [compact(r) for r in related]}
