"""Causal delayed trade diagnostics. No orders, no API calls, no learned rules."""
from __future__ import annotations

from fxai.research.trader_replay import PIP, STEP

POLICY = "post_exit_review_v1"
WINDOWS = (4, 8)
WARNING = ("Retrospective single-trade diagnostics, not an executable strategy or proof of an edge. "
           "Post-exit windows exclude the exit candle. Initial-stop shadow ignores discretionary exits, "
           "tightening, portfolio drawdown and other trades; it is not a recommendation to widen stops. "
           "No lesson is available before all specified candles have closed.")


def maturity_index(trade, *, scale=1):
    original = trade["original_decision"]
    return max(trade["exit_index"] + max(WINDOWS)*scale,
               original["origin_index"] + original["forecast"]["horizon_bars"]*scale)


def review_trade(data, trade, config, as_of_index, *, scale=1):
    """Only read through the fixed maturity index, never through a future candle."""
    step = STEP / scale
    maturity = maturity_index(trade, scale=scale)
    if as_of_index < maturity or maturity >= len(data):
        return None
    original = trade["original_decision"]
    origin, entry, exit_i = original["origin_index"], trade["entry_index"], trade["exit_index"]
    horizon = origin + original["forecast"]["horizon_bars"]*scale
    if not 0 <= origin < entry <= exit_i <= maturity or entry != origin + 1:
        raise ValueError("Invalid trade indices")
    stamp = data.iloc[maturity]["timestamp"] + step
    record = {"policy": POLICY, "known_at": stamp.isoformat(), "entry_index": entry,
              "exit_index": exit_i, "entry_context": trade["entry_context"],
              "side": trade["side"], "exit_reason": trade["exit_reason"]}
    if not data["timestamp"].iloc[origin:maturity+1].diff().iloc[1:].eq(step).all():
        return {**record, "status": "gap"}
    side = trade["side"]
    quote = "bid" if side == 1 else "ask"
    slip = config.slippage_pips * PIP
    entry_price, exit_price = trade["entry_price"], trade["exit_price"]

    def signed(price, reference):
        return round(side * (float(price) - reference) / PIP, 6)

    def executable(row, field):
        return float(row[f"{field}_{quote}"]) - side * slip

    windows = {}
    for n in WINDOWS:
        path = data.iloc[exit_i+1:exit_i+n*scale+1]
        best = path[f"{'high' if side == 1 else 'low'}_{quote}"]
        worst = path[f"{'low' if side == 1 else 'high'}_{quote}"]
        windows[str(n)] = {
            "close_vs_actual_exit_pips": signed(executable(path.iloc[-1], "close"), exit_price),
            "best_vs_actual_exit_pips": max(signed(p-side*slip, exit_price) for p in best),
            "worst_vs_actual_exit_pips": min(signed(p-side*slip, exit_price) for p in worst)}
    actual = float((data.iloc[horizon]["close_mid"] - original["origin_mid"]) / PIP)
    realized = signed(exit_price, entry_price)
    shadow = {"status": "not_comparable"}
    # Fixed original horizon, not the most profitable later candle. Reconstruct
    # from entry, so a stop touched earlier cannot be resurrected after exit.
    if exit_i <= horizon and trade["exit_reason"] in ("hard_stop", "review_exit"):
        stop = trade["initial_stop"]
        target = min(horizon, entry + config.max_hold_bars*scale - 1)
        if exit_i <= target:
            fill = None
            for j in range(entry, target+1):
                row = data.iloc[j]
                trigger = float(row[f"{'low' if side == 1 else 'high'}_{quote}"])
                opening = float(row[f"open_{quote}"])
                if side * (trigger-stop) <= 0:
                    fill = (min(opening, stop) if side == 1 else max(opening, stop)) - side*slip
                    reason = "initial_stop"
                    break
            if fill is None:
                j = target
                fill = executable(data.iloc[j], "close")
                reason = "original_horizon" if target == horizon else "max_hold"
            shadow_pips = signed(fill, entry_price)
            shadow = {"status": "simulated", "exit_index": j,
                      "exit_bar": data.iloc[j]["timestamp"].isoformat(),
                      "exit_reason": reason, "exit_price": fill,
                      "pnl_pips": shadow_pips,
                      "difference_vs_actual_pips": round(shadow_pips-realized, 6)}
    return {**record, "status": "completed", "actual_exit_pips": realized,
            "entry_price": entry_price, "exit_price": exit_price,
            "initial_stop": trade["initial_stop"], "final_stop": trade["stop"],
            "stop_changes": len(trade["stop_history"])-1,
            "original_thesis": original["plan"]["thesis"],
            "original_forecast": original["forecast"],
            "original_horizon_actual_midpoint_pips": round(actual, 6),
            "original_horizon_signed_direction_pips": round(side*actual, 6),
            "post_exit_windows": windows, "initial_stop_shadow": shadow,
            "warning": WARNING}


def summarize(trades, reviews):
    complete = [r for r in reviews if r["status"] == "completed"]
    shadows = [r["initial_stop_shadow"]["difference_vs_actual_pips"] for r in complete
               if r["initial_stop_shadow"]["status"] == "simulated"]
    return {"trades": len(trades), "completed": len(complete),
            "gap": len(reviews)-len(complete), "pending": len(trades)-len(reviews),
            "comparable_initial_stop_shadows": len(shadows),
            "shadow_better": sum(x > 0 for x in shadows),
            "shadow_worse": sum(x < 0 for x in shadows),
            "shadow_equal": sum(x == 0 for x in shadows)}
