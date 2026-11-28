"""Persistent trader replay memory.

This is research memory only: it recalls prior simulated decisions and matured
outcomes from saved replay logs. It never reads live broker state or final
holdout data by itself.

Winning experience is prioritized. Losses are kept as warnings, especially when
direction was right but timing/stop management failed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


KEYS = ("market_regime", "market_phase", "regime_volatility", "range_location_96")
NUMERIC = ("momentum_4", "momentum_16", "momentum_change_4", "body_balance",
           "upper_wick_ratio", "lower_wick_ratio", "rsi_change", "macd_hist_change",
           "pullback_atr", "rebound_atr", "regime_volatility_ratio",
           "regime_medium_direction_score", "regime_long_direction_score",
           "range_position_96", "dist_range_high_atr", "dist_range_low_atr")
SCALES = (2, 4, 2, 0.5, 0.3, 0.3, 15, 0.5, 4, 4, 0.7, 2, 2, 0.25, 2, 2)


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _decision_outcomes(record):
    waits = {r.get("origin_index"): r for r in record.get("wait_reviews", [])
             if isinstance(r, dict) and r.get("status") == "completed"}
    post_exit = {r.get("entry_index"): r for r in record.get("post_exit_reviews", [])
                 if isinstance(r, dict) and r.get("status") == "completed"}
    trades = {}
    for trade in record.get("trades", []):
        if not isinstance(trade, dict):
            continue
        origin = trade.get("original_decision", {}).get("origin_index")
        if isinstance(origin, int):
            diagnostic = post_exit.get(trade.get("entry_index"), {})
            trades[origin] = {
                "side": "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else "UNKNOWN",
                "pnl_yen": trade.get("pnl_yen"),
                "pnl_pips": trade.get("pnl_pips"),
                "exit_reason": trade.get("exit_reason"),
                "actual_exit_pips": diagnostic.get("actual_exit_pips"),
                "original_horizon_signed_direction_pips": diagnostic.get("original_horizon_signed_direction_pips"),
                "initial_stop_shadow": diagnostic.get("initial_stop_shadow"),
            }
    return waits, trades


def classify_outcome(outcome: dict | None) -> str:
    """Label a matured memory for ranking and probe safety."""
    if not isinstance(outcome, dict):
        return "unresolved"
    if outcome.get("type") == "wait_shadow":
        buy = outcome.get("buy_pnl_pips")
        sell = outcome.get("sell_pnl_pips")
        if _finite(buy) and (not _finite(sell) or buy > sell) and buy > 0:
            return "win_wait_buy"
        if _finite(sell) and (not _finite(buy) or sell > buy) and sell > 0:
            return "win_wait_sell"
        return "loss_wait"
    if outcome.get("type") == "executed_trade":
        exit_pips = outcome.get("actual_exit_pips")
        direction = outcome.get("original_horizon_signed_direction_pips")
        if _finite(exit_pips) and exit_pips > 0:
            return "win_executed"
        if _finite(direction) and direction > 0 and (not _finite(exit_pips) or exit_pips <= 0):
            return "direction_ok_timing_loss"
        return "loss_executed"
    return "unresolved"


def _rank_bucket(label: str) -> int:
    order = {
        "win_executed": 0,
        "win_wait_buy": 1,
        "win_wait_sell": 1,
        "direction_ok_timing_loss": 2,
        "loss_wait": 3,
        "loss_executed": 4,
        "unresolved": 5,
    }
    return order.get(label, 5)


def load_experience_bank(directory: Path, *, limit_files: int | None = None) -> list[dict]:
    if not directory.exists():
        return []
    memories = []
    paths = sorted(directory.glob("*.json"), reverse=True)
    if limit_files is not None:
        paths = paths[:limit_files]
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        waits, trades = _decision_outcomes(record)
        for event in record.get("journal", []):
            if not isinstance(event, dict) or event.get("event") != "decision":
                continue
            context = event.get("observed_context")
            if not isinstance(context, dict):
                continue
            origin = event.get("origin_index")
            outcome = None
            if event.get("action") == "WAIT" and origin in waits:
                review = waits[origin]
                outcome = {
                    "type": "wait_shadow",
                    "classification": review.get("classification"),
                    "actual_midpoint_pips": review.get("actual_midpoint_pips"),
                    "buy_pnl_pips": review.get("buy", {}).get("pnl_pips"),
                    "sell_pnl_pips": review.get("sell", {}).get("pnl_pips"),
                }
            elif origin in trades:
                outcome = {"type": "executed_trade", **trades[origin]}
            label = classify_outcome(outcome)
            known_at = event.get("known_at")
            month_of_year = known_at[5:7] if isinstance(known_at, str) and len(known_at) >= 7 else None
            memories.append({
                "memory_id": f"{path.stem}:{origin}",
                "known_at": known_at,
                "month_of_year": month_of_year,
                "action": event.get("action"),
                "context": context,
                "market_read": event.get("market_read"),
                "reason": event.get("reason"),
                "opportunity_review": event.get("opportunity_review"),
                "forecast": event.get("forecast"),
                "outcome": outcome,
                "outcome_label": label,
            })
    return memories


def _distance(memory_context: dict, current: dict) -> float:
    category_penalty = sum(memory_context.get(key) != current.get(key) for key in KEYS)
    numeric = []
    for key, scale in zip(NUMERIC, SCALES):
        a, b = memory_context.get(key), current.get(key)
        numeric.append(min(5.0, abs(a - b) / scale) if _finite(a) and _finite(b) else 2.0)
    return category_penalty + (sum(numeric) / len(numeric))


def _compact(row: dict, current: dict) -> dict:
    compact = {key: row.get(key) for key in (
        "memory_id", "known_at", "action", "market_read", "reason",
        "opportunity_review", "forecast", "outcome", "outcome_label"
    )}
    compact["context"] = {key: row["context"].get(key) for key in KEYS}
    compact["distance"] = round(_distance(row["context"], current), 4)
    return compact


def _winning_side(memory: dict) -> str | None:
    label = memory.get("outcome_label") or classify_outcome(memory.get("outcome"))
    outcome = memory.get("outcome") or {}
    if label == "win_executed":
        side = outcome.get("side") or memory.get("action")
        return side if side in ("BUY", "SELL") else None
    if label == "win_wait_buy":
        return "BUY"
    if label == "win_wait_sell":
        return "SELL"
    return None


def _memory_side(memory: dict) -> str | None:
    side = _winning_side(memory)
    if side:
        return side
    outcome = memory.get("outcome") or {}
    if outcome.get("type") == "executed_trade":
        side = outcome.get("side") or memory.get("action")
        return side if side in ("BUY", "SELL") else None
    if outcome.get("type") == "wait_shadow":
        buy = outcome.get("buy_pnl_pips")
        sell = outcome.get("sell_pnl_pips")
        if _finite(buy) and _finite(sell):
            return "BUY" if buy >= sell else "SELL"
    action = memory.get("action")
    return action if action in ("BUY", "SELL") else None


def _memory_pips(memory: dict, side: str | None = None) -> float | None:
    outcome = memory.get("outcome") or {}
    side = side or _memory_side(memory)
    if outcome.get("type") == "executed_trade":
        value = outcome.get("actual_exit_pips")
        return float(value) if _finite(value) else None
    if outcome.get("type") == "wait_shadow":
        key = "buy_pnl_pips" if side == "BUY" else "sell_pnl_pips"
        value = outcome.get(key)
        return float(value) if _finite(value) else None
    return None


def _same_context(memory: dict, current: dict) -> bool:
    context = memory.get("context") or {}
    return all(context.get(key) == current.get(key) for key in KEYS)


def _choose_probe(wait_shadows: list[dict], executed: list[dict]) -> dict:
    def avg(values):
        values = [float(v) for v in values if _finite(v)]
        return round(sum(values) / len(values), 6) if values else None

    buy_mean = avg(row.get("buy_pnl_pips") for row in wait_shadows)
    sell_mean = avg(row.get("sell_pnl_pips") for row in wait_shadows)
    buy_wins = sum(_finite(row.get("buy_pnl_pips")) and row["buy_pnl_pips"] > 0 for row in wait_shadows)
    sell_wins = sum(_finite(row.get("sell_pnl_pips")) and row["sell_pnl_pips"] > 0 for row in wait_shadows)

    candidate = None
    if len(wait_shadows) >= 3:
        if _finite(sell_mean) and sell_mean >= 3.0 and sell_wins >= 3 and sell_wins > buy_wins:
            candidate = {"side": "SELL", "reason": "nearest matured WAIT shadows favor SELL after costs",
                         "mean_pips": sell_mean, "positive_count": sell_wins, "sample_count": len(wait_shadows)}
        elif _finite(buy_mean) and buy_mean >= 3.0 and buy_wins >= 3 and buy_wins > sell_wins:
            candidate = {"side": "BUY", "reason": "nearest matured WAIT shadows favor BUY after costs",
                         "mean_pips": buy_mean, "positive_count": buy_wins, "sample_count": len(wait_shadows)}
    if candidate is None:
        return {"side": None, "reason": "insufficient positive edge in nearest matured memories"}

    side = candidate["side"]
    same_side = [row for row in executed if row.get("side") == side]
    if not same_side:
        candidate["quality"] = "wait_shadow_only"
        return candidate

    exit_mean = avg(row.get("actual_exit_pips") for row in same_side)
    wins = sum(_finite(row.get("actual_exit_pips")) and row["actual_exit_pips"] > 0 for row in same_side)
    direction_ok = sum(
        _finite(row.get("original_horizon_signed_direction_pips"))
        and row["original_horizon_signed_direction_pips"] > 0
        for row in same_side
    )
    hard_stops = sum(row.get("exit_reason") == "hard_stop" for row in same_side)
    if wins > 0 and (_finite(exit_mean) and exit_mean > 0):
        candidate["quality"] = "supported_by_executed_wins"
        candidate["executed_mean_pips"] = exit_mean
        candidate["executed_wins"] = wins
        return candidate
    if hard_stops >= max(1, len(same_side) // 2) and direction_ok >= hard_stops:
        return {
            "side": None,
            "reason": (
                f"similar {side} memories were direction-ok but timing/stop losses dominate; "
                "do not auto-probe the losing execution pattern"
            ),
            "blocked_side": side,
            "executed_mean_pips": exit_mean,
            "direction_ok": direction_ok,
            "hard_stops": hard_stops,
        }
    if _finite(exit_mean) and exit_mean <= 0 and wins == 0:
        return {
            "side": None,
            "reason": f"similar executed {side} trades are not winning yet; keep as warning, not auto-entry",
            "blocked_side": side,
            "executed_mean_pips": exit_mean,
        }
    candidate["quality"] = "mixed_executed_support"
    candidate["executed_mean_pips"] = exit_mean
    candidate["executed_wins"] = wins
    return candidate


def _loss_avoidance(wait_shadows: list[dict], executed: list[dict]) -> dict:
    """Identify sides that should not be copied in this context."""
    def avg(values):
        values = [float(v) for v in values if _finite(v)]
        return round(sum(values) / len(values), 6) if values else None

    avoid = []
    for side in ("BUY", "SELL"):
        side_exec = [row for row in executed if row.get("side") == side]
        exec_losses = sum(_finite(row.get("actual_exit_pips")) and row["actual_exit_pips"] <= 0
                          for row in side_exec)
        exec_wins = sum(_finite(row.get("actual_exit_pips")) and row["actual_exit_pips"] > 0
                        for row in side_exec)
        hard_stops = sum(row.get("exit_reason") == "hard_stop" for row in side_exec)
        exec_mean = avg(row.get("actual_exit_pips") for row in side_exec)
        key = "buy_pnl_pips" if side == "BUY" else "sell_pnl_pips"
        shadow_values = [row.get(key) for row in wait_shadows if _finite(row.get(key))]
        shadow_mean = avg(shadow_values)
        shadow_losses = sum(value <= 0 for value in shadow_values)
        shadow_wins = sum(value > 0 for value in shadow_values)
        reasons = []
        if len(side_exec) >= 3 and exec_losses >= 3 and exec_wins == 0:
            reasons.append(f"{side} executed memories are all non-positive")
        if len(side_exec) >= 3 and hard_stops >= 2 and (_finite(exec_mean) and exec_mean <= 0):
            reasons.append(f"{side} hard stops dominate similar executions")
        if len(shadow_values) >= 3 and shadow_losses >= 3 and shadow_wins == 0:
            reasons.append(f"{side} wait shadows are all non-positive")
        if len(shadow_values) >= 3 and _finite(shadow_mean) and shadow_mean <= -3.0:
            reasons.append(f"{side} wait-shadow mean is negative after costs")
        if reasons:
            avoid.append({
                "side": side,
                "reasons": reasons,
                "executed_n": len(side_exec),
                "executed_wins": exec_wins,
                "executed_losses": exec_losses,
                "executed_mean_pips": exec_mean,
                "wait_shadow_n": len(shadow_values),
                "wait_shadow_wins": shadow_wins,
                "wait_shadow_losses": shadow_losses,
                "wait_shadow_mean_pips": shadow_mean,
            })
    return {
        "avoid_sides": avoid,
        "policy": "avoid copying sides whose nearest matured memories are loss-dominant",
    }


def _winning_entry_gate(winning_rows: list[dict], loss_avoidance: dict,
                        context_gate: dict, current: dict) -> dict:
    blocked = {row.get("side") for row in loss_avoidance.get("avoid_sides", [])}
    aggregate_stats = context_gate.get("stats_by_side", {})
    aggregate_allowed = {row.get("side") for row in context_gate.get("allow_sides", [])}
    allowed = []
    for side in ("BUY", "SELL"):
        side_rows = [row for row in winning_rows if _winning_side(row) == side
                     and _distance(row["context"], current) <= 1.25]
        if not side_rows or side in blocked:
            continue
        # If this exact context has enough history, do not accept isolated wins
        # unless the aggregate context also has a positive edge.
        if (aggregate_stats.get(side, {}).get("samples", 0) >= 5
                and side not in aggregate_allowed):
            continue
        executed_wins = [
            row for row in side_rows
            if (row.get("outcome") or {}).get("type") == "executed_trade"
            and classify_outcome(row.get("outcome")) == "win_executed"
        ]
        wait_wins = [
            row for row in side_rows
            if (row.get("outcome") or {}).get("type") == "wait_shadow"
        ]
        if len(side_rows) >= 2 or executed_wins:
            allowed.append({
                "side": side,
                "winning_memories": len(side_rows),
                "executed_wins": len(executed_wins),
                "wait_shadow_wins": len(wait_wins),
                "nearest_distance": round(min(_distance(row["context"], current) for row in side_rows), 4),
                "examples": [_compact(row, current) for row in side_rows[:3]],
            })
    return {
        "allowed_sides": allowed,
        "policy": "BUY/SELL requires nearby winning memories and no loss-dominant exact-context aggregate",
    }


def _context_pattern_gate(memories: list[dict], current: dict) -> dict:
    """Aggregate exact context performance so one bad month shape can be avoided."""
    by_side = {"BUY": [], "SELL": []}
    for memory in memories:
        if memory.get("outcome") is None or not _same_context(memory, current):
            continue
        side = _memory_side(memory)
        if side not in by_side:
            continue
        value = _memory_pips(memory, side)
        if value is not None:
            by_side[side].append(value)
    stats = {}
    avoid = []
    allow = []
    for side, values in by_side.items():
        if not values:
            continue
        wins = sum(value > 0 for value in values)
        losses = sum(value <= 0 for value in values)
        mean = round(sum(values) / len(values), 6)
        row = {
            "side": side,
            "samples": len(values),
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / len(values), 6),
            "mean_pips": mean,
        }
        stats[side] = row
        if len(values) >= 5 and losses > wins and mean <= -1.0:
            avoid.append({**row, "reasons": ["exact context aggregate is loss-dominant"]})
        if len(values) >= 3 and wins > losses and mean >= 3.0:
            allow.append(row)
    return {
        "stats_by_side": stats,
        "avoid_sides": avoid,
        "allow_sides": allow,
        "policy": "exact context aggregate performance gates entries before repeating a monthly loss shape",
    }


def _month_pattern_gate(memories: list[dict], month_of_year: str | None) -> dict:
    """Guard recurring calendar-month failure without hardcoding a year."""
    if not month_of_year:
        return {"month_of_year": None, "stats_by_side": {}, "avoid_sides": [], "allow_sides": []}
    by_side = {"BUY": [], "SELL": []}
    for memory in memories:
        if memory.get("outcome") is None or memory.get("month_of_year") != month_of_year:
            continue
        side = _memory_side(memory)
        if side not in by_side:
            continue
        value = _memory_pips(memory, side)
        if value is not None:
            by_side[side].append(value)
    stats = {}
    avoid = []
    allow = []
    for side, values in by_side.items():
        if not values:
            continue
        wins = sum(value > 0 for value in values)
        losses = sum(value <= 0 for value in values)
        mean = round(sum(values) / len(values), 6)
        row = {"side": side, "samples": len(values), "wins": wins, "losses": losses,
               "win_rate": round(wins / len(values), 6), "mean_pips": mean,
               "month_of_year": month_of_year}
        stats[side] = row
        if len(values) >= 8 and losses > wins and mean <= -1.0:
            avoid.append({**row, "reasons": [f"month {month_of_year} aggregate is loss-dominant"]})
        if len(values) >= 5 and wins > losses and mean >= 3.0:
            allow.append(row)
    return {
        "month_of_year": month_of_year,
        "stats_by_side": stats,
        "avoid_sides": avoid,
        "allow_sides": allow,
        "policy": "calendar month aggregate performance gates recurring seasonal loss shapes",
    }


def retrieve_experience(memories: list[dict], current: dict, *, limit: int = 15,
                        known_at: str | None = None) -> dict:
    if not memories:
        return {"policy": "trader_experience_bank_v2", "memory_count": 0,
                "similar": [], "winning_playbooks": [], "loss_warnings": [],
                "outcome_evidence": {"n": 0}}
    ranked = sorted(memories, key=lambda row: (
        _distance(row["context"], current),
        _rank_bucket(row.get("outcome_label") or classify_outcome(row.get("outcome"))),
        row.get("outcome") is None,
        row["memory_id"],
    ))
    # Prefer matured outcomes first for evidence, then fill with nearest.
    with_outcome = [row for row in ranked if row.get("outcome") is not None]
    outcome_rows = sorted(
        with_outcome,
        key=lambda row: (
            _distance(row["context"], current),
            _rank_bucket(row.get("outcome_label") or classify_outcome(row.get("outcome"))),
            row["memory_id"],
        ),
    )[:limit]
    similar = [_compact(row, current) for row in ranked[:limit]]
    winning_playbooks = [
        _compact(row, current) for row in ranked
        if (row.get("outcome_label") or classify_outcome(row.get("outcome")))
        in {"win_executed", "win_wait_buy", "win_wait_sell"}
    ][:8]
    winning_rows = [
        row for row in ranked
        if (row.get("outcome_label") or classify_outcome(row.get("outcome")))
        in {"win_executed", "win_wait_buy", "win_wait_sell"}
    ][:24]
    loss_warnings = [
        _compact(row, current) for row in ranked
        if (row.get("outcome_label") or classify_outcome(row.get("outcome")))
        in {"direction_ok_timing_loss", "loss_executed", "loss_wait"}
    ][:8]

    def avg(values):
        values = [float(v) for v in values if _finite(v)]
        return round(sum(values) / len(values), 6) if values else None

    wait_shadows = [row["outcome"] for row in outcome_rows
                    if row["outcome"].get("type") == "wait_shadow"]
    executed = [row["outcome"] for row in outcome_rows
                if row["outcome"].get("type") == "executed_trade"]
    outcome_evidence = {
        "n": len(outcome_rows),
        "nearest": [
            {"memory_id": row["memory_id"], "distance": round(_distance(row["context"], current), 4),
             "action": row.get("action"),
             "outcome_label": row.get("outcome_label") or classify_outcome(row.get("outcome")),
             "outcome": row.get("outcome")}
            for row in outcome_rows
        ],
        "wait_shadow": {
            "n": len(wait_shadows),
            "buy_positive": sum(_finite(row.get("buy_pnl_pips")) and row["buy_pnl_pips"] > 0
                                for row in wait_shadows),
            "sell_positive": sum(_finite(row.get("sell_pnl_pips")) and row["sell_pnl_pips"] > 0
                                 for row in wait_shadows),
            "mean_buy_pips": avg(row.get("buy_pnl_pips") for row in wait_shadows),
            "mean_sell_pips": avg(row.get("sell_pnl_pips") for row in wait_shadows),
        },
        "executed_trade": {
            "n": len(executed),
            "positive": sum(_finite(row.get("actual_exit_pips")) and row["actual_exit_pips"] > 0
                            for row in executed),
            "mean_pips": avg(row.get("actual_exit_pips") for row in executed),
            "original_horizon_direction_positive": sum(
                _finite(row.get("original_horizon_signed_direction_pips"))
                and row["original_horizon_signed_direction_pips"] > 0
                for row in executed),
            "mean_original_horizon_direction_pips": avg(
                row.get("original_horizon_signed_direction_pips") for row in executed),
        },
    }
    outcome_evidence["evidence_probe"] = _choose_probe(wait_shadows, executed)
    outcome_evidence["loss_avoidance"] = _loss_avoidance(wait_shadows, executed)
    month_of_year = known_at[5:7] if isinstance(known_at, str) and len(known_at) >= 7 else None
    outcome_evidence["context_pattern_gate"] = _context_pattern_gate(memories, current)
    outcome_evidence["month_pattern_gate"] = _month_pattern_gate(memories, month_of_year)
    if outcome_evidence["context_pattern_gate"]["avoid_sides"]:
        existing = outcome_evidence["loss_avoidance"]["avoid_sides"]
        existing.extend({
            "side": row["side"],
            "reasons": row["reasons"],
            "context_samples": row["samples"],
            "context_win_rate": row["win_rate"],
            "context_mean_pips": row["mean_pips"],
        } for row in outcome_evidence["context_pattern_gate"]["avoid_sides"])
    if outcome_evidence["month_pattern_gate"]["avoid_sides"]:
        existing = outcome_evidence["loss_avoidance"]["avoid_sides"]
        existing.extend({
            "side": row["side"],
            "reasons": row["reasons"],
            "month_of_year": row["month_of_year"],
            "month_samples": row["samples"],
            "month_win_rate": row["win_rate"],
            "month_mean_pips": row["mean_pips"],
        } for row in outcome_evidence["month_pattern_gate"]["avoid_sides"])
    outcome_evidence["winning_entry_gate"] = _winning_entry_gate(
        winning_rows, outcome_evidence["loss_avoidance"],
        outcome_evidence["context_pattern_gate"], current)
    return {
        "policy": "trader_experience_bank_v2",
        "memory_count": len(memories),
        "warning": (
            "Prior replay memories are simulated research experience. "
            "Prefer winning_playbooks when the current location matches. "
            "Treat loss_warnings as avoid-repeat evidence, not as entries to copy."
        ),
        "winning_playbooks": winning_playbooks,
        "loss_warnings": loss_warnings,
        "outcome_evidence": outcome_evidence,
        "similar": similar,
    }
