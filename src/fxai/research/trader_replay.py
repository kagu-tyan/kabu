"""Chronological, research-only trader brain replay. No broker integration.

Candle timestamps are opening times; decisions see completed candles only.
The LLM provides explicit plans and revisions, never executable code or orders.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import deque
from copy import deepcopy
import math
import os
from typing import Callable

import numpy as np
import pandas as pd

from fxai.research.market_context import build_market_context

POLICY = "trader_replay_v12"
PIP = 0.01
STEP = pd.Timedelta(minutes=15)
HORIZONS = (4, 8, 16)
KEYS = ("market_regime", "market_phase", "regime_volatility", "range_location_96")
EXTRA_CONTEXT_KEYS = ("short_trend", "working_trend", "parent_trend",
                      "short_parent_alignment", "parent_trade_bias",
                      "dow_high_sequence", "dow_low_sequence",
                      "dow_trend", "dow_break")
EXTRA_NUMERIC_CONTEXT = ("atr_pips", "range_high_96", "range_low_96",
                         "dist_range_high_pips", "dist_range_low_pips",
                         "swing_high_16", "swing_low_16",
                         "dist_swing_high_pips", "dist_swing_low_pips",
                         "dow_last_swing_high", "dow_prev_swing_high",
                         "dow_last_swing_low", "dow_prev_swing_low",
                         "dow_invalidation_level", "dist_dow_invalidation_pips")
NUMERIC = ("momentum_4", "momentum_16", "momentum_change_4", "body_balance",
           "upper_wick_ratio", "lower_wick_ratio", "rsi_change", "macd_hist_change",
           "pullback_atr", "rebound_atr", "regime_volatility_ratio",
           "regime_medium_direction_score", "regime_long_direction_score",
           "range_position_96", "dist_range_high_atr", "dist_range_low_atr")
SCALES = np.array([2, 4, 2, 0.5, 0.3, 0.3, 15, 0.5, 4, 4, 0.7, 2, 2, 0.25, 2, 2])
ACTIONS = ("WAIT", "BUY", "SELL", "HOLD", "EXIT")


@dataclass(frozen=True)
class ReplayConfig:
    start_index: int = 2000
    bars: int = 48
    max_calls: int | None = 24  # None: no decision-call budget
    flat_interval: int = 4
    max_hold_bars: int = 32
    initial_cash: float = 100000.0
    units: int = 1000
    max_risk_pips: float = 15.0
    max_spread_pips: float = 3.0
    max_entry_gap_pips: float = 5.0
    slippage_pips: float = 0.2
    max_drawdown_yen: float = 2000.0
    forecast_horizon: int | None = None
    max_reflection_calls: int = 0
    post_exit_learning: bool = False
    wait_learning: bool = False
    dynamic_timing: bool = False
    experience_loss_guard: bool = False
    evidence_probe_trading: bool = False
    winning_playbook_only: bool = False
    parent_context_guard: bool = False
    terminal_decision: bool = False
    equity_floor_yen: float | None = None  # Optional fixed floor instead of peak drawdown.

    breakeven_trigger_pips: float | None = None  # Opt-in replay-only tightening.

    def validate(self):
        if self.breakeven_trigger_pips is not None and (
                isinstance(self.breakeven_trigger_pips, bool)
                or not isinstance(self.breakeven_trigger_pips, (int, float))
                or not math.isfinite(self.breakeven_trigger_pips)
                or self.breakeven_trigger_pips <= 0):
            raise ValueError("Breakeven trigger must be positive and finite")
        if type(self.terminal_decision) is not bool:
            raise ValueError("Invalid terminal decision flag")
        if type(self.parent_context_guard) is not bool:
            raise ValueError("Invalid parent context guard flag")
        if type(self.winning_playbook_only) is not bool:
            raise ValueError("Invalid winning playbook only flag")
        if type(self.experience_loss_guard) is not bool:
            raise ValueError("Invalid experience loss guard flag")
        if type(self.evidence_probe_trading) is not bool:
            raise ValueError("Invalid evidence probe trading flag")
        if type(self.dynamic_timing) is not bool:
            raise ValueError("Invalid dynamic timing flag")
        if type(self.wait_learning) is not bool:
            raise ValueError("Invalid WAIT learning flag")
        if type(self.post_exit_learning) is not bool:
            raise ValueError("Invalid post-exit learning flag")
        if type(self.max_reflection_calls) is not int or not 0 <= self.max_reflection_calls <= 100:
            raise ValueError("Invalid reflection call budget")
        if self.forecast_horizon is not None and (type(self.forecast_horizon) is not int or self.forecast_horizon not in HORIZONS):
            raise ValueError("Invalid fixed forecast horizon")
        if self.max_calls is not None and (type(self.max_calls) is not int or self.max_calls <= 0):
            raise ValueError("Invalid max_calls")
        for name in ("start_index", "bars", "flat_interval", "max_hold_bars", "units"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")
        for name in ("initial_cash", "max_risk_pips", "max_spread_pips",
                     "max_entry_gap_pips", "max_drawdown_yen"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Invalid {name}")
        if self.equity_floor_yen is not None and (
                isinstance(self.equity_floor_yen, bool)
                or not isinstance(self.equity_floor_yen, (int, float))
                or not math.isfinite(self.equity_floor_yen)
                or not 0 < self.equity_floor_yen < self.initial_cash):
            raise ValueError("Equity floor must be positive and below initial cash")
        if not math.isfinite(self.slippage_pips) or not 0 <= self.slippage_pips < self.max_risk_pips:
            raise ValueError("Invalid slippage")
        if self.max_risk_pips < max(1.0, self.slippage_pips + 0.1):
            raise ValueError("Risk ceiling below permitted minimum")


def _number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Expected numeric value")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Numeric value outside [{low}, {high}]")
    return float(value)


def _text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 600:
        raise ValueError("Expected nonempty explanation up to 600 characters")
    return value.strip()


def _current_opportunity_text(value):
    return _text(value)


def _opportunity_warnings(review):
    banned = ("近づいた場合", "接近した場合", "接近して", "到達した場合", "if price approaches",
              "if price reaches", "when price approaches", "when price reaches")
    warnings = []
    for field, text in review.items():
        if any(term in text for term in banned):
            warnings.append({"field": field, "issue": "future_hypothetical"})
    return warnings


def validate_decision(raw, position, config):
    """Normalize only allowlisted fields; never accept model-defined sizing."""
    if not isinstance(raw, dict):
        raise ValueError("Decision must be an object")
    raw_action = raw.get("action")
    action = "HOLD" if position and raw_action == "WAIT" else raw_action
    if action not in (("HOLD", "EXIT") if position else ("WAIT", "BUY", "SELL")):
        raise ValueError("Invalid action for position")
    forecast = raw.get("forecast")
    if not isinstance(forecast, dict) or type(forecast.get("horizon_bars")) is not int or forecast["horizon_bars"] not in HORIZONS:
        raise ValueError("Invalid forecast horizon")
    if config.forecast_horizon is not None and forecast["horizon_bars"] != config.forecast_horizon:
        raise ValueError("Forecast must use configured fixed horizon")
    probs = {k: _number(forecast.get(k), 0, 1) for k in ("up", "flat", "down")}
    if abs(sum(probs.values()) - 1) > 0.011:
        raise ValueError("Scenario probabilities must sum to 1")
    result = {"action": action, "market_read": _text(raw.get("market_read")),
              "reason": _text(raw.get("reason")),
              "difference_from_expectation": _text(raw.get("difference_from_expectation")),
              "forecast": {"horizon_bars": forecast["horizon_bars"], **probs,
                           "expected_move_pips": _number(forecast.get("expected_move_pips"), -500, 500)}}
    if action != raw_action:
        result["action_repair"] = {"from": raw_action, "to": action,
                                   "reason": "WAIT while holding is treated as HOLD"}
    if not position:
        review = raw.get("opportunity_review")
        if not isinstance(review, dict):
            result["opportunity_review"] = {
                "buy_case": "missing",
                "sell_case": "missing",
                "wait_condition": "missing",
            }
            result["opportunity_review_warnings"] = [{"field": "opportunity_review", "issue": "missing"}]
        else:
            result["opportunity_review"] = {
                "buy_case": _current_opportunity_text(review.get("buy_case")),
                "sell_case": _current_opportunity_text(review.get("sell_case")),
                "wait_condition": _current_opportunity_text(review.get("wait_condition")),
            }
            result["opportunity_review_warnings"] = _opportunity_warnings(result["opportunity_review"])
    if action in ("BUY", "SELL"):
        # Accept both the prompt's flat fields and the normalized nested plan.
        # Do not guess when the model supplies contradictory values.
        fields = ("thesis", "invalidation", "extension_condition", "risk_pips")
        nested = raw.get("plan")
        if nested is not None and not isinstance(nested, dict):
            raise ValueError("Entry plan must be an object")
        nested = nested or {}
        for field in fields:
            if field in raw and field in nested and raw[field] != nested[field]:
                raise ValueError(f"Conflicting entry plan field: {field}")
        plan = {field: raw[field] if field in raw else nested.get(field) for field in fields}
        result["plan"] = {"thesis": _text(plan["thesis"]),
                          "invalidation": _text(plan["invalidation"]),
                          "extension_condition": _text(plan["extension_condition"]),
                          "risk_pips": _number(plan["risk_pips"], max(1.0, config.slippage_pips + 0.1), config.max_risk_pips)}
    if action == "HOLD":
        # A new protective price is optional; it can only tighten in execution.
        result["protective_price"] = None if raw.get("protective_price") is None else _number(raw["protective_price"], 0.0001, 100000)
        result["updated_expectation"] = _text(raw.get("updated_expectation", raw.get("reason")))
    return result


def prepare_candles(candles):
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    if data["timestamp"].isna().any() or data["timestamp"].duplicated().any():
        raise ValueError("Invalid timestamps")
    data = data.sort_values("timestamp").reset_index(drop=True)
    for side in ("bid", "ask", "mid"):
        cols = [f"{name}_{side}" for name in ("open", "high", "low", "close")]
        data[cols] = data[cols].astype(float)
        if not np.isfinite(data[cols]).all().all() or (data[cols] <= 0).any().any():
            raise ValueError("Invalid prices")
        o, h, l, c = (data[k] for k in cols)
        if ((h < o) | (h < c) | (l > o) | (l > c) | (h < l)).any():
            raise ValueError("Invalid OHLC")
    for name in ("open", "high", "low", "close"):
        if (data[f"{name}_ask"] < data[f"{name}_bid"]).any():
            raise ValueError("Crossed bid/ask")
    return data


def _context(row):
    categories = {k: str(row[k]) for k in KEYS}
    categories.update({k: str(row[k]) for k in EXTRA_CONTEXT_KEYS if k in row})
    numeric = {k: round(float(row[k]), 5) if math.isfinite(float(row[k])) else None for k in NUMERIC}
    numeric.update({
        k: round(float(row[k]), 5) if k in row and math.isfinite(float(row[k])) else None
        for k in EXTRA_NUMERIC_CONTEXT
    })
    return {**categories, **numeric}


class Experience:
    """Market outcomes mature only after their horizon has completed.

    Non-overlapping anchor grid per horizon; no selection by outcome.
    Similarity compares causal features and never looks at the future return.
    """
    def __init__(self, data, context):
        self.data = data
        self.context = context
        self.last = -1
        self.samples = {h: [] for h in HORIZONS}

    def advance(self, index):
        if index < self.last:
            raise ValueError("Experience cannot move backwards")
        for end in range(self.last + 1, index + 1):
            for h in HORIZONS:
                start = end - h
                if start < 0 or start % h or not self.context.iloc[start]["context_ready"]:
                    continue
                past = self.data.iloc[start:end + 1]
                if not past["timestamp"].diff().iloc[1:].eq(STEP).all():
                    continue
                origin = float(past.iloc[0]["close_mid"])
                future = past.iloc[1:]
                row = self.context.iloc[start]
                self.samples[h].append({
                    "at": self.data.iloc[start]["timestamp"].isoformat(),
                    "known_at": (self.data.iloc[end]["timestamp"] + STEP).isoformat(),
                    "context": _context(row),
                    "return_pips": round((float(future.iloc[-1]["close_mid"]) - origin) / PIP, 4),
                    "up_excursion_pips": round(max(0.0, (float(future["high_mid"].max()) - origin) / PIP), 4),
                    "down_excursion_pips": round(max(0.0, (origin - float(future["low_mid"].min())) / PIP), 4),
                })
        self.last = index

    def retrieve(self, current):
        packets = []
        for h, records in self.samples.items():
            same_regime = [r for r in records if r["context"][KEYS[0]] == current[KEYS[0]]]
            exact = [r for r in same_regime if all(r["context"][k] == current[k] for k in KEYS)]
            same_phase = [r for r in same_regime if r["context"][KEYS[1]] == current[KEYS[1]]]
            def distance(r):
                a, b = r["context"], current
                values = [min(5.0, abs(a[k]-b[k])/s) if a[k] is not None and b[k] is not None else 2.0
                          for k, s in zip(NUMERIC, SCALES)]
                return float(np.mean(values)) + sum(a[k] != b[k] for k in KEYS[1:])
            candidates = sorted(same_regime, key=distance)[:4]
            def stats(rs):
                if not rs:
                    return {"n": 0}
                v = np.array([r["return_pips"] for r in rs])
                return {"n": len(rs), "up_frequency": float(np.mean(v >= 5)),
                        "down_frequency": float(np.mean(v <= -5)), "flat_frequency": float(np.mean(np.abs(v) < 5)),
                        "median_move_pips": float(np.median(v)),
                        "move_quantiles_10_90": np.quantile(v, [.1, .9]).tolist(),
                        "median_up_excursion_pips": float(np.median([r["up_excursion_pips"] for r in rs])),
                        "median_down_excursion_pips": float(np.median([r["down_excursion_pips"] for r in rs]))}
            packets.append({"horizon_bars": h, "exact_context": stats(exact),
                            "same_regime_phase": stats(same_phase), "same_regime_baseline": stats(same_regime),
                            "similar_cases": [{**r, "distance": round(distance(r), 4)} for r in candidates]})
        return packets


def forecast_benchmarks(experience_packet, horizon):
    """Pre-decision, causal comparators; not signals or calibrated probabilities.

    Historical median is a simple point predictor for absolute-error comparison.
    A fixed minimum sample count is a heuristic, not statistical significance.
    """
    evidence = next(p for p in experience_packet if p["horizon_bars"] == horizon)
    uniform = {"up": 1/3, "flat": 1/3, "down": 1/3, "point_pips": 0.0}
    historical = {**uniform, "source": "uniform_fallback", "n": 0}
    for key in ("exact_context", "same_regime_phase", "same_regime_baseline"):
        stats = evidence[key]
        if stats["n"] >= 20:
            historical = {**{k: stats[k+"_frequency"] for k in ("up", "flat", "down")},
                          "point_pips": stats["median_move_pips"], "source": key, "n": stats["n"]}
            break
    return {"uniform_zero": uniform, "historical": historical}


def model_evidence_packet(packet):
    """Keep execution gates internal; give the trader observations, not permissions."""
    def clean(value):
        if isinstance(value, list):
            return [clean(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in ("loss_avoidance", "winning_entry_gate", "opportunity_entry_gate",
                       "evidence_probe", "avoid_sides", "allow_sides", "location_playbook",
                       "primary_candidate", "opposing_candidate", "wait_only_if"):
                continue
            if key in ("context_pattern_gate", "month_pattern_gate"):
                if isinstance(item, dict):
                    result[key.replace("_gate", "_statistics")] = clean({
                        k: v for k, v in item.items()
                        if k in ("stats_by_side", "month_of_year", "samples", "context", "matched_context")
                    })
                continue
            if key in ("warning", "evidence_warning") and isinstance(item, str):
                result[key] = "Use completed observations to improve the next decision. Keep executed fills, comparison simulations and pending outcomes distinct."
                continue
            result[key] = clean(item)
        return result
    result = clean(packet)
    # Experimental presentation-only ablation. Execution and journal stay unchanged.
    if os.getenv("FXAI_HIDE_UNREALIZED_PNL") == "1" and result.get("position"):
        result["position"].pop("unrealized_pips", None)
        result["position"].pop("notified_profit_tier", None)
        result.pop("equity_yen", None)
        for event in result.get("market_notification", []):
            if event.get("event") == "position_profit_milestone":
                event.clear()
                event["event"] = "position_review"
    return result


def location_playbook(current):
    """Causal location hint for the LLM; it is not an executable signal."""
    location = current.get("range_location_96")
    regime = current.get("market_regime")
    phase = current.get("market_phase")
    base = {
        "current_location": location,
        "current_regime": regime,
        "current_phase": phase,
        "instruction": "Evaluate this exact location now. Do not describe only a future hypothetical setup.",
    }
    if location == "lower_edge":
        return {**base, "primary_candidate": "range-edge BUY mean reversion",
                "opposing_candidate": "SELL downside breakout continuation",
                "wait_only_if": "No rejection/rebound evidence and downside continuation risk remains too strong after costs."}
    if location == "upper_edge":
        return {**base, "primary_candidate": "range-edge SELL mean reversion",
                "opposing_candidate": "BUY upside breakout continuation",
                "wait_only_if": "No rejection/fade evidence and upside continuation risk remains too strong after costs."}
    if location == "lower_half":
        return {**base, "primary_candidate": "prepare/evaluate BUY if lower-half stabilization is present",
                "opposing_candidate": "SELL if lower-half weakness is becoming breakdown",
                "wait_only_if": "Price is not close enough to the edge and neither stabilization nor breakdown is clear."}
    if location == "upper_half":
        return {**base, "primary_candidate": "prepare/evaluate SELL if upper-half rejection is present",
                "opposing_candidate": "BUY if upper-half strength is becoming breakout",
                "wait_only_if": "Price is not close enough to the edge and neither rejection nor breakout is clear."}
    if location == "center":
        return {**base, "primary_candidate": "center-chop WAIT unless breakout momentum is unusually clear",
                "opposing_candidate": "BUY or SELL only with strong directional evidence after costs",
                "wait_only_if": "Expected move is too small relative to spread, slippage and stop distance."}
    return {**base, "primary_candidate": "classify transition before entering",
            "opposing_candidate": "avoid false certainty in mixed/unknown location",
            "wait_only_if": "Context is not specific enough for bounded risk."}


def apply_evidence_probe(decision, packet, config):
    """Research-only probe: convert timid WAIT into bounded experience."""
    if not config.evidence_probe_trading or packet["position"] or decision["action"] != "WAIT":
        return decision
    evidence = (packet.get("past_trader_experience", {})
                .get("outcome_evidence", {}))
    opportunity = (evidence.get("opportunity_entry_gate", {}) or {}).get("leading_side")
    probe = evidence.get("evidence_probe", {}) or {}
    side = (opportunity or {}).get("side") or probe.get("side")
    if side not in ("BUY", "SELL"):
        return decision
    context_reason = _entry_context_guard_reason(side, packet.get("context") or {}, automatic=True)
    if context_reason:
        review = decision.get("opportunity_review") or {
            "buy_case": "not available",
            "sell_case": "not available",
            "wait_condition": "entry context guard",
        }
        review["wait_condition"] = context_reason[:600]
        return {
            **decision,
            "opportunity_probe_guard": {
                "blocked_side": side,
                "reason": context_reason,
                "policy": "automatic probes must align with parent and Dow context",
            },
            "opportunity_review": review,
        }
    guard = _experience_probe_reentry_guard(side, packet)
    if guard:
        review = decision.get("opportunity_review") or {
            "buy_case": "not available",
            "sell_case": "not available",
            "wait_condition": "experience probe reentry guard",
        }
        review["wait_condition"] = guard["reason"][:600]
        return {
            **decision,
            "opportunity_probe_guard": guard,
            "opportunity_review": review,
        }
    risk, risk_guard = _evidence_probe_risk_pips(side, packet, config)
    if risk_guard:
        review = decision.get("opportunity_review") or {
            "buy_case": "not available",
            "sell_case": "not available",
            "wait_condition": "range structural stop guard",
        }
        review["wait_condition"] = risk_guard["reason"][:600]
        return {
            **decision,
            "opportunity_probe_guard": risk_guard,
            "opportunity_review": review,
        }
    original = decision["action"]
    reason = (opportunity or {}).get("reason") or probe.get("reason", "")
    result = {**decision, "model_action": original, "action": side,
              "evidence_probe_override": probe,
              "opportunity_entry_gate": opportunity,
              "plan": {
                  "thesis": f"Research probe from nearest matured memories: {reason}",
                  "invalidation": "Probe is invalidated by the fixed stop or by evidence changing against the recalled edge.",
                  "extension_condition": "Hold only while price moves in the probe direction without violating the risk plan.",
                  "risk_pips": risk,
              }}
    return result


def _evidence_probe_risk_pips(side: str, packet: dict, config) -> tuple[float, dict | None]:
    context = packet.get("context") or {}
    minimum = max(1.0, config.slippage_pips + 0.1)
    risk_budget = config.max_risk_pips
    current_mid = packet.get("current_mid")
    spread = packet.get("spread_pips") or 0.0
    buffer = max(1.5, float(spread) + 2 * config.slippage_pips)
    if context.get("parent_trade_bias") == "range_tactics":
        boundary = context.get("range_low_96") if side == "BUY" else context.get("range_high_96")
        boundary_name = "range boundary"
    elif ((side == "BUY" and context.get("dow_trend") == "up_structure")
          or (side == "SELL" and context.get("dow_trend") == "down_structure")):
        boundary = context.get("dow_invalidation_level")
        boundary_name = "Dow invalidation"
    else:
        boundary = context.get("swing_low_16") if side == "BUY" else context.get("swing_high_16")
        boundary_name = "recent swing"
    if not (isinstance(current_mid, (int, float)) and isinstance(boundary, (int, float))
            and math.isfinite(current_mid) and math.isfinite(boundary)):
        return max(minimum, min(8.0, risk_budget)), None
    if (side == "BUY" and float(boundary) >= float(current_mid)) or (
            side == "SELL" and float(boundary) <= float(current_mid)):
        return min(8.0, risk_budget), {
            "blocked_side": side,
            "reason": (
                f"current price has already crossed the {boundary_name} invalidation line; "
                "wait for a new structure instead of probing with a meaningless tight stop"
            ),
            "risk_budget_pips": risk_budget,
            "policy": "automatic probes require an unbroken structural invalidation line",
        }
    if side == "BUY":
        structural = (float(current_mid) - min(float(current_mid), float(boundary))) / PIP + buffer
    else:
        structural = (max(float(current_mid), float(boundary)) - float(current_mid)) / PIP + buffer
    risk = max(minimum, round(structural, 4))
    if risk > risk_budget:
        return min(8.0, risk_budget), {
            "blocked_side": side,
            "reason": (
                f"structural stop beyond the {boundary_name} would need {risk:.1f}p, "
                f"above max_risk_pips {risk_budget:.1f}p; wait until price is closer to invalidation"
            ),
            "required_risk_pips": risk,
            "risk_budget_pips": risk_budget,
            "policy": "automatic probes must be close enough for the structural invalidation line",
        }
    return risk, None


def _entry_context_guard_reason(side: str, context: dict, *, automatic: bool) -> str | None:
    bias = context.get("parent_trade_bias")
    location = context.get("range_location_96")
    dow_trend = context.get("dow_trend")
    if bias == "mixed_parent_wait_for_clarity":
        if automatic:
            return "parent trend is mixed; do not auto-probe without clearer higher-timeframe bias"
        if not ((side == "BUY" and dow_trend == "up_structure")
                or (side == "SELL" and dow_trend == "down_structure")):
            return "parent trend is mixed and Dow structure does not clearly support this side"
    if bias == "range_tactics":
        edge_side = (side == "BUY" and location == "lower_edge") or (side == "SELL" and location == "upper_edge")
        if not edge_side:
            return "parent range entries must wait for the matching range edge, not the middle of the range"
    if bias in ("prefer_buy", "buy_pullback_or_wait", "buy_bias_wait_for_resume") and side == "SELL":
        return "parent up-bias blocks this SELL unless structure has clearly broken"
    if bias in ("prefer_sell", "sell_rally_or_wait", "sell_bias_wait_for_resume") and side == "BUY":
        return "parent down-bias blocks this BUY unless structure has clearly broken"
    return None


def _probe_setup_signature(context: dict | None) -> dict:
    """Coarse setup identity for preventing repeated forced probes."""
    context = context or {}
    signature = {key: context.get(key) for key in KEYS}
    for key, step in (("range_position_96", 0.15),
                      ("dist_range_high_atr", 0.5),
                      ("dist_range_low_atr", 0.5)):
        value = context.get(key)
        signature[key] = round(float(value) / step) if isinstance(value, (int, float)) and math.isfinite(value) else None
    for key in ("momentum_4", "momentum_16"):
        value = context.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            signature[key + "_sign"] = 1 if value > 0 else -1 if value < 0 else 0
        else:
            signature[key + "_sign"] = None
    return signature


def _location_family(location: str | None) -> str | None:
    if location in ("upper_edge", "upper_half"):
        return "upper_zone"
    if location in ("lower_edge", "lower_half"):
        return "lower_zone"
    if location == "center":
        return "center"
    return location


def _same_probe_setup(previous: dict | None, current: dict | None) -> bool:
    previous = previous or {}
    current = current or {}
    if _location_family(previous.get("range_location_96")) != _location_family(current.get("range_location_96")):
        return False
    regime_match = previous.get("market_regime") == current.get("market_regime")
    phase_match = previous.get("market_phase") == current.get("market_phase")
    if not (regime_match or phase_match):
        return False
    prev_pos = previous.get("range_position_96")
    curr_pos = current.get("range_position_96")
    if isinstance(prev_pos, (int, float)) and isinstance(curr_pos, (int, float)):
        return abs(float(prev_pos) - float(curr_pos)) <= 0.25
    return True


def _experience_probe_reentry_guard(side: str, packet: dict) -> dict | None:
    same_side_history = [
        row for row in packet.get("recent_probe_outcomes", [])
        if row.get("side") == side
    ]
    same_side = [
        row for row in packet.get("recent_probe_outcomes", [])
        if row.get("side") == side and row.get("same_setup")
    ]
    same_side_losses = [
        row for row in same_side_history
        if isinstance(row.get("realized_pips"), (int, float)) and math.isfinite(row["realized_pips"])
        and row["realized_pips"] <= 0
    ]
    if not same_side and len(same_side_losses) < 2:
        return None
    latest = same_side[0] if same_side else same_side_losses[0]
    latest_pips = latest.get("realized_pips")
    if isinstance(latest_pips, (int, float)) and math.isfinite(latest_pips) and latest_pips <= 0:
        direction_pips = latest.get("original_horizon_signed_direction_pips")
        if isinstance(direction_pips, (int, float)) and math.isfinite(direction_pips) and direction_pips > 0:
            reason = (
                f"same setup {side} probe just lost despite direction later being favorable; "
                "require a better entry location or wider evidence, not the same forced re-entry"
            )
        elif not same_side and len(same_side_losses) >= 2:
            reason = (
                f"{side} forced probes already lost twice in this replay window; "
                "require fresh model-side evidence instead of another automatic entry"
            )
        else:
            reason = (
                f"same setup {side} probe just lost; require fresh evidence before repeating the forced entry"
            )
        return {
            "blocked_side": side,
            "reason": reason,
            "last_exit_reason": latest.get("exit_reason"),
            "last_realized_pips": latest_pips,
            "last_entry_index": latest.get("entry_index"),
            "policy": "do not repeat the same failed forced-probe setup",
        }
    if len(same_side) >= 2:
        return {
            "blocked_side": side,
            "reason": f"same setup {side} forced probe already ran twice in this replay window; wait for a new setup",
            "probe_count": len(same_side),
            "policy": "limit repeated forced probes from the same evidence",
        }
    return None


def _recent_probe_outcomes(trades: list[dict], current: dict, post_exit_reviews: list[dict]) -> list[dict]:
    diagnostics = {
        row.get("entry_index"): row for row in post_exit_reviews
        if isinstance(row, dict) and row.get("status") == "completed"
    }
    rows = []
    for trade in reversed(trades[-12:]):
        decision = trade.get("original_decision") or {}
        if decision.get("model_action") != "WAIT":
            continue
        if not (decision.get("evidence_probe_override") or decision.get("opportunity_entry_gate")):
            continue
        side = "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else None
        if side not in ("BUY", "SELL"):
            continue
        diagnostic = diagnostics.get(trade.get("entry_index"), {})
        realized = (trade.get("reflection") or {}).get("realized_pips")
        rows.append({
            "side": side,
            "same_setup": _same_probe_setup(decision.get("observed_context"), current),
            "origin_index": decision.get("origin_index"),
            "entry_index": trade.get("entry_index"),
            "exit_index": trade.get("exit_index"),
            "exit_reason": trade.get("exit_reason"),
            "realized_pips": realized,
            "pnl_yen": trade.get("pnl_yen"),
            "original_horizon_signed_direction_pips": diagnostic.get("original_horizon_signed_direction_pips"),
        })
    return rows


def apply_experience_loss_guard(decision, packet):
    """Avoid copying sides whose nearest matured memories are loss-dominant."""
    if packet["position"] or decision["action"] not in ("BUY", "SELL"):
        return decision
    loss_avoidance = (packet.get("past_trader_experience", {})
                      .get("outcome_evidence", {})
                      .get("loss_avoidance", {}))
    avoid = loss_avoidance.get("avoid_sides") or []
    matching = [row for row in avoid if row.get("side") == decision["action"]]
    if not matching:
        return decision
    guard = matching[0]
    original = decision["action"]
    review = decision.get("opportunity_review") or {
        "buy_case": "not available",
        "sell_case": "not available",
        "wait_condition": "experience loss guard",
    }
    review["wait_condition"] = (
        "similar matured memories are loss-dominant for this side: "
        + "; ".join(guard.get("reasons") or ["loss-dominant memories"])
    )[:600]
    return {
        **decision,
        "model_action": original,
        "action": "WAIT",
        "experience_loss_guard": guard,
        "opportunity_review": review,
    }


def apply_winning_playbook_gate(decision, packet, config):
    """When enabled, only open trades backed by nearby winning memories."""
    if (not config.winning_playbook_only or packet["position"]
            or decision["action"] not in ("BUY", "SELL")):
        return decision
    gate = (packet.get("past_trader_experience", {})
            .get("outcome_evidence", {})
            .get("winning_entry_gate", {}))
    allowed = gate.get("allowed_sides") or []
    if any(row.get("side") == decision["action"] for row in allowed):
        return decision
    original = decision["action"]
    review = decision.get("opportunity_review") or {
        "buy_case": "not available",
        "sell_case": "not available",
        "wait_condition": "winning playbook gate",
    }
    review["wait_condition"] = (
        "no nearby winning playbook permits this side; require proven similar wins before entry"
    )
    return {
        **decision,
        "model_action": original,
        "action": "WAIT",
        "winning_playbook_gate": {
            "blocked_side": original,
            "allowed_sides": allowed,
            "policy": gate.get("policy"),
        },
        "opportunity_review": review,
    }


def apply_parent_context_guard(decision, packet):
    if packet["position"] or decision["action"] not in ("BUY", "SELL"):
        return decision
    reason = _entry_context_guard_reason(decision["action"], packet.get("context") or {}, automatic=False)
    if not reason:
        return decision
    review = decision.get("opportunity_review") or {
        "buy_case": "not available",
        "sell_case": "not available",
        "wait_condition": "parent context guard",
    }
    review["wait_condition"] = reason[:600]
    return {
        **decision,
        "model_action": decision["action"],
        "action": "WAIT",
        "parent_context_guard": {
            "blocked_side": decision["action"],
            "reason": reason,
            "policy": "entries must align with parent trend, range edge and Dow structure",
        },
        "opportunity_review": review,
    }


def forecast_score_summary(scored):
    def avg(values):
        return float(np.mean(values)) if values else None
    result = {"n": len(scored), "model_brier": avg([f["brier"] for f in scored]),
              "model_mae_pips": avg([f["absolute_error_pips"] for f in scored])}
    for key in ("uniform_zero", "historical"):
        result[key] = {
            "mean_brier": avg([f["benchmark_scores"][key]["brier"] for f in scored]),
            "mean_absolute_error_pips": avg([f["benchmark_scores"][key]["absolute_error_pips"] for f in scored])}
    result["historical_fallback_count"] = sum(
        f["benchmarks"]["historical"]["source"] == "uniform_fallback" for f in scored)
    return result


def forecast_feedback(data, index, forecasts, previous_decision, *, scale=1):
    """Give factual feedback on matured forecasts and unfinished progress.
    
    All outcomes must already be known at the current completed bar.
    Never treat partial progress as the final forecast error.
    """
    now = data.iloc[index]["timestamp"]
    mid = float(data.iloc[index]["close_mid"])
    previous_index = previous_decision["origin_index"] if previous_decision else -1
    scored = sorted(
        (f for f in forecasts if f["status"] == "scored"
         and f["index"] + scale*f["forecast"]["horizon_bars"] <= index),
        key=lambda f: (f["index"] + scale*f["forecast"]["horizon_bars"], f["index"]),
    )
    def summary(f):
        predicted = f["forecast"]["expected_move_pips"]
        return {"forecast_index": f["index"], "origin": f["known_at_origin"],
                "resolved_at": f["known_at"], "horizon_bars": f["forecast"]["horizon_bars"],
                "predicted_pips": round(predicted, 4), "actual_pips": round(f["actual_pips"], 4),
                "actual_minus_predicted_pips": round(f["actual_pips"]-predicted, 4),
                "outcome": f["outcome"],
                "probabilities": {k: f["forecast"][k] for k in ("up", "flat", "down")},
                "brier": round(f["brier"], 6)}
    new = [summary(f) for f in scored
           if f["index"] + scale*f["forecast"]["horizon_bars"] > previous_index]
    pending = []
    for f in forecasts[-16:]:
        elapsed = index - f["index"]
        if (f["status"] == "pending" and 0 < elapsed < scale*f["forecast"]["horizon_bars"]
                and now - data.iloc[f["index"]]["timestamp"] == STEP/scale*elapsed):
            pending.append({"forecast_index": f["index"], "origin": f["known_at_origin"],
                            "elapsed_bars": elapsed/scale, "horizon_bars": f["forecast"]["horizon_bars"],
                            "predicted_final_pips": f["forecast"]["expected_move_pips"],
                            "actual_so_far_pips": round((mid-f["origin_mid"])/PIP, 4)})
    bias = []
    for h in HORIZONS:
        group = [f for f in scored if f["forecast"]["horizon_bars"] == h][-8:]
        if group:
            bias.append({"horizon_bars": h, "n": len(group),
                         "mean_predicted_pips": round(float(np.mean([f["forecast"]["expected_move_pips"] for f in group])), 4),
                         "mean_actual_pips": round(float(np.mean([f["actual_pips"] for f in group])), 4),
                         "mean_actual_minus_predicted_pips": round(float(np.mean([f["actual_pips"]-f["forecast"]["expected_move_pips"] for f in group])), 4),
                         "outcome_counts": {k: sum(f["outcome"] == k for f in group) for k in ("up","flat","down")}})
    moves = {}
    for h in HORIZONS:
        if index >= h*scale and now-data.iloc[index-h*scale]["timestamp"] == STEP*h:
            moves[str(h)] = round((mid-float(data.iloc[index-h*scale]["close_mid"]))/PIP, 4)
    return {"newly_resolved": new, "latest_resolved": [summary(f) for f in scored[-6:]],
            "required_review": new[-1] if new else None, "pending_progress": pending,
            "recent_bias_by_horizon": bias, "recent_completed_move_pips_by_bars": moves,
            "warning": "Recent forecasts can overlap and are not independent. Bias is diagnostic, not a direction signal. Pending progress is not a final outcome."}


def validate_forecast_review(raw, feedback):
    """Attach program-owned facts and separately validate the model's explanation.

    The factual review is evidence supplied to the model, not proof that the
    model understood it. Ignore any model-supplied copy of these fields.
    """
    expected = feedback["required_review"]
    review = None if expected is None else {
        k: expected[k] for k in ("forecast_index", "predicted_pips", "actual_pips")
    }
    try:
        learning_update = _text(raw.get("learning_update"))
    except ValueError:
        raise ValueError("learning_update must be a nonempty explanation up to 600 characters") from None
    return {"forecast_review": review, "forecast_review_source": "program",
            "learning_update": learning_update}


SYSTEM_PROMPT = """利用可能な情報から相場全体の構造、現在の価格位置、勢い、支持抵抗、ボラティリティ、変化の前兆を理解せよ。
過去にも同じようなパターンがあるはずだ、探せ
そして利益をもってこい
手段は択ばないので、相場を理解し確実に利益をとってきなさい
エントリーしないと勝てないことを学べ
初期ストップはエントリー価格から、ストップ更新時は現在価格から、最低10pips離して設定せよ。

If fixed_forecast_horizon is not null, use that exact horizon_bars. Otherwise choose 4, 8 or 16.
Write all explanatory text in Japanese; keep JSON keys, action names and numeric values unchanged.
When holding, read the immutable original thesis and subsequent decisions. Compare actual progress to original and latest forecast.
If post_exit_learning is supplied, use completed diagnostics to identify concrete improvements in entry, direction, stop placement and exit timing. Compare actual fills with alternative paths and formulate a testable improvement for the current market. Do not widen an existing stop or infer pending outcomes.
Do not automatically exit just because a forecast target is reached; reassess extension or invalidation. Do not widen risk.
Return only one JSON object. All six base top-level fields are required on every decision:
action, market_read, reason, difference_from_expectation, learning_update, forecast, plus the action-specific fields when applicable.
The program attaches factual forecast review records automatically. Do not return forecast_review or copy its identifier. Interpret the supplied evidence in learning_update. At the first decision explain initial evidence and uncertainty.
action: WAIT/BUY/SELL when flat, HOLD/EXIT when holding.
market_read: your own concise read of the current market location and phase, in Japanese, <=600 characters. Do not merely repeat provided labels. Describe whether price is near a range edge, range center, breakout/rejection area, pullback, trend continuation or transition, and what would invalidate that read.
Use observed_context.range_location_96 as optional evidence; your own market read takes precedence.
When flat, opportunity_review is also required: {buy_case:string, sell_case:string, wait_condition:string}. It must compare the best BUY and best SELL setup for this exact location before choosing WAIT/BUY/SELL. wait_condition must name the concrete missing evidence if action is WAIT.
Use any relevant evidence to compare current opportunities.
Judge the current opportunity using available evidence; explain anticipated price developments and the conditions that would invalidate your thesis.
reason and difference_from_expectation: nonempty explicit explanations, each <=600 characters.
learning_update: Japanese explanation <=600 characters. Use completed forecast, WAIT and exit reviews to identify a specific mistake or successful behavior, propose an improvement hypothesis and explain how it affects the current decision. If no new result, use existing experience and current observations. Do not repeat generic caveats or invent outcomes.
forecast: {horizon_bars:4 or 8 or 16, up: probability, flat: probability, down: probability, expected_move_pips: signed number}.
Probabilities sum to 1. Up means midpoint rises >=5 pips at horizon, down falls >=5, flat otherwise.
For BUY/SELL also give thesis, invalidation, extension_condition (strings <=600 chars) and risk_pips within allowed bounds.
For HOLD also give updated_expectation (string <=600 chars) and protective_price (null or absolute JPY stop price; tighten only).
No invented probabilities from small samples; uncertainty is allowed. No promises of profitability.
You choose the initial protective stop distance and discretionary profit-taking or loss-cutting EXIT. The simulator executes your protective stop and enforces account drawdown, size and execution limits. A WAIT also produces a forecast."""


ACTIVE_OPPORTUNITY_PROMPT = """Anticipate the next market move rather than waiting for every confirmation. Evaluate BUY, SELL and WAIT independently. Use experience to improve timing and execution, not to avoid all risk. Take calculated opportunities when supported by your own thesis after costs; WAIT when no credible opportunity exists. Respect account and execution limits."""


REFLECTION_FIELDS = ("entry_assessment", "management_assessment", "exit_assessment",
                     "forecast_assessment", "lesson", "applicability", "uncertainty", "test_hypothesis")
REFLECTION_PROMPT = """You are the same experimental AUD/JPY trader reviewing one completed trade.
Review only the supplied evidence. A profitable trade may contain mistakes; a losing trade may be well managed.
Separate the original plan, proposed stop changes, actually applied stops, executable fills, and completed forecasts.
Do not treat an unfinished forecast or intrabar price movement as a completed forecast.
No exit-bar OHLC or post-exit price path is supplied; do not invent it or assert a better counterfactual fill.
Assess whether the entry, management and exit followed the thesis and risk plan, and how the forecasts differed from observed results.
Identify a specific conditional lesson, its applicable market context, reasons it may fail, and a falsifiable hypothesis for future research.
A single trade cannot establish an edge or a causal market law. The lesson is provisional, not a mandatory trading rule.
Return only one JSON object with all eight fields: entry_assessment, management_assessment, exit_assessment,
forecast_assessment, lesson, applicability, uncertainty, test_hypothesis.
Each field must be a nonempty Japanese explanation of at most 600 characters. No trade instructions or executable code."""


def validate_self_review(raw):
    if not isinstance(raw, dict):
        raise ValueError("Reflection must be an object")
    return {key: _text(raw.get(key)) for key in REFLECTION_FIELDS}


def replay(candles, decide: Callable[[dict], dict], config=None, *, reflect: Callable[[dict], dict] | None = None,
           experience_memories: list[dict] | None = None, minute_candles=None, minute_attention=None):
    """Return explicit decision journal, completed trades, and forecast scoring.

    The callback receives only the packet as of that completed bar. No orders.
    """
    config = config or ReplayConfig()
    config.validate()
    if config.max_reflection_calls and reflect is None:
        raise ValueError("Reflection budget requires a callback")
    data = prepare_candles(candles)
    if config.start_index + config.bars > len(data):
        raise ValueError("Replay range outside research candles")
    # Truncate before computing context. Existing context features are causal.
    end = config.start_index + config.bars - 1
    data = data.iloc[:end + 1].copy()
    market_data = data
    market_context = build_market_context(market_data)
    minute_mode = minute_candles is not None
    if minute_attention is not None and not minute_mode:
        raise ValueError("Minute attention requires M1 candles")
    scale = 15 if minute_mode else 1
    step = STEP / scale
    start = config.start_index
    if minute_mode:
        from fxai.research.minute_monitor import MarketMonitor, partial_m15
        market_monitor = MarketMonitor()
        if config.dynamic_timing:
            raise ValueError("Use either minute monitoring or legacy dynamic timing")
        first = market_data.iloc[start]["timestamp"] + STEP - step
        last_minute = market_data.iloc[end]["timestamp"] + STEP - step
        data = prepare_candles(minute_candles)
        data = data[data["timestamp"] <= last_minute].reset_index(drop=True)
        # Keep only minutes in the original allowed M15 bars, not excluded dates.
        data = data[data["timestamp"].dt.floor("15min").isin(market_data["timestamp"])].reset_index(drop=True)
        start = int(data["timestamp"].searchsorted(first))
        end = len(data)-1
        if start < 1 or start > end or data.iloc[start]["timestamp"] != first or data.iloc[end]["timestamp"] != last_minute:
            raise ValueError("M1 replay endpoints missing")
        # Verify local minute files reproduce the immutable M15 price data.
        # No synthetic interpolation and no silent fallback to M15.
        window = market_data.iloc[config.start_index:config.start_index+config.bars].set_index("timestamp")
        minute_window = data[data["timestamp"].dt.floor("15min").isin(window.index)]
        fields = {f"{field}_{side}": agg for field, agg in
                  (("open", "first"), ("high", "max"), ("low", "min"), ("close", "last"))
                  for side in ("bid", "ask")}
        rebuilt = minute_window.groupby(minute_window["timestamp"].dt.floor("15min")).agg(fields)
        if not rebuilt.index.equals(window.index) or not np.allclose(rebuilt[list(fields)], window[list(fields)], rtol=0, atol=1e-8):
            raise ValueError("Cached M1 prices do not match selected M15 history")
        # An M15 candle is visible only after all 15 minutes have elapsed.
        mapping = market_data["timestamp"].searchsorted(data["timestamp"] + step - STEP, side="right") - 1
        if (mapping < 0).any():
            raise ValueError("Missing completed M15 context")
        context = market_context.iloc[mapping].reset_index(drop=True)
    else:
        mapping = np.arange(len(data))
        context = market_context
    from fxai.research.post_exit_review import review_trade, summarize as summarize_post_exit
    from fxai.research.trader_experience_bank import retrieve_experience
    from fxai.research.wait_review import review_wait, summarize as summarize_wait, learning_packet
    waits, wait_reviews = [], []
    reviewed_waits = set()
    post_exit_reviews = []
    reviewed_entries = set()
    experience = Experience(market_data, market_context)
    cash = peak = config.initial_cash
    pos = pending = None
    trades, journal, forecasts, equity = [], [], [], []
    recent = deque(maxlen=6)
    calls = 0
    reflection_attempts = 0
    decision_gate = {"flat_scheduled": 0, "context_not_ready": 0,
                     "ready_by_regime": {}, "ready_by_phase": {}, "budget_skipped_bars": 0}
    if config.dynamic_timing:
        from fxai.research.decision_timing import observe, choose_timing, early_limit
        decision_gate.update(early_limit=early_limit(config.max_calls), early_calls=0,
                             early_quota_skipped=0, early_budget_skipped=0,
                             timing_by_reason={}, last_decision_at=None)
    stopped = False
    slip = config.slippage_pips * PIP
    last = start - 1

    def price(row, side, when):
        return float(row[f"{when}_{'bid' if side == 1 else 'ask'}"]) - side * slip

    def close_trade(i, fill, reason):
        nonlocal pos, cash, reflection_attempts
        pnl = (fill - pos["entry_price"]) * pos["side"] * config.units
        cash += pnl
        trade = {**pos, "exit_index": i, "exit_bar": data.iloc[i]["timestamp"].isoformat(),
                 "exit_price": fill, "exit_reason": reason, "pnl_yen": pnl,
                 **({"execution_interval_minutes": 1, "exit_known_at": (data.iloc[i]["timestamp"]+step).isoformat()} if minute_mode else {}),
                 "bars_held": (i - pos["entry_index"] + 1)/scale if minute_mode else i - pos["entry_index"] + 1,
                 "reflection": {"thesis_outcome": "not automatically established",
                    "realized_pips": pnl/config.units/PIP,
                    "best_completed_close_pips": pos["best_close_pips"],
                    "worst_completed_close_pips": pos["worst_close_pips"],
                    "last_review": pos["reviews"][-1] if pos["reviews"] else None}}
        trades.append(trade)
        journal.append({"bar": trade["exit_bar"], "event": "exit", "reason": reason, "pnl_yen": pnl})
        pos = None
        if not config.max_reflection_calls:
            return
        if reflection_attempts >= config.max_reflection_calls:
            trade["self_review_status"] = "budget_exhausted"
            return
        # Conservatively make the lesson available at the exit candle's close.
        # Only completed observations before its open and the actual fill are
        # supplied, even for a close-based exit. Never use later candle prices.
        cutoff = data.iloc[i]["timestamp"]
        available = (cutoff + step).isoformat()
        resolved = [f for f in forecasts if f["status"] == "scored"
                    and pd.Timestamp(f["known_at"]) <= cutoff]
        evidence = {
            "known_at": available, "prior_observation_cutoff": cutoff.isoformat(),
            "trade": deepcopy(trade),
            "resolved_forecasts": deepcopy(resolved[-8:]),
            "risk_limits": {"units": config.units, "slippage_pips": config.slippage_pips,
                            "max_risk_pips": config.max_risk_pips},
            "evidence_warning": "Actual simulated exit fill is known; no exit-bar OHLC or later price path. Forecasts may overlap. Lessons are unverified hypotheses."
        }
        reflection_attempts += 1
        trade["self_review_evidence"] = deepcopy(evidence)
        stage = "model_request"
        try:
            raw = reflect(deepcopy(evidence))
            stage = "validation"
            review = validate_self_review(raw)
        except Exception as exc:
            trade["self_review_status"] = "error"
            journal.append({"event": "self_review_error", "known_at": available,
                            "entry_index": trade["entry_index"], "exit_index": i,
                            "stage": stage, "error_type": type(exc).__name__})
            return
        trade["self_review_status"] = "completed"
        trade["self_review"] = {"known_at": available, "status": "unverified_hypothesis", **review}
        journal.append({"event": "self_review", "entry_index": trade["entry_index"],
                        "exit_index": i, **trade["self_review"]})

    for i in range(start, end + 1):
        last = i
        row = data.iloc[i]
        bar = row["timestamp"].isoformat()
        known_at = (row["timestamp"] + step).isoformat()
        contiguous = row["timestamp"] - data.iloc[i-1]["timestamp"] == step
        # Orders from previous completed bar execute at next open, never its close.
        if pos and not contiguous:
            close_trade(i, price(row, pos["side"], "open"), "gap_exit")
            pending = None
        if (pos and config.max_calls is not None and calls >= config.max_calls
                and (not pending or pending["action"] != "EXIT")):
            close_trade(i, price(row, pos["side"], "open"), "decision_budget")
            pending = None
        if pending:
            action = pending["action"]
            if pos and action == "EXIT":
                close_trade(i, price(row, pos["side"], "open"), "review_exit")
            elif not pos and action in ("BUY", "SELL"):
                side = 1 if action == "BUY" else -1
                spread = (row["open_ask"] - row["open_bid"]) / PIP
                gap = abs(row["open_mid"] - data.iloc[i-1]["close_mid"]) / PIP
                if contiguous and spread <= config.max_spread_pips and gap <= config.max_entry_gap_pips:
                    entry = float(row["open_ask"] if side == 1 else row["open_bid"]) + side * slip
                    risk = pending["plan"]["risk_pips"]
                    remaining_risk = (cash-config.equity_floor_yen if config.equity_floor_yen is not None
                                      else config.max_drawdown_yen - (peak-cash))
                    if spread + 2*config.slippage_pips < risk and risk * PIP * config.units <= remaining_risk:
                        stop = entry - side * (risk*PIP - slip)
                        pos = {"side": side, "entry_index": i, "entry_bar": bar,
                               "entry_price": entry, "initial_stop": stop, "stop": stop,
                               "original_decision": pending, "entry_context": pending["observed_context"],
                               "reviews": [], "best_close_pips": 0.0, "worst_close_pips": 0.0,
                               "pre_entry_decisions": deepcopy([d for d in recent if d["origin_index"] < pending["origin_index"]]),
                               "stop_history": [{"effective_at": bar, "stop": stop, "source": "initial"}]}
                        journal.append({"bar": bar, "event": "entry", "side": side, "entry_price": entry, "stop": stop})
                    else:
                        rejection = {"bar": bar, "event": "entry_rejected", "reason": "risk_budget_or_spread"}
                        if config.equity_floor_yen is not None:
                            rejection.update(equity_floor_yen=config.equity_floor_yen,
                                             remaining_risk_yen=remaining_risk,
                                             requested_risk_yen=risk*PIP*config.units)
                        journal.append(rejection)
                else:
                    journal.append({"bar": bar, "event": "entry_rejected", "reason": "gap_or_spread"})
            elif pos and action == "HOLD" and pending.get("protective_price") is not None:
                candidate = pending["protective_price"]
                side = pos["side"]
                previous_close = float(data.iloc[i-1]["close_bid" if side == 1 else "close_ask"])
                if side*(candidate-pos["stop"]) > 0 and side*(previous_close-candidate) > 0:
                    pos["stop"] = candidate
                    pos["stop_history"].append({"effective_at": bar, "stop": candidate, "source": "model_tightening"})
            pending = None

        if pos:
            side = pos["side"]
            # A gap through a stop fills at the worse open, not the intended stop.
            trigger = float(row["low_bid" if side == 1 else "high_ask"])
            opening = float(row["open_bid" if side == 1 else "open_ask"])
            if side*(trigger-pos["stop"]) <= 0:
                stop_fill = min(opening, pos["stop"]) if side == 1 else max(opening, pos["stop"])
                close_trade(i, stop_fill-side*slip, "hard_stop")

        mark = cash
        if pos:
            unrealized = (price(row, pos["side"], "close")-pos["entry_price"])*pos["side"]*config.units
            pips = unrealized/config.units/PIP
            pos["best_close_pips"] = max(pos["best_close_pips"], pips)
            pos["worst_close_pips"] = min(pos["worst_close_pips"], pips)
            mark += unrealized
        peak = max(peak, mark)
        floor_reached = config.equity_floor_yen is not None and mark <= config.equity_floor_yen + 1e-8
        if floor_reached or (config.equity_floor_yen is None and peak-mark >= config.max_drawdown_yen):
            stopped = True
            if floor_reached:
                journal.append({"bar": bar, "event": "equity_floor_reached",
                                "equity_yen": mark, "equity_floor_yen": config.equity_floor_yen})
        if pos and (stopped or i == end or i-pos["entry_index"]+1 >= config.max_hold_bars*scale):
            # Predetermined time/session limits use a completed-bar exit proxy.
            reason = ("equity_floor" if floor_reached else "drawdown_limit") if stopped else "replay_end" if i == end else "max_hold"
            close_trade(i, price(row, pos["side"], "close"), reason)
            mark = cash
        # Use the completed candle's executable-side extreme, net of exit
        # slippage. The OLD stop has priority if both levels were touched.
        # Activate only for the NEXT candle; intrabar order is unknowable.
        if pos and config.breakeven_trigger_pips is not None:
            side = pos["side"]
            entry = pos["entry_price"]
            favorable = float(row["high_bid" if side == 1 else "low_ask"])
            favorable_pips = (side * (favorable-entry)-slip)/PIP
            if (favorable_pips + 1e-9 >= config.breakeven_trigger_pips
                    and side*(entry-pos["stop"]) > 0):
                previous_stop = pos["stop"]
                pos["stop"] = entry
                pos["stop_history"].append({"effective_at": known_at, "stop": entry,
                                            "source": "breakeven_trigger"})
                journal.append({"event": "breakeven_stop", "known_at": known_at,
                                "entry_index": pos["entry_index"], "side": side,
                                "previous_stop": previous_stop, "stop": entry,
                                "trigger_pips": config.breakeven_trigger_pips,
                                "observed_favorable_pips": favorable_pips})
        equity.append({"known_at": known_at, "equity_yen": mark})
        experience.advance(int(mapping[i]))
        for f in forecasts:
            if f["status"] == "pending" and i == f["index"] + scale*f["forecast"]["horizon_bars"]:
                if data.iloc[i]["timestamp"] - data.iloc[f["index"]]["timestamp"] != step*scale*f["forecast"]["horizon_bars"]:
                    f["status"] = "gap"
                    continue
                actual = (float(row["close_mid"])-f["origin_mid"])/PIP
                outcome = "up" if actual >= 5 else "down" if actual <= -5 else "flat"
                f.update(status="scored", actual_pips=actual, outcome=outcome,
                         known_at=known_at, brier=sum((f["forecast"][k]-int(k==outcome))**2 for k in ("up","flat","down")),
                         absolute_error_pips=abs(actual-f["forecast"]["expected_move_pips"]))
                f["benchmark_scores"] = {
                    key: {"brier": sum((base[k]-int(k==outcome))**2 for k in ("up","flat","down")),
                          "absolute_error_pips": abs(actual-base["point_pips"])}
                    for key, base in f["benchmarks"].items()}
        if config.post_exit_learning:
            for trade in trades:
                if trade["entry_index"] in reviewed_entries:
                    continue
                review = review_trade(data, trade, config, i, scale=scale)
                if review is not None:
                    post_exit_reviews.append(review)
                    reviewed_entries.add(trade["entry_index"])
                    journal.append({"event": "post_exit_review", **review})
        if config.wait_learning:
            for d in waits:
                if d["origin_index"] in reviewed_waits:
                    continue
                review = review_wait(data, d, config, i, scale=scale)
                if review is not None:
                    wait_reviews.append(review)
                    reviewed_waits.add(d["origin_index"])
                    journal.append({"event": "wait_review", **review})
        if stopped or (i == end and not config.terminal_decision):
            break
        if config.max_calls is not None and calls >= config.max_calls:
            # Continue observing until replay end to score outstanding forecasts.
            decision_gate["budget_skipped_bars"] += 1
            continue
        timing = None
        if minute_attention is not None:
            prior = recent[-1]["origin_index"] if recent else None
            wake_events = minute_attention(data, i, prior, bool(pos))
        else:
            wake_events = market_monitor.check(data, i) if minute_mode else []
        if minute_mode and pos and minute_attention is None:
            # Notify once per newly reached 10-pip profit tier, using executable close prices.
            profit_pips = (price(row, pos["side"], "close") - pos["entry_price"]) * pos["side"] / PIP
            profit_tier = max(0, int((profit_pips + 1e-9) // 10))
            if profit_tier > pos.get("notified_profit_tier", 0):
                pos["notified_profit_tier"] = profit_tier
                wake_events.append({"event": "position_profit_milestone",
                                    "threshold_pips": profit_tier * 10,
                                    "unrealized_pips": round(profit_pips, 4)})
        if minute_mode and recent and not wake_events:
            continue
        if config.dynamic_timing:
            prior = recent[-1]["origin_index"] if recent else None
            observed = observe(data, context, i, prior)
            timing = choose_timing(observed, holding=bool(pos), flat_interval=config.flat_interval,
                                   calls=calls, max_calls=config.max_calls,
                                   early_used=decision_gate["early_calls"])
            if timing["reason"] in ("early_quota", "early_budget"):
                decision_gate[timing["reason"]+"_skipped"] += 1
            if timing["reason"] == "context_not_ready":
                decision_gate["context_not_ready"] += 1
            if not timing["due"]:
                continue
        if not pos:
            if minute_mode:
                pass
            elif not config.dynamic_timing:
                if (i-config.start_index) % config.flat_interval:
                    continue
                decision_gate["flat_scheduled"] += 1
            elif timing["reason"] == "scheduled":
                decision_gate["flat_scheduled"] += 1
            state = context.iloc[i]
            if not state["context_ready"]:
                decision_gate["context_not_ready"] += 1
                continue
            # Uncertain phase is not missing data. Let the research trader
            # evaluate it, with the same independent execution/risk limits.
            for field, key in (("market_regime", "ready_by_regime"),
                               ("market_phase", "ready_by_phase")):
                label = str(state[field])
                counts = decision_gate[key]
                counts[label] = counts.get(label, 0) + 1
        current = _context(context.iloc[i])
        # The whole original plan is retained; recent revisions are compacted in the packet.
        position = None if not pos else {**pos, "reviews": pos["reviews"][-6:],
                    "unrealized_pips": (price(row,pos["side"],"close")-pos["entry_price"])*pos["side"]/PIP,
                    "bars_held": (i-pos["entry_index"]+1)/scale if minute_mode else i-pos["entry_index"]+1,
                    "midpoint_move_since_original_forecast_pips": (float(row["close_mid"])-pos["original_decision"]["origin_mid"])/PIP,
                    "bars_since_original_forecast": (i-pos["original_decision"]["origin_index"])/scale if minute_mode else i-pos["original_decision"]["origin_index"]}
        scored = [f for f in forecasts if f["status"] == "scored"]
        def relation(ctx):
            return sum(ctx.get(k)==current[k] for k in KEYS)
        related_trades = sorted(trades, key=lambda t: (-relation(t["entry_context"]), -t["exit_index"]))[:4]
        similar_forecasts = sorted(scored, key=lambda f: (-relation(f["context"]), -f["index"]))[:4]
        market_i = int(mapping[i])
        recent_bars = [{"bar": r["timestamp"].isoformat(), **{k: float(r[k]) for k in ("open_mid","high_mid","low_mid","close_mid")}}
                       for _,r in market_data.iloc[max(0,market_i-15):market_i+1].iterrows()]
        previous = recent[-1] if recent else None
        feedback = forecast_feedback(data, i, forecasts, previous, scale=scale)
        context_change = None
        if previous:
            old = previous["observed_context"]
            context_change = {"since": previous["known_at"],
                              "categories": {k: {"before": old[k], "now": current[k]} for k in KEYS},
                              "numeric_deltas": {k: round(current[k]-old[k], 5)
                                                 if current[k] is not None and old[k] is not None else None for k in NUMERIC}}
        packet = {"known_at": known_at, "context": current, "context_ready": bool(context.iloc[i]["context_ready"]),
                  "forecast_feedback": feedback, "context_change": context_change,
                  "location_playbook": location_playbook(current),
                  "past_trader_experience": retrieve_experience(experience_memories or [], current, known_at=known_at),
                  "recent_probe_outcomes": _recent_probe_outcomes(trades, current, post_exit_reviews),
                  "fixed_forecast_horizon": config.forecast_horizon,
                  "current_mid": float(row["close_mid"]), "spread_pips": float((row["close_ask"]-row["close_bid"])/PIP),
                  "recent_bars": recent_bars, "position": position, "recent_thoughts": list(recent),
                  "market_experience": experience.retrieve(current),
                  "related_closed_trades": [{k:v for k,v in t.items()
                                              if k not in ("reviews", "pre_entry_decisions", "self_review_evidence")}
                                             for t in related_trades],
                  "recent_self_reviews": [{"entry_index": t["entry_index"], "exit_index": t["exit_index"],
                                           "entry_context": t["entry_context"], "pnl_yen": t["pnl_yen"],
                                           **t["self_review"]}
                                          for t in [t for t in trades if "self_review" in t
                                                    and pd.Timestamp(t["self_review"]["known_at"]) <= pd.Timestamp(known_at)][-3:]],
                  "resolved_forecasts": similar_forecasts, "cash_yen": cash, "equity_yen": mark,
                  "risk_limits": {"max_risk_pips": config.max_risk_pips, "minimum_risk_pips": max(1.0,config.slippage_pips+0.1),
                                  "max_spread_pips": config.max_spread_pips, "slippage_pips": config.slippage_pips,
                                  "max_hold_bars": config.max_hold_bars, "units": config.units},
                  "evidence_warning": "Matured midpoint observations; nonoverlapping anchors per horizon do not imply independence. Descriptive frequencies, not executable returns."}
        if minute_mode:
            packet["completed_m15_known_at"] = (market_data.iloc[market_i]["timestamp"]+STEP).isoformat()
            packet["market_notification"] = wake_events
            packet["forming_m15"] = partial_m15(data, i)
            packet["recent_m1"] = [{"bar": r["timestamp"].isoformat(), **{k: float(r[k]) for k in ("open_mid","high_mid","low_mid","close_mid")}}
                                   for _, r in data.iloc[max(0,i-29):i+1].iterrows()]
        if config.post_exit_learning:
            available = [r for r in post_exit_reviews if r["status"] == "completed"]
            related = sorted(available, key=lambda r: (-relation(r["entry_context"]), -r["exit_index"]))[:3]
            new = [r for r in available if previous is None or
                   pd.Timestamp(r["known_at"]) > pd.Timestamp(previous["known_at"])]
            packet["post_exit_learning"] = {"newly_available": new[-3:], "related": related}
        if config.wait_learning:
            packet["wait_learning"] = learning_packet(wait_reviews, current, known_at,
                                                      previous["known_at"] if previous else None)
        if config.dynamic_timing:
            packet["decision_timing"] = timing
            reason = timing["reason"]
            counts = decision_gate["timing_by_reason"]
            counts[reason] = counts.get(reason, 0) + 1
            decision_gate["early_calls"] += int(reason == "early_change")
            decision_gate["last_decision_at"] = known_at
        calls += 1
        stage = "model_request"
        try:
            raw = decide(model_evidence_packet(packet))
            stage = "decision_validation"
            decision = validate_decision(raw, pos, config)
            stage = "forecast_review_validation"
            decision.update(validate_forecast_review(raw, feedback))
            if config.experience_loss_guard:
                decision = apply_experience_loss_guard(decision, packet)
            decision = apply_winning_playbook_gate(decision, packet, config)
            if config.parent_context_guard:
                decision = apply_parent_context_guard(decision, packet)
            decision = apply_evidence_probe(decision, packet, config)
        except Exception as exc:
            # Only our own validation messages are safe to persist. Never log
            # HTTP exception details, model response text, headers or secrets.
            error = {"known_at": known_at, "event": "decision_error",
                     "error_type": type(exc).__name__, "stage": stage}
            if stage == "model_request" and isinstance(exc, RuntimeError) and str(exc).startswith("LLM HTTP"):
                error["error_message"] = str(exc)[:1200]
            if stage != "model_request" and isinstance(exc, ValueError):
                error["validation_message"] = str(exc)
                if isinstance(raw, dict):
                    fields = ("action", "market_read", "reason", "difference_from_expectation", "forecast",
                              "forecast_review", "learning_update", "thesis", "invalidation",
                              "extension_condition", "risk_pips", "updated_expectation", "protective_price")
                    error["present_fields"] = [k for k in fields if k in raw]
            journal.append(error)
            stopped = True
            if pos:
                if i+1 <= end:
                    last = i+1
                    close_trade(last, price(data.iloc[last], pos["side"], "open"), "decision_error")
                    equity.append({"known_at": data.iloc[last]["timestamp"].isoformat(), "equity_yen": cash})
            break
        decision.update(known_at=known_at, observed_context=current, origin_mid=float(row["close_mid"]), origin_index=i)
        benchmarks = forecast_benchmarks(packet["market_experience"], decision["forecast"]["horizon_bars"])
        journal.append({"event": "decision", **decision, "forecast_feedback": feedback,
                        **({"wake_reasons": wake_events if recent or minute_attention is not None else [{"event": "initial_start"}, *wake_events]} if minute_mode else {}),
                        "context_change": context_change, "forecast_benchmarks": benchmarks,
                        "location_playbook": packet["location_playbook"],
                        "past_trader_experience": packet["past_trader_experience"],
                        **({"post_exit_learning": packet["post_exit_learning"]} if config.post_exit_learning else {}),
                        **({"wait_learning": packet["wait_learning"]} if config.wait_learning else {}),
                        **({"decision_timing": timing} if config.dynamic_timing else {}),
                        "market_experience_summary": [
                            {k: v for k, v in p.items() if k != "similar_cases"}
                            for p in packet["market_experience"]]})
        if config.wait_learning and decision["action"] == "WAIT":
            waits.append(decision)
        recent.append(decision)
        forecasts.append({"index": i, "known_at_origin": known_at, "context": current,
                          "origin_mid": float(row["close_mid"]), "forecast": decision["forecast"],
                          "benchmarks": benchmarks, "status": "pending"})
        if pos:
            pos["reviews"].append(decision)
        pending = decision
        # Never open a position when the budget cannot support any subsequent review.
        if (not pos and config.max_calls is not None and calls >= config.max_calls
                and decision["action"] in ("BUY","SELL")):
            pending = None
            journal.append({"known_at": known_at, "event": "entry_rejected", "reason": "no_review_budget"})

    # A decision at the call limit must not leave an unmanaged position.
    if pos:
        if last < end:
            last += 1
            close_trade(last, price(data.iloc[last], pos["side"], "open"), "decision_budget")
            equity.append({"known_at": data.iloc[last]["timestamp"].isoformat(), "equity_yen": cash})
        else:
            close_trade(last, price(data.iloc[last], pos["side"], "close"), "replay_end")
    scored = [f for f in forecasts if f["status"] == "scored"]
    peak_mark = config.initial_cash
    drawdown = 0.0
    for point in equity:
        peak_mark = max(peak_mark, point["equity_yen"])
        drawdown = min(drawdown, point["equity_yen"]-peak_mark)
    return {"policy": POLICY, "config": asdict(config), "calls": calls, "stopped": stopped,
            "processed_through_bar": data.iloc[last]["timestamp"].isoformat(),
            "decision_gate": decision_gate,
            **({"execution_interval_minutes": 1} if minute_mode else {}),
            "post_exit_reviews": post_exit_reviews,
            "post_exit_summary": summarize_post_exit(trades, post_exit_reviews) if config.post_exit_learning else None,
            "wait_reviews": wait_reviews,
            "wait_summary": summarize_wait(waits, wait_reviews) if config.wait_learning else None,
            "reflection_calls": reflection_attempts,
            "completed_self_reviews": sum("self_review" in t for t in trades),
            "metrics": {"trades": len(trades), "pnl_yen": cash-config.initial_cash, "max_close_drawdown_yen": drawdown,
                        "scored_forecasts": len(scored), "mean_brier": float(np.mean([f["brier"] for f in scored])) if scored else None,
                        "mean_absolute_error_pips": float(np.mean([f["absolute_error_pips"] for f in scored])) if scored else None},
            "forecast_comparison": {"overall": forecast_score_summary(scored),
                                    "by_horizon": {str(h): forecast_score_summary(
                                        [f for f in scored if f["forecast"]["horizon_bars"] == h])
                                        for h in HORIZONS}},
            "journal": journal, "trades": trades, "forecasts": forecasts, "equity": equity}


def smoke_decision(packet):
    """Deterministic plumbing check, not a trading strategy or training evidence."""
    action = "WAIT"
    if packet["position"]:
        action = "EXIT" if len(packet["position"]["reviews"]) >= 2 else "HOLD"
    elif packet["context_ready"] and packet["context"]["market_regime"] in ("up", "down"):
        action = "BUY" if packet["context"]["market_regime"] == "up" else "SELL"
    return {"action": action, "market_read": "Synthetic market read only",
            "reason": "Synthetic smoke decision only",
            "learning_update": "Synthetic feedback acknowledgment only",
            "opportunity_review": {
                "buy_case": "Synthetic BUY case only",
                "sell_case": "Synthetic SELL case only",
                "wait_condition": "Synthetic WAIT condition only",
            },
            "difference_from_expectation": "Test chronological review", "forecast": {
                "horizon_bars": packet.get("fixed_forecast_horizon") or 4, "up": .33, "flat": .34, "down": .33, "expected_move_pips": 0},
            "thesis": "Synthetic test", "invalidation": "Synthetic test", "extension_condition": "Synthetic test",
            "risk_pips": min(8.0, packet["risk_limits"]["max_risk_pips"]),
            "updated_expectation": "Test holding continuity", "protective_price": None}
