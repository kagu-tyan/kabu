"""Chronological, research-only trader brain replay. No broker integration.

Candle timestamps are opening times; decisions see completed candles only.
The LLM provides explicit plans and revisions, never executable code or orders.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import deque
from copy import deepcopy
import math
from typing import Callable

import numpy as np
import pandas as pd

from fxai.research.market_context import build_market_context

POLICY = "trader_replay_v12"
PIP = 0.01
STEP = pd.Timedelta(minutes=15)
HORIZONS = (4, 8, 16)
KEYS = ("market_regime", "market_phase", "regime_volatility")
NUMERIC = ("momentum_4", "momentum_16", "momentum_change_4", "body_balance",
           "upper_wick_ratio", "lower_wick_ratio", "rsi_change", "macd_hist_change",
           "pullback_atr", "rebound_atr", "regime_volatility_ratio",
           "regime_medium_direction_score", "regime_long_direction_score")
SCALES = np.array([2, 4, 2, 0.5, 0.3, 0.3, 15, 0.5, 4, 4, 0.7, 2, 2])
ACTIONS = ("WAIT", "BUY", "SELL", "HOLD", "EXIT")


@dataclass(frozen=True)
class ReplayConfig:
    start_index: int = 2000
    bars: int = 48
    max_calls: int = 24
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
    study_memory: bool = False
    post_exit_learning: bool = False
    wait_learning: bool = False
    dynamic_timing: bool = False

    def validate(self):
        if type(self.dynamic_timing) is not bool:
            raise ValueError("Invalid dynamic timing flag")
        if type(self.wait_learning) is not bool:
            raise ValueError("Invalid WAIT learning flag")
        if type(self.post_exit_learning) is not bool:
            raise ValueError("Invalid post-exit learning flag")
        if type(self.study_memory) is not bool:
            raise ValueError("Invalid study memory flag")
        if type(self.max_reflection_calls) is not int or not 0 <= self.max_reflection_calls <= 100:
            raise ValueError("Invalid reflection call budget")
        if self.forecast_horizon is not None and (type(self.forecast_horizon) is not int or self.forecast_horizon not in HORIZONS):
            raise ValueError("Invalid fixed forecast horizon")
        for name in ("start_index", "bars", "max_calls", "flat_interval", "max_hold_bars", "units"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")
        for name in ("initial_cash", "max_risk_pips", "max_spread_pips",
                     "max_entry_gap_pips", "max_drawdown_yen"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Invalid {name}")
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


def validate_decision(raw, position, config):
    """Normalize only allowlisted fields; never accept model-defined sizing."""
    if not isinstance(raw, dict):
        raise ValueError("Decision must be an object")
    action = raw.get("action")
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
    result = {"action": action, "reason": _text(raw.get("reason")),
              "difference_from_expectation": _text(raw.get("difference_from_expectation")),
              "forecast": {"horizon_bars": forecast["horizon_bars"], **probs,
                           "expected_move_pips": _number(forecast.get("expected_move_pips"), -500, 500)}}
    if action in ("BUY", "SELL"):
        result["plan"] = {"thesis": _text(raw.get("thesis")),
                          "invalidation": _text(raw.get("invalidation")),
                          "extension_condition": _text(raw.get("extension_condition")),
                          "risk_pips": _number(raw.get("risk_pips"), max(1.0, config.slippage_pips + 0.1), config.max_risk_pips)}
    if action == "HOLD":
        # A new protective price is optional; it can only tighten in execution.
        result["protective_price"] = None if raw.get("protective_price") is None else _number(raw["protective_price"], 0.0001, 100000)
        result["updated_expectation"] = _text(raw.get("updated_expectation"))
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
    return {**{k: str(row[k]) for k in KEYS},
            **{k: round(float(row[k]), 5) if math.isfinite(float(row[k])) else None for k in NUMERIC}}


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


def forecast_feedback(data, index, forecasts, previous_decision):
    """Give factual feedback on matured forecasts and unfinished progress.
    
    All outcomes must already be known at the current completed bar.
    Never treat partial progress as the final forecast error.
    """
    now = data.iloc[index]["timestamp"]
    mid = float(data.iloc[index]["close_mid"])
    previous_index = previous_decision["origin_index"] if previous_decision else -1
    scored = sorted(
        (f for f in forecasts if f["status"] == "scored"
         and f["index"] + f["forecast"]["horizon_bars"] <= index),
        key=lambda f: (f["index"] + f["forecast"]["horizon_bars"], f["index"]),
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
           if f["index"] + f["forecast"]["horizon_bars"] > previous_index]
    pending = []
    for f in forecasts[-16:]:
        elapsed = index - f["index"]
        if (f["status"] == "pending" and 0 < elapsed < f["forecast"]["horizon_bars"]
                and now - data.iloc[f["index"]]["timestamp"] == STEP*elapsed):
            pending.append({"forecast_index": f["index"], "origin": f["known_at_origin"],
                            "elapsed_bars": elapsed, "horizon_bars": f["forecast"]["horizon_bars"],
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
        if index >= h and now-data.iloc[index-h]["timestamp"] == STEP*h:
            moves[str(h)] = round((mid-float(data.iloc[index-h]["close_mid"]))/PIP, 4)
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


SYSTEM_PROMPT = """You are an experimental AUD/JPY trader in a historical simulation, not a live broker.
Observe, forecast, and manage an entire trade, including revision and exit. Never assume similar markets are identical.
The observation is at the close of a completed M15 bar. All memory is past evidence, not a causal law.
Consider similarities AND differences, costs, alternative outcomes, uncertainty and whether to abstain.
The regime and phase labels are provisional descriptive classifications, not authoritative conclusions. A mixed regime or uncertain phase with ready data is a valid observation: assess the underlying evidence yourself; do not force a trade.
Before deciding, inspect forecast_feedback. Use newly_resolved and recent_bias_by_horizon to identify actual errors.
Do not claim a prior prediction that is not in the record. At the first decision there is no prior self-forecast.
Distinguish pending progress from a completed forecast. A broad range regime can still contain directional moves.
Use recent_completed_move_pips_by_bars and context_change to assess changes; do not simply repeat the prior narrative.
Explain what evidence changed your expectation, or why retaining it is justified. Never mechanically chase recent errors.
Use past market experience as evidence, not certainty. WAIT is valid; never force a trade to demonstrate learning.
If completed trade self-reviews are supplied, consider their conditional lessons and uncertainty alongside current evidence. They are unverified hypotheses, not mandatory trading rules.
If market_study_memory is supplied, treat it as a frozen historical research snapshot, not a calibrated probability for the current event. Consider absolute frequencies, distribution, adverse excursions, horizon, sample support and differences from the present situation. Never force a trade from a provisional association. A not_replicated record means the stated hypothesis did not pass the screen, not that its opposite is true. Inconclusive means insufficient evidence; do not infer an edge.
If autonomous_research_memory is supplied, inspect matching endpoint and landmark studies, including failed hypotheses. Compare absolute event/control frequencies, both periods and sensitivity, adverse excursions, and differences from current conditions. A landmark is the first observed close +/-10 pips from the original decision, not executable profit; its direction may oppose the position. Do not treat a missing match as negative evidence. Do not use a study to mechanically enter, hold or exit. In reason or learning_update, when relevant explain whether the research changed your judgment or why not. Never invent a study.
A decision to WAIT is separate from a directional forecast: a market can be more likely to fall yet offer no worthwhile entry.
Compare current historical frequencies and observed changes before estimating probabilities and signed expected_move_pips.
Do not reuse prior probabilities simply because the prior action was WAIT. Keeping a forecast unchanged is valid if supported by evidence.
If fixed_forecast_horizon is not null, use that exact horizon_bars. Otherwise choose 4, 8 or 16.
Write all explanatory text in Japanese; keep JSON keys, action names and numeric values unchanged.
When holding, read the immutable original thesis and subsequent decisions. Compare actual progress to original and latest forecast.
If post_exit_learning is supplied, inspect newly_available and related completed trade diagnostics. Distinguish the original forecast direction, actual executable PnL, post-exit path and fixed-horizon initial-stop shadow. A shadow that did better does not prove the actual exit was wrong; a shadow that did worse does not prove tightening is always correct. Consider whether the current thesis is invalidated or the move is ordinary adverse noise, and explain the relevance or limitations of any new diagnostic in learning_update. Do not widen an existing stop, raise risk, or use a single trade as a rule. Never infer an outcome for a pending review.
Do not automatically exit just because a forecast target is reached; reassess extension or invalidation. Do not widen risk.
Return only one JSON object. All five base top-level fields are required on every decision:
action, reason, difference_from_expectation, learning_update, forecast, plus the action-specific fields when applicable.
The program attaches factual forecast review records automatically. Do not return forecast_review or copy its identifier. Interpret the supplied evidence in learning_update. At the first decision explain initial evidence and uncertainty.
action: WAIT/BUY/SELL when flat, HOLD/EXIT when holding.
reason and difference_from_expectation: nonempty explicit explanations, each <=600 characters.
learning_update: Japanese explanation <=600 characters. If forecast_feedback.required_review is not null, interpret that specific completed prediction and explain the direction of the error, the relevant observed market change, and how the new forecast changes or why it stays. Do not merely restate the figures. If no new result, explicitly say so and use current observations without inventing a completed review.
forecast: {horizon_bars:4 or 8 or 16, up: probability, flat: probability, down: probability, expected_move_pips: signed number}.
Probabilities sum to 1. Up means midpoint rises >=5 pips at horizon, down falls >=5, flat otherwise.
For BUY/SELL also give thesis, invalidation, extension_condition (strings <=600 chars) and risk_pips within allowed bounds.
For HOLD also give updated_expectation (string <=600 chars) and protective_price (null or absolute JPY stop price; tighten only).
No invented probabilities from small samples; uncertainty is allowed. No promises of profitability.
Size, hard stop, drawdown and execution are controlled outside you. A WAIT also produces a forecast."""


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


def replay(candles, decide: Callable[[dict], dict], config=None, *, reflect: Callable[[dict], dict] | None = None, research_snapshot=None):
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
    context = build_market_context(data)
    study_snapshot = None
    if config.study_memory:
        from fxai.research.market_study import build_memory, recall_memory
        study_snapshot = build_memory(data, config.start_index)
    if research_snapshot is not None:
        from fxai.research.frozen_research_memory import POLICY as MEMORY_POLICY, recall as recall_research
        if research_snapshot.get("policy") != MEMORY_POLICY or pd.Timestamp(research_snapshot["known_at"]) > data.iloc[config.start_index]["timestamp"]:
            raise ValueError("Research snapshot must predate replay start")
    from fxai.research.post_exit_review import review_trade, summarize as summarize_post_exit
    from fxai.research.wait_review import review_wait, summarize as summarize_wait, learning_packet
    waits, wait_reviews = [], []
    reviewed_waits = set()
    post_exit_reviews = []
    reviewed_entries = set()
    experience = Experience(data, context)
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
    last = config.start_index - 1

    def price(row, side, when):
        return float(row[f"{when}_{'bid' if side == 1 else 'ask'}"]) - side * slip

    def close_trade(i, fill, reason):
        nonlocal pos, cash, reflection_attempts
        pnl = (fill - pos["entry_price"]) * pos["side"] * config.units
        cash += pnl
        trade = {**pos, "exit_index": i, "exit_bar": data.iloc[i]["timestamp"].isoformat(),
                 "exit_price": fill, "exit_reason": reason, "pnl_yen": pnl,
                 "bars_held": i - pos["entry_index"] + 1,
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
        available = (cutoff + STEP).isoformat()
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

    for i in range(config.start_index, end + 1):
        last = i
        row = data.iloc[i]
        bar = row["timestamp"].isoformat()
        known_at = (row["timestamp"] + STEP).isoformat()
        contiguous = row["timestamp"] - data.iloc[i-1]["timestamp"] == STEP
        # Orders from previous completed bar execute at next open, never its close.
        if pos and not contiguous:
            close_trade(i, price(row, pos["side"], "open"), "gap_exit")
            pending = None
        if pos and calls >= config.max_calls and (not pending or pending["action"] != "EXIT"):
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
                    if spread + 2*config.slippage_pips < risk and risk * PIP * config.units <= config.max_drawdown_yen - (peak-cash):
                        stop = entry - side * (risk*PIP - slip)
                        pos = {"side": side, "entry_index": i, "entry_bar": bar,
                               "entry_price": entry, "initial_stop": stop, "stop": stop,
                               "original_decision": pending, "entry_context": pending["observed_context"],
                               "reviews": [], "best_close_pips": 0.0, "worst_close_pips": 0.0,
                               "pre_entry_decisions": deepcopy([d for d in recent if d["origin_index"] < pending["origin_index"]]),
                               "stop_history": [{"effective_at": bar, "stop": stop, "source": "initial"}]}
                        journal.append({"bar": bar, "event": "entry", "side": side, "entry_price": entry, "stop": stop})
                    else:
                        journal.append({"bar": bar, "event": "entry_rejected", "reason": "risk_budget_or_spread"})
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
        if peak-mark >= config.max_drawdown_yen:
            stopped = True
        if pos and (stopped or i == end or i-pos["entry_index"]+1 >= config.max_hold_bars):
            # Predetermined time/session limits use a completed-bar exit proxy.
            reason = "drawdown_limit" if stopped else "replay_end" if i == end else "max_hold"
            close_trade(i, price(row, pos["side"], "close"), reason)
            mark = cash
        equity.append({"known_at": known_at, "equity_yen": mark})
        experience.advance(i)
        for f in forecasts:
            if f["status"] == "pending" and i == f["index"] + f["forecast"]["horizon_bars"]:
                if data.iloc[i]["timestamp"] - data.iloc[f["index"]]["timestamp"] != STEP*f["forecast"]["horizon_bars"]:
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
                review = review_trade(data, trade, config, i)
                if review is not None:
                    post_exit_reviews.append(review)
                    reviewed_entries.add(trade["entry_index"])
                    journal.append({"event": "post_exit_review", **review})
        if config.wait_learning:
            for d in waits:
                if d["origin_index"] in reviewed_waits:
                    continue
                review = review_wait(data, d, config, i)
                if review is not None:
                    wait_reviews.append(review)
                    reviewed_waits.add(d["origin_index"])
                    journal.append({"event": "wait_review", **review})
        if stopped or i == end:
            break
        if calls >= config.max_calls:
            # Continue observing until replay end to score outstanding forecasts.
            decision_gate["budget_skipped_bars"] += 1
            continue
        timing = None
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
            if not config.dynamic_timing:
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
                    "bars_held": i-pos["entry_index"]+1,
                    "midpoint_move_since_original_forecast_pips": (float(row["close_mid"])-pos["original_decision"]["origin_mid"])/PIP,
                    "bars_since_original_forecast": i-pos["original_decision"]["origin_index"]}
        scored = [f for f in forecasts if f["status"] == "scored"]
        def relation(ctx):
            return sum(ctx.get(k)==current[k] for k in KEYS)
        related_trades = sorted(trades, key=lambda t: (-relation(t["entry_context"]), -t["exit_index"]))[:4]
        similar_forecasts = sorted(scored, key=lambda f: (-relation(f["context"]), -f["index"]))[:4]
        recent_bars = [{"bar": r["timestamp"].isoformat(), **{k: float(r[k]) for k in ("open_mid","high_mid","low_mid","close_mid")}}
                       for _,r in data.iloc[max(0,i-15):i+1].iterrows()]
        previous = recent[-1] if recent else None
        feedback = forecast_feedback(data, i, forecasts, previous)
        context_change = None
        if previous:
            old = previous["observed_context"]
            context_change = {"since": previous["known_at"],
                              "categories": {k: {"before": old[k], "now": current[k]} for k in KEYS},
                              "numeric_deltas": {k: round(current[k]-old[k], 5)
                                                 if current[k] is not None and old[k] is not None else None for k in NUMERIC}}
        packet = {"known_at": known_at, "context": current, "context_ready": bool(context.iloc[i]["context_ready"]),
                  "forecast_feedback": feedback, "context_change": context_change,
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
        if config.post_exit_learning:
            available = [r for r in post_exit_reviews if r["status"] == "completed"]
            related = sorted(available, key=lambda r: (-relation(r["entry_context"]), -r["exit_index"]))[:3]
            new = [r for r in available if previous is None or
                   pd.Timestamp(r["known_at"]) > pd.Timestamp(previous["known_at"])]
            packet["post_exit_learning"] = {"newly_available": new[-3:], "related": related}
        if config.wait_learning:
            packet["wait_learning"] = learning_packet(wait_reviews, current, known_at,
                                                      previous["known_at"] if previous else None)
        if study_snapshot is not None:
            continuous = i >= 95 and data["timestamp"].iloc[i-95:i+1].diff().iloc[1:].eq(STEP).all()
            # Match using original unrounded features, not rounded packet values.
            state = context.iloc[i]
            packet["market_study_memory"] = recall_memory(
                study_snapshot, state, break_low=bool(state["break_low"]),
                continuous_lookback=bool(continuous and state["context_ready"]), known_at=known_at)
            packet["market_study_warning"] = study_snapshot["warning"]
        if research_snapshot is not None:
            packet["autonomous_research_memory"] = recall_research(research_snapshot,data,context,i,pos,config.forecast_horizon)
            packet["autonomous_research_warning"] = research_snapshot["warning"]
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
            raw = decide(packet)
            stage = "decision_validation"
            decision = validate_decision(raw, pos, config)
            stage = "forecast_review_validation"
            decision.update(validate_forecast_review(raw, feedback))
        except Exception as exc:
            # Only our own validation messages are safe to persist. Never log
            # HTTP exception details, model response text, headers or secrets.
            error = {"known_at": known_at, "event": "decision_error",
                     "error_type": type(exc).__name__, "stage": stage}
            if stage != "model_request" and isinstance(exc, ValueError):
                error["validation_message"] = str(exc)
                if isinstance(raw, dict):
                    fields = ("action", "reason", "difference_from_expectation", "forecast",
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
                        "context_change": context_change, "forecast_benchmarks": benchmarks,
                        **({"market_study_memory": packet["market_study_memory"]} if study_snapshot is not None else {}),
                        **({"autonomous_research_memory": packet["autonomous_research_memory"]} if research_snapshot is not None else {}),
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
        if not pos and calls >= config.max_calls and decision["action"] in ("BUY","SELL"):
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
            "market_study_snapshot": study_snapshot,
            "autonomous_research_snapshot": research_snapshot,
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
    return {"action": action, "reason": "Synthetic smoke decision only",
            "learning_update": "Synthetic feedback acknowledgment only",
            "difference_from_expectation": "Test chronological review", "forecast": {
                "horizon_bars": packet.get("fixed_forecast_horizon") or 4, "up": .33, "flat": .34, "down": .33, "expected_move_pips": 0},
            "thesis": "Synthetic test", "invalidation": "Synthetic test", "extension_condition": "Synthetic test",
            "risk_pips": min(8.0, packet["risk_limits"]["max_risk_pips"]),
            "updated_expectation": "Test holding continuity", "protective_price": None}
