"""Causal attention scheduler, not a trading signal or calibrated edge."""
from __future__ import annotations

import math
from fxai.research.trader_replay import PIP, STEP

POLICY = "dynamic_timing_v1"
TIMING_PROMPT = """decision_timing is a program-generated attention alert, not a BUY/SELL signal. Assess short observed price changes separately from medium/long regime descriptions. A short momentum reversal or new structure break may be noise, a pullback or the start of a transition; compare competing explanations and invalidating evidence. Do not assume a regime label is current truth. An early review changes only when you think, not the required forecast horizon, risk limits or evidence required to trade. Explain relevant changes in reason or difference_from_expectation. No forced entry or mechanical reversal."""


def early_limit(max_calls):
    # Prespecified attention quota, not tuned to a replay's profits.
    return None if max_calls is None else max_calls // 4


def observe(data, context, i, previous_index):
    """Only completed candles at or before i. ATR reference excludes current bar."""
    if not 0 <= i < len(data) or (previous_index is not None and not 0 <= previous_index < i):
        raise ValueError("Invalid observation indices")
    row = data.iloc[i]
    state = context.iloc[i]
    def continuous(n):
        return i >= n and data["timestamp"].iloc[i-n:i+1].diff().iloc[1:].eq(STEP).all()
    def move(n):
        return float((row["close_mid"]-data.iloc[i-n]["close_mid"])/PIP) if continuous(n) else None
    def finite(value):
        v = float(value)
        return v if math.isfinite(v) else None
    # 14 previous true ranges require 15 previous closes plus current continuity.
    atr = None
    if continuous(15):
        ranges = []
        for j in range(i-14, i):
            bar = data.iloc[j]
            prev_close = data.iloc[j-1]["close_mid"]
            ranges.append(max(bar["high_mid"]-bar["low_mid"],
                              abs(bar["high_mid"]-prev_close), abs(bar["low_mid"]-prev_close))/PIP)
        atr = float(sum(ranges)/14)
    elapsed = None if previous_index is None else i-previous_index
    since = move(elapsed) if elapsed is not None else None
    one = move(1)
    m = finite(state["momentum_4"])
    old = None if previous_index is None else finite(context.iloc[previous_index]["momentum_4"])
    flags = []
    ready = bool(state["context_ready"])
    # No event-driven decisions across discontinuities or without a valid reference.
    if ready and since is not None and atr is not None and atr > 0:
        if abs(one) >= max(5.0, 1.5*atr):
            flags.append("single_bar_shock")
        if abs(since) >= max(8.0, 2.0*atr):
            flags.append("move_since_decision")
        if m is not None and old is not None and ((old <= -.75 and m >= .75) or (old >= .75 and m <= -.75)):
            flags.append("short_momentum_reversal")
        for k in ("break_high", "break_low"):
            if bool(state[k]) and not bool(context.iloc[i-1][k]):
                flags.append("new_"+k)
        # Phase changes are descriptive, not proof of reversal.
        if (state["market_phase"] in ("countertrend", "resumption_candidate", "structure_break_candidate", "transition_candidate")
                and state["market_phase"] != context.iloc[previous_index]["market_phase"]
                and state["market_phase"] != context.iloc[i-1]["market_phase"]):
            flags.append("phase_change")
    def rounded(v):
        return None if v is None else round(v, 5)
    return {"policy": POLICY, "known_at": (row["timestamp"]+STEP).isoformat(),
            "context_ready": ready, "bars_since_decision": elapsed,
            "move_pips": {str(n): rounded(move(n)) for n in (1,4,16)},
            "move_since_decision_pips": rounded(since), "prior_atr14_pips": rounded(atr),
            "momentum_4": rounded(m), "previous_decision_momentum_4": rounded(old),
            "regimes": {k: str(state["regime_"+k]) for k in ("short","medium","long")},
            "phase": str(state["market_phase"]),
            "break_high": bool(state["break_high"]), "break_low": bool(state["break_low"]),
            "flags": flags}


def choose_timing(observed, *, holding, flat_interval, calls, max_calls, early_used):
    """Normal cadence resets after any decision. Early reviews use the same cap."""
    if max_calls is not None and calls >= max_calls:
        reason = "budget_exhausted"
    elif holding:
        reason = "holding"
    elif not observed["context_ready"]:
        reason = "context_not_ready"
    elif observed["bars_since_decision"] is None or observed["bars_since_decision"] >= flat_interval:
        reason = "scheduled"
    elif not observed["flags"]:
        reason = "not_due"
    elif max_calls is not None and early_used >= early_limit(max_calls):
        reason = "early_quota"
    elif max_calls is not None and max_calls-calls <= 1:
        reason = "early_budget"
    else:
        reason = "early_change"
    return {**observed, "reason": reason,
            "due": reason in ("holding", "scheduled", "early_change"),
            "calls_remaining_before_decision": None if max_calls is None else max_calls-calls,
            "early_remaining_before_decision": None if max_calls is None else max(0,early_limit(max_calls)-early_used)}
