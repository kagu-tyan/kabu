"""Predeclared descriptive market-behavior study, not a trading strategy.

Only research candles. No LLM, optimization, or order execution. Future
outcomes are labels, never inputs to the event definitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fxai.research.market_context import build_market_context
from fxai.research.trader_replay import prepare_candles, PIP, STEP

POLICY = "range_break_study_v1"
HORIZONS = (4, 8, 16)
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
MATCH = ["month", "market_regime", "regime_volatility", "session"]
HYPOTHESES = (
    ("break_low", "range_or_mixed", "break_low"),
    ("strong_momentum", "break_low", "strong_momentum"),
    ("shallow_rebound", "strong_momentum", "shallow_rebound"),
)
METRICS = ("return_pips", "down", "up", "flat", "down_excursion_pips",
           "up_excursion_pips")


def observations(candles, horizon):
    if horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")
    data = prepare_candles(candles)
    ctx = build_market_context(data)
    t = data["timestamp"]
    c = data["close_mid"]
    # Require a continuous 96-bar lookback for the rebound feature and a
    # complete future path. Fixed grid, independent of events and outcomes.
    past_ok = t.diff().eq(STEP).rolling(95).sum().eq(95)
    future_ok = (t.shift(-horizon)-t).eq(STEP*horizon)
    mature = t.shift(-horizon) + STEP
    known = t + STEP
    eligible = (ctx["context_ready"] & past_ok & future_ok
                & np.isfinite(ctx[["momentum_4", "rebound_atr"]]).all(axis=1)
                & ctx["market_regime"].isin(["range", "mixed"])
                & ctx["regime_volatility"].isin(["low", "normal", "high"])
                & (np.arange(len(data)) % (horizon+1) == 0)
                & ((known < SPLIT) == (mature < SPLIT)))
    out = ctx.loc[eligible, ["market_regime", "regime_volatility", "momentum_4", "rebound_atr", "break_low"]].copy()
    out["origin_index"] = out.index
    out["known_at"] = known
    out["outcome_known_at"] = mature
    out["period"] = np.where(out["known_at"] < SPLIT, "earlier", "later")
    out["month"] = out["known_at"].dt.strftime("%Y-%m")
    out["session"] = out["known_at"].dt.hour // 6
    out["range_or_mixed"] = True
    out["strong_momentum"] = out["break_low"] & out["momentum_4"].le(-2.0)
    out["shallow_rebound"] = out["strong_momentum"] & out["rebound_atr"].le(0.5)
    out["return_pips"] = (c.shift(-horizon)-c)/PIP
    out["down"] = out["return_pips"].le(-5.0)
    out["up"] = out["return_pips"].ge(5.0)
    out["flat"] = ~(out["down"] | out["up"])
    out["down_excursion_pips"] = ((c-data["low_mid"].rolling(horizon).min().shift(-horizon))/PIP).clip(lower=0)
    out["up_excursion_pips"] = ((data["high_mid"].rolling(horizon).max().shift(-horizon)-c)/PIP).clip(lower=0)
    # Descriptive fixed-horizon short proxy, NOT a stop-managed strategy.
    # Exclude unexecutable entry conditions using the same replay thresholds.
    spread = (data["open_ask"]-data["open_bid"]).shift(-1)/PIP
    gap = (data["open_mid"].shift(-1)-c).abs()/PIP
    out["short_proxy_pips"] = ((data["open_bid"].shift(-1)-data["close_ask"].shift(-horizon))/PIP-0.4).where(
        spread.le(3.0) & gap.le(5.0))
    return out.reset_index(drop=True)


def summarize(frame):
    if frame.empty:
        return {"n": 0}
    proxy = frame["short_proxy_pips"].dropna()
    return {"n": len(frame), **{k: float(frame[k].mean()) for k in METRICS},
            "median_return_pips": float(frame["return_pips"].median()),
            "short_proxy_n": len(proxy),
            "short_proxy_mean_pips": float(proxy.mean()) if len(proxy) else None}


def compare(frame, parent, event):
    """Disjoint controls in the same month/regime/volatility/UTC session.

    Weight each stratum's control mean by its event count, not its control
    count. Unmatched events are reported, not silently extrapolated.
    """
    pool = frame.loc[frame[parent]]
    events = pool.loc[pool[event]]
    controls = pool.loc[~pool[event]]
    strata = []
    for key, group in pool.groupby(MATCH, sort=True):
        a, b = group.loc[group[event]], group.loc[~group[event]]
        if a.empty or b.empty:
            continue
        sa, sb = summarize(a), summarize(b)
        strata.append({"month": key[0], "regime": key[1], "volatility": key[2],
                       "session": int(key[3]), "event": sa, "control": sb})
    n = sum(g["event"]["n"] for g in strata)
    def weighted(metric, side, groups):
        count = sum(g["event"]["n"] for g in groups)
        return sum(g["event"]["n"]*g[side][metric] for g in groups)/count
    matched = None
    monthly = []
    if n:
        a = {k: weighted(k, "event", strata) for k in METRICS}
        b = {k: weighted(k, "control", strata) for k in METRICS}
        matched = {"event": a, "control": b, "difference": {k: a[k]-b[k] for k in METRICS}}
        for month in sorted({g["month"] for g in strata}):
            gs = [g for g in strata if g["month"] == month]
            monthly.append({"month": month, "event_n": sum(g["event"]["n"] for g in gs),
                            "control_n": sum(g["control"]["n"] for g in gs),
                            "down_frequency_difference": weighted("down", "event", gs)-weighted("down", "control", gs),
                            "return_difference_pips": weighted("return_pips", "event", gs)-weighted("return_pips", "control", gs)})
    # A descriptive stability check, not an independent-sample significance test.
    return {"event": summarize(events), "control": summarize(controls),
            "matched_event_n": n, "matched_control_n": sum(g["control"]["n"] for g in strata),
            "unmatched_event_n": len(events)-n, "matched": matched, "monthly": monthly,
            "support": "limited" if n < 20 or len(monthly) < 4 else "descriptive_only",
            "strata": strata}


def study(candles):
    results = []
    for h in HORIZONS:
        frame = observations(candles, h)
        for name, parent, event in HYPOTHESES:
            periods = {p: compare(frame.loc[frame["period"].eq(p)], parent, event)
                       for p in ("earlier", "later")}
            # No automatic promotion: both periods are research data.
            results.append({"hypothesis": name, "parent": parent, "horizon_bars": h, "periods": periods})
    return {"policy": POLICY, "split_known_at": SPLIT.isoformat(),
            "thresholds": {"break_low_lookback": 16, "momentum_4_atr_max": -2.0,
                           "rebound_atr_max": 0.5, "direction_threshold_pips": 5.0,
                           "short_proxy_slippage_each_pips": 0.2},
            "sampling": "fixed index grid stride horizon+1; continuous 96-bar lookback and complete future path; no split-crossing outcomes",
            "warning": "Descriptive matched associations, not causal effects, calibrated odds, independent samples or proven profit. No stop, margin, commission or swap in short proxy. No selection/final data or automatic knowledge promotion.",
            "results": results}
