"""Versioned, causal numerical representation of market context for strategy research."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fxai.research.market_context import build_market_context

CONTEXT_POLICY = "context_v1"
REGIMES = ("up", "down", "range", "transition_candidate", "mixed")
PHASES = ("range", "transition_candidate", "countertrend", "weakening", "continuation",
          "resumption_candidate", "structure_break_candidate", "uncertain")
NUMERIC = ("momentum_4", "momentum_16", "momentum_change_4", "body_balance",
           "upper_wick_ratio", "lower_wick_ratio", "rsi_change", "macd_hist_change",
           "pullback_atr", "rebound_atr", "regime_volatility_ratio",
           "regime_short_efficiency", "regime_medium_efficiency", "regime_long_efficiency")
CONTEXT_CATEGORIES = tuple(f"ctx_regime_{x}" for x in REGIMES) + tuple(f"ctx_phase_{x}" for x in PHASES)
CONTEXT_COLUMNS = ("ctx_ready",) + CONTEXT_CATEGORIES + tuple(f"ctx_{x}" for x in NUMERIC)


def attach_context(features: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """Use only completed candle history, join exactly on timestamps, never forward-fill."""
    base = features.copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True)
    if base["timestamp"].isna().any() or base["timestamp"].duplicated().any():
        raise ValueError("Invalid or duplicate feature timestamps")
    if any(column.startswith("ctx_") for column in base.columns):
        raise ValueError("Context must be recomputed from candles, not pre-existing columns")
    raw = candles.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    if raw["timestamp"].isna().any() or raw["timestamp"].duplicated().any():
        raise ValueError("Invalid or duplicate candle timestamps")
    context = build_market_context(raw)
    result = pd.DataFrame({"timestamp": context["timestamp"]})
    result["ctx_ready"] = (context["context_ready"] & context["market_phase"].ne("uncertain")).astype(int)
    for name in REGIMES:
        result[f"ctx_regime_{name}"] = context["market_regime"].eq(name).astype(int)
    for name in PHASES:
        result[f"ctx_phase_{name}"] = context["market_phase"].eq(name).astype(int)
    for name in NUMERIC:
        result[f"ctx_{name}"] = context[name].astype(float).replace([np.inf, -np.inf], np.nan)
    merged = base.merge(result, on="timestamp", how="left", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Features contain timestamps absent from source candles")
    return merged.drop(columns="_merge").sort_values("timestamp").reset_index(drop=True)


def gate_signals(signals: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    ready = features.set_index("timestamp")["ctx_ready"]
    output = signals.copy()
    allowed = output["timestamp"].map(ready).eq(1)
    blocked = ~allowed & output["signal"].ne(0)
    output.loc[~allowed, "signal"] = 0
    output.loc[~allowed, "reason"] = "WAIT: market context not ready or unclear"
    output["context_blocked"] = blocked
    return output
