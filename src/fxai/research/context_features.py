"""Versioned, causal numerical representation of market context for strategy research."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fxai.research.market_context import build_market_context, summarize_outcomes

CONTEXT_POLICY = "context_v1"
REGIMES = ("up", "down", "range", "transition_candidate", "mixed")
PHASES = ("range", "transition_candidate", "countertrend", "weakening", "continuation",
          "resumption_candidate", "structure_break_candidate", "uncertain")
NUMERIC = ("momentum_4", "momentum_16", "momentum_change_4", "body_balance",
           "upper_wick_ratio", "lower_wick_ratio", "rsi_change", "macd_hist_change",
           "pullback_atr", "rebound_atr", "regime_volatility_ratio",
           "regime_short_efficiency", "regime_medium_efficiency", "regime_long_efficiency",
           "regime_medium_direction_score", "regime_long_direction_score")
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


def training_context_evidence(paths: list[Path]) -> str:
    """Summarize research-only outcomes, never selection or final candles."""
    summaries = [summarize_outcomes(pd.read_parquet(path)) for path in paths]
    if not summaries:
        return "No training context evidence."
    sample = pd.concat(summaries, ignore_index=True)
    if sample.empty:
        return "No eligible training contexts."
    keys = ["market_regime", "market_phase", "regime_volatility"]
    measures = ["up_frequency", "down_frequency", "flat_frequency", "mean_return_pips"]
    for column in measures:
        sample[column] *= sample["observations"]
    grouped = sample.groupby(keys)[["observations", *measures]].sum().reset_index()
    for column in measures:
        grouped[column] /= grouped["observations"]
    eligible = grouped.loc[grouped["observations"].ge(100)].sort_values("observations", ascending=False)
    return json.dumps({
        "definition": "8 contiguous M15 bars ahead, midpoint move >=5 pips up or down. Overlapping labels are dependent; this is not PnL.",
        "total_observations": int(grouped["observations"].sum()),
        "groups": eligible.head(16).round(4).to_dict(orient="records"),
        "note": "Groups selected by support, not return; small groups omitted. Compare out of sample before use.",
    }, ensure_ascii=False, allow_nan=False)
