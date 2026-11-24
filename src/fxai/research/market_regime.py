"""Causal market-state baseline for completed M15 candles.

This is a research baseline, not a validated trading signal. Horizons are
measured in observed bars, not elapsed calendar time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify_market_regime(candles: pd.DataFrame) -> pd.DataFrame:
    """Return state at each completed candle without future information."""
    data = candles.sort_values("timestamp").reset_index(drop=True)
    timestamps = pd.to_datetime(data["timestamp"], utc=True)
    if timestamps.duplicated().any():
        raise ValueError("Duplicate candle timestamps")
    close = data["close_mid"].astype(float)
    high = data["high_mid"].astype(float)
    low = data["low_mid"].astype(float)
    if not np.isfinite(pd.concat([close, high, low], axis=1)).all().all():
        raise ValueError("Non-finite candle prices")
    if (close <= 0).any() or (high < low).any():
        raise ValueError("Invalid candle prices")
    result = pd.DataFrame({"timestamp": timestamps})
    for name, bars in (("short", 16), ("medium", 96), ("long", 384)):
        displacement = close.diff(bars)
        path = close.diff().abs().rolling(bars, min_periods=bars).sum()
        efficiency = displacement.abs() / path.replace(0, np.nan)
        efficiency = efficiency.mask(path.eq(0), 0.0)
        state = pd.Series("unknown", index=close.index)
        ready = efficiency.notna()
        state.loc[ready & (efficiency < 0.15)] = "range"
        state.loc[ready & (efficiency >= 0.15)] = "mixed"
        state.loc[ready & (efficiency >= 0.30) & (displacement > 0)] = "up"
        state.loc[ready & (efficiency >= 0.30) & (displacement < 0)] = "down"
        result[f"regime_{name}"] = state
        result[f"regime_{name}_efficiency"] = efficiency
    medium = result["regime_medium"]
    long = result["regime_long"]
    short = result["regime_short"]
    ready = (result[["regime_short", "regime_medium", "regime_long"]] != "unknown").all(axis=1)
    state = pd.Series("unknown", index=close.index)
    state.loc[ready] = "mixed"
    for direction in ("up", "down"):
        state.loc[ready & medium.eq(direction) & long.eq(direction)] = direction
    state.loc[ready & medium.eq("range") & long.eq("range")] = "range"
    conflict = (medium.eq("up") & long.eq("down")) | (medium.eq("down") & long.eq("up"))
    state.loc[ready & conflict] = "transition_candidate"
    result["market_regime"] = state
    result["regime_short_conflict"] = ((short.eq("up") & state.eq("down")) | (short.eq("down") & state.eq("up")))
    volatility = close.pct_change(fill_method=None).rolling(96, min_periods=96).std()
    baseline = volatility.rolling(384, min_periods=384).median().shift(1)
    ratio = volatility / baseline.replace(0, np.nan)
    result["regime_volatility_ratio"] = ratio
    result["regime_volatility"] = np.select(
        [ratio.isna(), ratio >= 1.5, ratio <= 0.67],
        ["unknown", "high", "low"], default="normal"
    )
    return result
