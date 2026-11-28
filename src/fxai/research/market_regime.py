"""Causal market-state baseline for completed M15 candles.

This is a research baseline, not a validated trading signal. Horizons are
measured in observed bars, not elapsed calendar time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify_market_regime(candles: pd.DataFrame) -> pd.DataFrame:
    """Return state at each completed candle without future information."""
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)
    timestamps = data["timestamp"]
    if timestamps.isna().any() or timestamps.duplicated().any():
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
        # Scale direction by realized movement rather than using the same
        # path-efficiency threshold for every horizon. Not a statistical z-score.
        noise = close.diff().pow(2).rolling(bars, min_periods=bars).sum().pow(0.5)
        direction_score = (displacement / noise.replace(0, np.nan)).mask(noise.eq(0), 0.0)
        state = pd.Series("unknown", index=close.index)
        ready = direction_score.notna()
        state.loc[ready] = "mixed"
        state.loc[ready & direction_score.abs().le(0.75)] = "range"
        state.loc[ready & direction_score.ge(1.5)] = "up"
        state.loc[ready & direction_score.le(-1.5)] = "down"
        result[f"regime_{name}"] = state
        result[f"regime_{name}_efficiency"] = efficiency
        result[f"regime_{name}_direction_score"] = direction_score
    medium = result["regime_medium"]
    long = result["regime_long"]
    short = result["regime_short"]
    ready = (result[["regime_short", "regime_medium", "regime_long"]] != "unknown").all(axis=1)
    state = pd.Series("unknown", index=close.index)
    state.loc[ready] = "mixed"
    for direction in ("up", "down"):
        # A medium-horizon pause does not erase the broad directional context.
        state.loc[ready & long.eq(direction) & (medium.eq(direction) | medium.isin(["range", "mixed"]))] = direction
    state.loc[ready & medium.eq("range") & long.eq("range")] = "range"
    conflict = (medium.eq("up") & long.eq("down")) | (medium.eq("down") & long.eq("up"))
    state.loc[ready & conflict] = "transition_candidate"
    result["market_regime"] = state
    result["regime_short_conflict"] = ((short.eq("up") & state.eq("down")) | (short.eq("down") & state.eq("up")))
    result["short_trend"] = short
    result["working_trend"] = medium
    result["parent_trend"] = long
    alignment = pd.Series("unknown", index=close.index)
    parent_direction = long.isin(["up", "down"])
    alignment.loc[ready & long.eq("range")] = "parent_range"
    alignment.loc[ready & long.eq("mixed")] = "parent_mixed"
    alignment.loc[ready & parent_direction & short.eq(long)] = "aligned_with_parent"
    alignment.loc[ready & parent_direction & short.isin(["range", "mixed"])] = "parent_trend_pause"
    alignment.loc[ready & long.eq("up") & short.eq("down")] = "short_pullback_in_parent_up"
    alignment.loc[ready & long.eq("down") & short.eq("up")] = "short_rally_in_parent_down"
    result["short_parent_alignment"] = alignment
    trade_bias = pd.Series("unknown", index=close.index)
    trade_bias.loc[ready & long.eq("up") & short.eq("up")] = "prefer_buy"
    trade_bias.loc[ready & long.eq("up") & short.eq("down")] = "buy_pullback_or_wait"
    trade_bias.loc[ready & long.eq("up") & short.isin(["range", "mixed"])] = "buy_bias_wait_for_resume"
    trade_bias.loc[ready & long.eq("down") & short.eq("down")] = "prefer_sell"
    trade_bias.loc[ready & long.eq("down") & short.eq("up")] = "sell_rally_or_wait"
    trade_bias.loc[ready & long.eq("down") & short.isin(["range", "mixed"])] = "sell_bias_wait_for_resume"
    trade_bias.loc[ready & long.eq("range")] = "range_tactics"
    trade_bias.loc[ready & long.eq("mixed")] = "mixed_parent_wait_for_clarity"
    result["parent_trade_bias"] = trade_bias
    volatility = close.pct_change(fill_method=None).rolling(96, min_periods=96).std()
    baseline = volatility.rolling(384, min_periods=384).median().shift(1)
    ratio = volatility / baseline.replace(0, np.nan)
    result["regime_volatility_ratio"] = ratio
    result["regime_volatility"] = np.select(
        [ratio.isna(), ratio >= 1.5, ratio <= 0.67],
        ["unknown", "high", "low"], default="normal"
    )
    return result
