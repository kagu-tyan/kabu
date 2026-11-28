"""Market context baseline; inputs must be completed, continuous M15 candles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fxai.research.market_regime import classify_market_regime


PIP_SIZE = 0.01


def _dow_structure(close: pd.Series, high: pd.Series, low: pd.Series,
                   *, left: int = 3, right: int = 3) -> pd.DataFrame:
    window = left + right + 1
    pivot_high = high.shift(right).eq(high.rolling(window, min_periods=window).max())
    pivot_low = low.shift(right).eq(low.rolling(window, min_periods=window).min())
    pivot_high_price = high.shift(right).where(pivot_high)
    pivot_low_price = low.shift(right).where(pivot_low)
    last_high = []
    prev_high = []
    last_low = []
    prev_low = []
    current_high = previous_high = np.nan
    current_low = previous_low = np.nan
    for high_value, low_value in zip(pivot_high_price, pivot_low_price):
        if np.isfinite(high_value):
            previous_high = current_high
            current_high = float(high_value)
        if np.isfinite(low_value):
            previous_low = current_low
            current_low = float(low_value)
        last_high.append(current_high)
        prev_high.append(previous_high)
        last_low.append(current_low)
        prev_low.append(previous_low)
    result = pd.DataFrame(index=close.index)
    result["dow_last_swing_high"] = last_high
    result["dow_prev_swing_high"] = prev_high
    result["dow_last_swing_low"] = last_low
    result["dow_prev_swing_low"] = prev_low
    high_delta = result["dow_last_swing_high"] - result["dow_prev_swing_high"]
    low_delta = result["dow_last_swing_low"] - result["dow_prev_swing_low"]
    threshold = PIP_SIZE
    high_sequence = pd.Series("unknown", index=close.index)
    high_sequence.loc[high_delta.gt(threshold)] = "higher_high"
    high_sequence.loc[high_delta.lt(-threshold)] = "lower_high"
    high_sequence.loc[high_delta.abs().le(threshold)] = "equal_high"
    low_sequence = pd.Series("unknown", index=close.index)
    low_sequence.loc[low_delta.gt(threshold)] = "higher_low"
    low_sequence.loc[low_delta.lt(-threshold)] = "lower_low"
    low_sequence.loc[low_delta.abs().le(threshold)] = "equal_low"
    result["dow_high_sequence"] = high_sequence
    result["dow_low_sequence"] = low_sequence
    trend = pd.Series("unknown", index=close.index)
    trend.loc[high_sequence.eq("higher_high") & low_sequence.eq("higher_low")] = "up_structure"
    trend.loc[high_sequence.eq("lower_high") & low_sequence.eq("lower_low")] = "down_structure"
    trend.loc[high_sequence.eq("higher_high") & low_sequence.eq("lower_low")] = "expanding_structure"
    trend.loc[high_sequence.eq("lower_high") & low_sequence.eq("higher_low")] = "compressing_structure"
    result["dow_trend"] = trend
    break_state = pd.Series("none", index=close.index)
    break_state.loc[close.gt(result["dow_last_swing_high"])] = "bullish_break"
    break_state.loc[close.lt(result["dow_last_swing_low"])] = "bearish_break"
    result["dow_break"] = break_state
    invalidation = pd.Series(np.nan, index=close.index)
    invalidation.loc[trend.eq("up_structure")] = result.loc[trend.eq("up_structure"), "dow_last_swing_low"]
    invalidation.loc[trend.eq("down_structure")] = result.loc[trend.eq("down_structure"), "dow_last_swing_high"]
    result["dow_invalidation_level"] = invalidation
    result["dist_dow_invalidation_pips"] = (close - invalidation).abs() / PIP_SIZE
    return result


def build_market_context(candles: pd.DataFrame) -> pd.DataFrame:
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)
    result = classify_market_regime(data)
    c, o, h, l = (data[f"{name}_mid"].astype(float) for name in ("close", "open", "high", "low"))
    if not np.isfinite(o).all() or ((h < pd.concat([c, o], axis=1).max(axis=1)) | (l > pd.concat([c, o], axis=1).min(axis=1))).any():
        raise ValueError("Invalid OHLC")
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)
    body = c-o
    span = (h-l).replace(0, np.nan)
    result["body_balance"] = body.rolling(8).sum() / body.abs().rolling(8).sum().replace(0, np.nan)
    result["upper_wick_ratio"] = ((h-pd.concat([c,o], axis=1).max(axis=1))/span).rolling(8).mean()
    result["lower_wick_ratio"] = ((pd.concat([c,o], axis=1).min(axis=1)-l)/span).rolling(8).mean()
    for n in (4,16,96):
        result[f"momentum_{n}"] = c.diff(n)/atr
        result[f"momentum_change_{n}"] = c.diff(n).diff(4)/atr
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    result["rsi"] = (100*gain/(gain+loss).replace(0,np.nan)).mask((gain+loss).eq(0),50)
    result["rsi_change"] = result["rsi"].diff(4)
    macd = c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    result["macd_hist_atr"] = (macd-macd.ewm(span=9,adjust=False,min_periods=9).mean())/atr
    result["macd_hist_change"] = result["macd_hist_atr"].diff(4)
    prior_high = h.shift(1).rolling(16).max()
    prior_low = l.shift(1).rolling(16).min()
    result["swing_high_16"] = prior_high
    result["swing_low_16"] = prior_low
    result["dist_swing_high_pips"] = (prior_high - c) / PIP_SIZE
    result["dist_swing_low_pips"] = (c - prior_low) / PIP_SIZE
    result["break_high"] = c.gt(prior_high)
    result["break_low"] = c.lt(prior_low)
    result = pd.concat([result, _dow_structure(c, h, l)], axis=1)
    range_high = h.shift(1).rolling(96).max()
    range_low = l.shift(1).rolling(96).min()
    range_width = (range_high - range_low).replace(0, np.nan)
    result["atr_pips"] = atr / PIP_SIZE
    result["range_high_96"] = range_high
    result["range_low_96"] = range_low
    result["dist_range_high_pips"] = (range_high - c) / PIP_SIZE
    result["dist_range_low_pips"] = (c - range_low) / PIP_SIZE
    result["range_position_96"] = (c - range_low) / range_width
    result["dist_range_high_atr"] = (range_high - c) / atr
    result["dist_range_low_atr"] = (c - range_low) / atr
    location = pd.Series("unknown", index=c.index)
    pos = result["range_position_96"]
    location.loc[pos.notna() & pos.le(0.20)] = "lower_edge"
    location.loc[pos.gt(0.20) & pos.le(0.40)] = "lower_half"
    location.loc[pos.gt(0.40) & pos.lt(0.60)] = "center"
    location.loc[pos.ge(0.60) & pos.lt(0.80)] = "upper_half"
    location.loc[pos.ge(0.80)] = "upper_edge"
    result["range_location_96"] = location
    result["pullback_atr"] = (h.rolling(96).max()-c)/atr
    result["rebound_atr"] = (c-l.rolling(96).min())/atr
    direction = result["market_regime"]
    phase = pd.Series("uncertain",index=c.index)
    phase.loc[direction.eq("range")] = "range"
    phase.loc[direction.eq("transition_candidate")] = "transition_candidate"
    m = result["momentum_4"]
    change = result["momentum_change_4"]
    for sign, trend in ((1,"up"),(-1,"down")):
        active = direction.eq(trend) & m.notna() & change.notna()
        aligned = sign*m
        acceleration = sign*change
        # Provisional ATR deadband; calibrate only on training data.
        phase.loc[active & aligned.lt(-0.25)] = "countertrend"
        phase.loc[active & aligned.ge(-0.25) & (aligned.le(0.25) | acceleration.lt(-0.25))] = "weakening"
        phase.loc[active & aligned.gt(0.25) & acceleration.ge(-0.25)] = "continuation"
        phase.loc[active & aligned.gt(0.25) & (sign*m.shift(4)).lt(-0.25)] = "resumption_candidate"
        broken = result["break_low"] if sign == 1 else result["break_high"]
        phase.loc[active & broken] = "structure_break_candidate"
    result["market_phase"] = phase
    result["previous_phase"] = phase.shift(1).fillna("uncertain")
    contiguous = data["timestamp"].diff().eq(pd.Timedelta(minutes=15)).rolling(8).sum().eq(8)
    result["context_ready"] = contiguous & direction.ne("unknown") & result[["momentum_4","momentum_change_4","rsi_change","macd_hist_change","regime_volatility_ratio"]].notna().all(axis=1)
    return result


def summarize_outcomes(candles: pd.DataFrame, *, horizon: int = 8, threshold_pips: float = 5, pip_size: float = 0.01) -> pd.DataFrame:
    """Descriptive training-only frequencies, not calibrated probabilities.
    
    Pass only the training partition. Overlapping observations are dependent.
    """
    if horizon <= 0 or threshold_pips <= 0 or pip_size <= 0:
        raise ValueError("Positive horizon, threshold and pip size required")
    data = candles.sort_values("timestamp").reset_index(drop=True)
    context = build_market_context(data)
    future = (data["close_mid"].shift(-horizon)-data["close_mid"])/pip_size
    times = pd.to_datetime(data["timestamp"], utc=True)
    contiguous_future = (times.shift(-horizon) - times).eq(pd.Timedelta(minutes=15*horizon))
    valid = context["context_ready"] & future.notna() & contiguous_future
    sample = context.loc[valid,["market_regime","market_phase","regime_volatility"]].copy()
    sample["up"] = future.loc[valid].ge(threshold_pips)
    sample["down"] = future.loc[valid].le(-threshold_pips)
    sample["flat"] = ~(sample["up"] | sample["down"])
    sample["return_pips"] = future.loc[valid]
    return sample.groupby(["market_regime","market_phase","regime_volatility"]).agg(
        observations=("up","size"), up_frequency=("up","mean"),
        down_frequency=("down","mean"), flat_frequency=("flat","mean"),
        mean_return_pips=("return_pips","mean")
    ).reset_index()
