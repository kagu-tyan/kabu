from __future__ import annotations

import numpy as np
import pandas as pd

from fxai.config import Instrument


def build_feature_dataset(
    candles: pd.DataFrame,
    instrument: Instrument,
    *,
    horizon_bars: int = 4,
    threshold_pips: float = 3.0,
) -> pd.DataFrame:
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive")
    if threshold_pips <= 0:
        raise ValueError("threshold_pips must be positive")

    features = build_feature_frame(candles, instrument)
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    close = data.sort_values("timestamp").reset_index(drop=True)["close_mid"].astype(float)
    future_close = close.shift(-horizon_bars)
    future_return_pips = (future_close - close) / instrument.pip_size
    features["future_return_pips"] = future_return_pips
    features["target"] = 0
    features.loc[future_return_pips >= threshold_pips, "target"] = 1
    features.loc[future_return_pips <= -threshold_pips, "target"] = -1

    return features.dropna().reset_index(drop=True)



def build_feature_frame(candles: pd.DataFrame, instrument: Instrument) -> pd.DataFrame:
    """Causal features only; retain the full timeline, including the latest completed bar."""
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)
    if data["timestamp"].isna().any() or data["timestamp"].duplicated().any():
        raise ValueError("Invalid or duplicate candle timestamps")

    features = pd.DataFrame({"timestamp": data["timestamp"]})
    close = data["close_mid"].astype(float)
    high = data["high_mid"].astype(float)
    low = data["low_mid"].astype(float)
    open_ = data["open_mid"].astype(float)

    features["return_1"] = close.pct_change(1)
    features["return_4"] = close.pct_change(4)
    features["return_16"] = close.pct_change(16)
    features["return_96"] = close.pct_change(96)
    features["return_384"] = close.pct_change(384)
    features["body_pips"] = (close - open_) / instrument.pip_size
    features["range_pips"] = (high - low) / instrument.pip_size
    features["upper_wick_pips"] = (high - pd.concat([open_, close], axis=1).max(axis=1)) / instrument.pip_size
    features["lower_wick_pips"] = (pd.concat([open_, close], axis=1).min(axis=1) - low) / instrument.pip_size
    features["spread_pips"] = data["spread_pips"].astype(float)

    moving_averages: dict[int, pd.Series] = {}
    for window in (5, 20, 50, 96, 384, 960):
        ma = close.rolling(window, min_periods=window).mean()
        moving_averages[window] = ma
        features[f"ma_{window}_gap_pips"] = (close - ma) / instrument.pip_size

    features["trend_1d_pips"] = (close - close.shift(96)) / instrument.pip_size
    features["trend_4d_pips"] = (close - close.shift(384)) / instrument.pip_size
    features["trend_10d_pips"] = (close - close.shift(960)) / instrument.pip_size
    features["ma_96_slope_4h_pips"] = (moving_averages[96] - moving_averages[96].shift(16)) / instrument.pip_size
    features["ma_384_slope_1d_pips"] = (moving_averages[384] - moving_averages[384].shift(96)) / instrument.pip_size
    features["regime_up"] = ((close > moving_averages[96]) & (moving_averages[96] > moving_averages[384])).astype(int)
    features["regime_down"] = ((close < moving_averages[96]) & (moving_averages[96] < moving_averages[384])).astype(int)

    features["rsi_14"] = _rsi(close, 14)
    features["atr_14_pips"] = _atr(high, low, close, 14) / instrument.pip_size
    macd_line, macd_signal, macd_hist = _macd(close)
    features["macd_line_pips"] = macd_line / instrument.pip_size
    features["macd_signal_pips"] = macd_signal / instrument.pip_size
    features["macd_hist_pips"] = macd_hist / instrument.pip_size
    features["adx_14"] = _adx(high, low, close, 14)
    _add_bollinger_features(features, close, instrument)
    _add_recent_high_low_features(features, close, high, low, instrument)
    _add_fibonacci_features(features, close, high, low, instrument)
    features["volatility_20_pips"] = close.diff().rolling(20, min_periods=20).std() / instrument.pip_size
    features["volatility_96_pips"] = close.diff().rolling(96, min_periods=96).std() / instrument.pip_size
    features["hour_utc"] = data["timestamp"].dt.hour
    features["day_of_week"] = data["timestamp"].dt.dayofweek

    return features.replace([np.inf, -np.inf], np.nan)


def _rsi(close: pd.Series, window: int) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-diff.clip(upper=0)).rolling(window, min_periods=window).mean()
    total = gain + loss
    return (100 * gain / total.replace(0, np.nan)).mask(total.eq(0), 50.0)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window, min_periods=window).mean()


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema_fast - ema_slow
    signal = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    histogram = macd_line - signal
    return macd_line, signal, histogram


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = _atr(high, low, close, window)
    plus_di = 100 * plus_dm.rolling(window, min_periods=window).sum() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(window, min_periods=window).sum() / atr.replace(0, np.nan)
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    return dx.rolling(window, min_periods=window).mean()


def _add_bollinger_features(features: pd.DataFrame, close: pd.Series, instrument: Instrument) -> None:
    window = 20
    middle = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std()
    upper = middle + 2 * std
    lower = middle - 2 * std
    width = upper - lower
    features["bb_width_pips"] = width / instrument.pip_size
    features["bb_position"] = (close - lower) / width.replace(0, np.nan)
    features["bb_upper_distance_pips"] = (upper - close) / instrument.pip_size
    features["bb_lower_distance_pips"] = (close - lower) / instrument.pip_size
    features["bb_above_upper"] = (close > upper).astype(int)
    features["bb_below_lower"] = (close < lower).astype(int)


def _add_recent_high_low_features(
    features: pd.DataFrame,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    instrument: Instrument,
) -> None:
    for window in (20, 96, 384):
        recent_high = high.rolling(window, min_periods=window).max()
        recent_low = low.rolling(window, min_periods=window).min()
        range_ = recent_high - recent_low
        features[f"dist_recent_high_{window}_pips"] = (recent_high - close) / instrument.pip_size
        features[f"dist_recent_low_{window}_pips"] = (close - recent_low) / instrument.pip_size
        features[f"range_position_{window}"] = (close - recent_low) / range_.replace(0, np.nan)


def _add_fibonacci_features(
    features: pd.DataFrame,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    instrument: Instrument,
) -> None:
    for window in (96, 384):
        swing_high = high.rolling(window, min_periods=window).max()
        swing_low = low.rolling(window, min_periods=window).min()
        swing_range = swing_high - swing_low
        features[f"fib_position_{window}"] = (close - swing_low) / swing_range.replace(0, np.nan)
        for level in (0.236, 0.382, 0.5, 0.618, 0.786):
            level_price = swing_low + swing_range * level
            level_name = str(level).replace(".", "")
            features[f"fib_{level_name}_distance_{window}_pips"] = (close - level_price) / instrument.pip_size
            features[f"near_fib_{level_name}_{window}"] = (
                (close - level_price).abs() <= 0.25 * _atr(high, low, close, 14)
            ).astype(int)
