from __future__ import annotations

import pandas as pd


def moving_average_signal(candles: pd.DataFrame, *, fast: int = 8, slow: int = 32) -> pd.Series:
    if fast <= 0 or slow <= 0:
        raise ValueError("fast and slow must be positive")
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")

    close = candles["close_mid"].astype(float)
    fast_ma = close.rolling(fast, min_periods=fast).mean()
    slow_ma = close.rolling(slow, min_periods=slow).mean()

    signal = pd.Series(0, index=candles.index, dtype=int)
    signal[fast_ma > slow_ma] = 1
    signal[fast_ma < slow_ma] = -1
    return signal


def wait_signal(candles: pd.DataFrame) -> pd.Series:
    return pd.Series(0, index=candles.index, dtype=int)
