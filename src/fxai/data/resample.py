from __future__ import annotations

import pandas as pd

from fxai.config import Instrument


def m1_to_m15(m1: pd.DataFrame, instrument: Instrument, *, drop_weekends: bool = True) -> pd.DataFrame:
    if m1.empty:
        return pd.DataFrame()

    df = m1.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if drop_weekends:
        df = df[df["timestamp"].dt.dayofweek < 5]
    df = df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()

    aggregations = {
        "open_bid": "first",
        "high_bid": "max",
        "low_bid": "min",
        "close_bid": "last",
        "volume_bid": "sum",
        "open_ask": "first",
        "high_ask": "max",
        "low_ask": "min",
        "close_ask": "last",
        "volume_ask": "sum",
    }
    existing = {column: func for column, func in aggregations.items() if column in df.columns}
    m15 = df.resample("15min", label="left", closed="left").agg(existing).dropna(
        subset=["open_bid", "close_bid", "open_ask", "close_ask"],
        how="any",
    )

    m15["open_mid"] = (m15["open_bid"] + m15["open_ask"]) / 2
    m15["high_mid"] = (m15["high_bid"] + m15["high_ask"]) / 2
    m15["low_mid"] = (m15["low_bid"] + m15["low_ask"]) / 2
    m15["close_mid"] = (m15["close_bid"] + m15["close_ask"]) / 2
    m15["spread"] = m15["close_ask"] - m15["close_bid"]
    m15["spread_pips"] = m15["spread"] / instrument.pip_size

    return m15.reset_index()
