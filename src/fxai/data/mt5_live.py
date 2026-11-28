from __future__ import annotations

from pathlib import Path

import pandas as pd

from fxai.config import AUDJPY, PROCESSED_DIR


def load_mt5_m15_candles(*, symbol: str = "AUDJPY", bars: int = 1200) -> pd.DataFrame:
    """Read completed M15 candles from a running, logged-in MetaTrader 5 terminal.

    The MT5 Python package talks to the local desktop terminal. It does not place
    orders here; this function only reads historical candles.
    """
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:  # pragma: no cover - depends on local Windows package.
        raise RuntimeError("MetaTrader5 Python package is not installed") from exc

    if bars < 250:
        raise ValueError("bars must be at least 250 for live context")
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"MT5 symbol_select failed for {symbol}: {mt5.last_error()}")
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"MT5 symbol info not found for {symbol}: {mt5.last_error()}")
        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 1, bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 returned no M15 rates for {symbol}: {mt5.last_error()}")
        data = pd.DataFrame(rates)
    finally:
        mt5.shutdown()

    data["timestamp"] = _normalize_server_time(pd.to_datetime(data["time"], unit="s", utc=True))
    point = float(info.point or 0.001)
    spread_price = data["spread"].astype(float).clip(lower=0.0) * point
    volume = data.get("tick_volume", pd.Series([0] * len(data))).astype(float)
    frame = pd.DataFrame(
        {
            "timestamp": data["timestamp"],
            "open_bid": data["open"].astype(float),
            "high_bid": data["high"].astype(float),
            "low_bid": data["low"].astype(float),
            "close_bid": data["close"].astype(float),
            "volume_bid": volume,
            "open_ask": data["open"].astype(float) + spread_price,
            "high_ask": data["high"].astype(float) + spread_price,
            "low_ask": data["low"].astype(float) + spread_price,
            "close_ask": data["close"].astype(float) + spread_price,
            "volume_ask": volume,
        }
    )
    frame["open_mid"] = (frame["open_bid"] + frame["open_ask"]) / 2
    frame["high_mid"] = (frame["high_bid"] + frame["high_ask"]) / 2
    frame["low_mid"] = (frame["low_bid"] + frame["low_ask"]) / 2
    frame["close_mid"] = (frame["close_bid"] + frame["close_ask"]) / 2
    frame["spread"] = frame["close_ask"] - frame["close_bid"]
    frame["spread_pips"] = frame["spread"] / AUDJPY.pip_size
    return frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _normalize_server_time(timestamps: pd.Series) -> pd.Series:
    """Convert MT5 broker-server candle labels to approximate UTC labels.

    Some MT5 servers label candles in broker server time even though the Python
    timestamp is timezone-naive epoch-like data. For live monitoring we need the
    candle close to line up with the local UTC clock, so estimate a whole-hour
    server offset from the latest completed M15 bar.
    """
    if timestamps.empty:
        return timestamps
    now = pd.Timestamp.now(tz="UTC")
    latest = pd.Timestamp(timestamps.iloc[-1])
    expected_latest_start = now.floor("15min") - pd.Timedelta(minutes=15)
    delta_hours = (latest - expected_latest_start).total_seconds() / 3600.0
    offset_hours = int(round(delta_hours))
    residual_minutes = abs(delta_hours - offset_hours) * 60.0
    if offset_hours and residual_minutes <= 20.0:
        return timestamps - pd.Timedelta(hours=offset_hours)
    return timestamps


def save_mt5_m15_candles(candles: pd.DataFrame) -> Path:
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{AUDJPY.symbol}_M15_mt5_live.parquet"
    candles.to_parquet(path, index=False)
    return path
