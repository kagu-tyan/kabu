"""Read-only MT5 candle observations on the already verified connection."""
from datetime import datetime, timedelta, timezone

import MetaTrader5 as mt5


def load_market_observations(broker, *, now=None, m1_count=5000):
    """Return completed M1 BID candles and the forming M15 BID candle.

    MT5 bar spread is a recorded bar value, not historical tick-level ASK
    OHLC. Never present estimates as executable historical prices.
    """
    _, info, _, _ = broker.snapshot()
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("UTC-aware clock required")
    offset = timedelta(seconds=broker.offset)

    def convert(row, minutes):
        start = datetime.fromtimestamp(int(row["time"]), timezone.utc) - offset
        end = start + timedelta(minutes=minutes)
        return {"start": start.isoformat(), "end": end.isoformat(),
                "open_bid": float(row["open"]), "high_bid": float(row["high"]),
                "low_bid": float(row["low"]), "close_bid": float(row["close"]),
                "recorded_spread_pips": float(row["spread"])*float(info.point)/0.01,
                "tick_volume": int(row["tick_volume"]), "complete": end <= now}

    rates = mt5.copy_rates_from_pos(broker.symbol, mt5.TIMEFRAME_M1, 0, m1_count)
    forming = mt5.copy_rates_from_pos(broker.symbol, mt5.TIMEFRAME_M15, 0, 1)
    if rates is None or len(rates) == 0 or forming is None or len(forming) != 1:
        raise RuntimeError("M1/M15 observations unavailable")
    m1 = sorted((convert(row, 1) for row in rates), key=lambda row: row["start"])
    completed = [row for row in m1 if row["complete"]]
    partial = convert(forming[0], 15)
    if not completed or now-datetime.fromisoformat(completed[-1]["end"]) > timedelta(minutes=3):
        raise RuntimeError("Stale M1 history or incorrect broker time offset")
    if partial["complete"] or datetime.fromisoformat(partial["start"]) > now:
        raise RuntimeError("Forming M15 timestamp does not match live clock")
    return completed, partial
