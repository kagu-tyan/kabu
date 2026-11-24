import numpy as np
import pandas as pd
import pytest

from fxai.research.trader_replay import Experience, ReplayConfig, replay, smoke_decision, validate_decision
from fxai.research.market_context import build_market_context


def candles(n=650):
    x = np.arange(n)
    close = 90 + .009*x + .02*np.sin(x/3)
    data = pd.DataFrame({"timestamp": pd.date_range("2023-01-02", periods=n, freq="15min", tz="UTC")})
    for side, delta in (("mid",0),("bid",-.002),("ask",.002)):
        data[f"open_{side}"] = close-.003+delta
        data[f"close_{side}"] = close+delta
        data[f"high_{side}"] = close+.007+delta
        data[f"low_{side}"] = close-.01+delta
    return data


def test_memory_only_matured_and_prefix_invariant():
    data = candles()
    ctx = build_market_context(data)
    exp = Experience(data, ctx)
    exp.advance(570)
    from fxai.research.trader_replay import _context
    packet = exp.retrieve(_context(ctx.iloc[570]))
    prefix = data.iloc[:571]
    prefix_ctx = build_market_context(prefix)
    other = Experience(prefix, prefix_ctx)
    other.advance(570)
    assert packet == other.retrieve(_context(prefix_ctx.iloc[570]))
    assert sum(len(h["similar_cases"]) for h in packet) > 0
    known = data.iloc[570]["timestamp"] + pd.Timedelta(minutes=15)
    assert all(pd.Timestamp(r["known_at"]) <= known for h in packet for r in h["similar_cases"])


def test_original_thesis_preserved_and_forecasts_scored():
    packets = []
    def decide(p):
        packets.append(p)
        raw = smoke_decision(p)
        raw["action"] = "BUY" if not p["position"] else ("EXIT" if len(p["position"]["reviews"]) >= 2 else "HOLD")
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=25,max_calls=20))
    assert result["trades"]
    assert any(p["position"] and p["position"]["original_decision"]["plan"]["thesis"] == "Synthetic test" for p in packets)
    assert any(p["position"] and p["position"]["reviews"] for p in packets)
    assert result["metrics"]["scored_forecasts"] > 0
    for p in packets:
        assert all(pd.Timestamp(f["known_at"]) <= pd.Timestamp(p["known_at"]) for f in p["resolved_forecasts"])
    assert all(t["entry_index"] > 550 for t in result["trades"])


def test_hard_stop_and_gap_fill():
    data = candles()
    # Force a large intrabar drop after next-open fill.
    for side in ("mid","bid","ask"):
        data.loc[551,f"low_{side}"] -= 0.5
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "BUY" if not p["position"] else "HOLD"
        return raw
    result = replay(data, decide, ReplayConfig(start_index=550,bars=5,max_calls=2))
    assert result["trades"][0]["exit_reason"] == "hard_stop"
    assert result["trades"][0]["entry_index"] == 551
    assert result["trades"][0]["pnl_yen"] == pytest.approx(-80)


def test_invalid_action_and_call_budget():
    def decide(p):
        return {"action":"BUY", "forecast": {}}
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=5,max_calls=2))
    assert result["stopped"] and result["calls"] == 1 and not result["trades"]
    result = replay(candles(), smoke_decision, ReplayConfig(start_index=550,bars=5,max_calls=1))
    assert result["calls"] == 1 and not result["trades"]


def test_forecast_matures_even_after_call_limit():
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=8,max_calls=1))
    assert result["calls"] == 1
    assert result["forecasts"][0]["status"] == "scored"
    assert result["metrics"]["scored_forecasts"] == 1
