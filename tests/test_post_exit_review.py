import pandas as pd
import pytest

from fxai.research.post_exit_review import review_trade, maturity_index
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision
from test_trader_replay import candles


def one_trade():
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "EXIT" if p["position"] else ("BUY" if not p["recent_thoughts"] else "WAIT")
        return raw
    return decide


def test_delayed_recall_and_no_execution_change():
    packets = []
    decide = one_trade()
    def capture(p):
        packets.append(p)
        return decide(p)
    data = candles()
    cfg = ReplayConfig(start_index=550, bars=25, max_calls=10, forecast_horizon=8, post_exit_learning=True)
    result = replay(data, capture, cfg)
    base = replay(data, decide, ReplayConfig(start_index=550, bars=25, max_calls=10, forecast_horizon=8))
    assert result["metrics"] == base["metrics"]
    assert len(result["trades"]) == 1
    t = result["trades"][0]
    maturity = maturity_index(t)
    assert result["post_exit_summary"]["completed"] == 1
    assert review_trade(data, t, cfg, maturity-1) is None
    r = result["post_exit_reviews"][0]
    assert r["initial_stop_shadow"]["status"] == "simulated"
    assert r["known_at"] == (data.iloc[maturity]["timestamp"]+pd.Timedelta(minutes=15)).isoformat()
    assert r == review_trade(data.iloc[:maturity+1], t, cfg, maturity)
    assert any(p["post_exit_learning"]["newly_available"] for p in packets)
    for p in packets:
        for group in p["post_exit_learning"].values():
            assert all(pd.Timestamp(x["known_at"]) <= pd.Timestamp(p["known_at"]) for x in group)


def test_initial_stop_shadow_does_not_resurrect_stopped_trade():
    data = candles()
    cfg = ReplayConfig(start_index=550, bars=25, max_calls=10, forecast_horizon=8)
    t = replay(data, one_trade(), cfg)["trades"][0]
    i = t["entry_index"]
    data.loc[i, "low_bid"] = t["initial_stop"]-.01
    r = review_trade(data, t, cfg, maturity_index(t))
    assert r["initial_stop_shadow"]["exit_index"] == i
    assert r["initial_stop_shadow"]["exit_reason"] == "initial_stop"
    assert r["initial_stop_shadow"]["pnl_pips"] == pytest.approx(-8)


def test_gap_and_incomplete_window_are_not_completed():
    data = candles()
    cfg = ReplayConfig(start_index=550, bars=25, max_calls=10, forecast_horizon=8)
    t = replay(data, one_trade(), cfg)["trades"][0]
    maturity = maturity_index(t)
    assert review_trade(data.iloc[:maturity], t, cfg, maturity) is None
    data.loc[maturity:, "timestamp"] += pd.Timedelta(minutes=15)
    assert review_trade(data, t, cfg, maturity)["status"] == "gap"
