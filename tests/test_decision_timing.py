import pandas as pd
from fxai.research.decision_timing import observe, choose_timing
from fxai.research.market_context import build_market_context
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision
from test_trader_replay import candles


def shock():
    data = candles()
    cols = [c for c in data if c != "timestamp"]
    data.loc[551:, cols] += .15
    return data


def test_observation_prefix_invariance_and_gap():
    data = shock()
    ctx = build_market_context(data)
    obs = observe(data, ctx, 551, 550)
    prefix = data.iloc[:552]
    assert obs == observe(prefix, build_market_context(prefix), 551, 550)
    assert "single_bar_shock" in obs["flags"]
    assert obs["prior_atr14_pips"] == observe(candles(), build_market_context(candles()), 551, 550)["prior_atr14_pips"]
    data.loc[551:, "timestamp"] += pd.Timedelta(minutes=15)
    obs = observe(data, build_market_context(data), 551, 550)
    assert not obs["flags"]
    assert obs["move_since_decision_pips"] is None


def test_timing_priority_quota_and_cap():
    obs = {"context_ready": True, "bars_since_decision": 1, "flags": ["single_bar_shock"]}
    def choose(calls=1, early=0, holding=False):
        return choose_timing(obs, holding=holding, flat_interval=4, calls=calls, max_calls=8, early_used=early)
    assert choose()["reason"] == "early_change"
    assert choose(early=2)["reason"] == "early_quota"
    assert choose(calls=7)["reason"] == "early_budget"
    assert choose(calls=8, holding=True)["reason"] == "budget_exhausted"
    assert choose(early=2, holding=True)["reason"] == "holding"
    obs["bars_since_decision"] = 4
    assert choose(early=2)["reason"] == "scheduled"


def test_replay_early_review_and_disabled_baseline():
    data = shock()
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        return raw
    settings = dict(start_index=550,bars=25,max_calls=8,forecast_horizon=8)
    a = replay(data, decide, ReplayConfig(**settings))
    b = replay(data, decide, ReplayConfig(**settings,dynamic_timing=True))
    aa = [e for e in a["journal"] if e["event"] == "decision"]
    bb = [e for e in b["journal"] if e["event"] == "decision"]
    assert [e["origin_index"] for e in aa] == [550,554,558,562,566,570]
    assert bb[0]["origin_index"] == 550
    assert bb[1]["origin_index"] == 551
    assert bb[1]["decision_timing"]["reason"] == "early_change"
    assert b["calls"] <= 8
    assert b["decision_gate"]["early_calls"] <= 2
    assert sum(b["decision_gate"]["timing_by_reason"].values()) == b["calls"]
    assert all("decision_timing" not in e for e in aa)
    assert all(e["decision_timing"]["known_at"] == e["known_at"] for e in bb)
    assert all(e["forecast"]["horizon_bars"] == 8 for e in bb)


def test_holding_review_keeps_priority():
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "HOLD" if p["position"] else ("BUY" if not p["recent_thoughts"] else "WAIT")
        return raw
    r = replay(candles(), decide, ReplayConfig(start_index=550,bars=12,max_calls=4,dynamic_timing=True))
    d = [e for e in r["journal"] if e["event"] == "decision"]
    assert [e["origin_index"] for e in d] == [550,551,552,553]
    assert [e["decision_timing"]["reason"] for e in d] == ["scheduled","holding","holding","holding"]
    assert r["calls"] == 4
    assert r["trades"]
