import pandas as pd
import pytest

from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision, STEP
from fxai.research.wait_review import review_wait, summarize
from test_trader_replay import candles


def wait(data, i=550, h=8):
    return {"action": "WAIT", "origin_index": i, "known_at": (data.iloc[i]["timestamp"]+STEP).isoformat(),
            "origin_mid": float(data.iloc[i]["close_mid"]), "observed_context": {},
            "reason": "Synthetic", "forecast": {"horizon_bars": h}}


def test_wait_maturity_and_prefix_invariance():
    data = candles()
    cfg = ReplayConfig()
    d = wait(data)
    assert review_wait(data, d, cfg, 557) is None
    assert review_wait(data.iloc[:558], d, cfg, 558) is None
    r = review_wait(data, d, cfg, 558)
    assert r == review_wait(data.iloc[:559], d, cfg, 558)
    assert r["known_at"] == (data.iloc[558]["timestamp"]+STEP).isoformat()
    assert r["buy"]["entry_index"] == r["sell"]["entry_index"] == 551
    assert r["buy"]["exit_index"] == 558
    assert r["buy"]["pnl_pips"] > 0
    assert r["sell"]["pnl_pips"] < 0
    assert summarize([d], [r])["buy_positive"] == 1


@pytest.mark.parametrize("action,side", [("BUY", "buy"), ("SELL", "sell")])
def test_shadow_matches_unmanaged_replay(action, side):
    data = candles()
    cfg = ReplayConfig(start_index=550, bars=9, max_calls=20, forecast_horizon=8)
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "HOLD" if p["position"] else action
        raw["risk_pips"] = cfg.max_risk_pips
        return raw
    actual = replay(data, decide, cfg)["trades"][0]
    shadow = review_wait(data, wait(data), cfg, 558)[side]
    assert shadow["entry_price"] == pytest.approx(actual["entry_price"])
    assert shadow["exit_price"] == pytest.approx(actual["exit_price"])
    assert shadow["pnl_yen"] == pytest.approx(actual["pnl_yen"])


def test_first_stop_not_resurrected_and_adverse_open():
    data = candles()
    cfg = ReplayConfig()
    d = wait(data)
    baseline = review_wait(data, d, cfg, 558)["buy"]
    stop = baseline["initial_stop"]
    data.loc[552, "open_bid"] = stop-.05
    data.loc[552, "low_bid"] = stop-.06
    r = review_wait(data, d, cfg, 558)["buy"]
    assert r["exit_index"] == 552
    assert r["exit_reason"] == "hard_stop"
    assert r["pnl_pips"] == pytest.approx(-20)
    assert r["terminal_without_stop_pips"] > 0


def test_gap_and_spread_rejections():
    data = candles()
    cfg = ReplayConfig()
    d = wait(data)
    data.loc[555:, "timestamp"] += pd.Timedelta(minutes=15)
    assert review_wait(data, d, cfg, 558)["status"] == "gap"
    data = candles()
    data.loc[551, "open_ask"] += .05
    r = review_wait(data, d, cfg, 558)
    assert r["status"] == "entry_rejected"
    assert summarize([d], [r])["entry_rejected"] == 1
    assert summarize([d], [])["pending"] == 1


def test_wait_learning_recall_is_delayed_and_execution_unchanged():
    data = candles()
    packets = []
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        return raw
    def capture(p):
        packets.append(p)
        return decide(p)
    settings = dict(start_index=550, bars=25, max_calls=10, forecast_horizon=8)
    cfg = ReplayConfig(**settings, wait_learning=True)
    result = replay(data, capture, cfg)
    base = replay(data, decide, ReplayConfig(**settings))
    assert result["metrics"] == base["metrics"]
    assert result["trades"] == base["trades"] == []
    assert base["wait_summary"] is None
    assert result["wait_summary"]["waits"] == 6
    assert result["wait_summary"]["completed"] == 5
    assert result["wait_summary"]["pending"] == 1
    assert not packets[0]["wait_learning"]["newly_available"]
    assert not packets[1]["wait_learning"]["newly_available"]
    assert packets[2]["wait_learning"]["newly_available"][0]["origin_index"] == 550
    assert packets[2]["wait_learning"]["newly_available"][0]["known_at"] == packets[2]["known_at"]
    assert any(p["wait_learning"]["related"] for p in packets)
    for p in packets:
        memory = p["wait_learning"]
        assert len(memory["newly_available"]) <= 3 and len(memory["related"]) <= 3
        ids = [r["origin_index"] for r in memory["newly_available"] + memory["related"]]
        assert len(ids) == len(set(ids))
        for r in memory["newly_available"] + memory["related"]:
            assert pd.Timestamp(r["known_at"]) <= pd.Timestamp(p["known_at"])
    decisions = [d for d in result["journal"] if d["event"] == "decision"]
    expected = [r for d in decisions if (r := review_wait(data, d, cfg, 574)) is not None]
    assert result["wait_reviews"] == expected


def test_wait_packet_filters_future_and_does_not_rank_by_profit():
    from fxai.research.wait_review import learning_packet
    data = candles()
    cfg = ReplayConfig()
    ctx = {"market_regime": "mixed", "market_phase": "uncertain", "regime_volatility": "normal"}
    reviews = []
    for i in (550, 554, 558, 562, 566):
        d = wait(data, i)
        d["observed_context"] = ctx
        reviews.append(review_wait(data, d, cfg, 574))
    now = reviews[3]["known_at"]
    previous = reviews[2]["known_at"]
    packet = learning_packet(reviews, ctx, now, previous)
    assert [r["origin_index"] for r in packet["newly_available"]] == [562]
    assert [r["origin_index"] for r in packet["related"]] == [558, 554, 550]
    assert packet == learning_packet(reviews[:4], ctx, now, previous)


def test_wait_packet_rejection_is_not_a_trade():
    from fxai.research.wait_review import learning_packet
    data = candles()
    cfg = ReplayConfig()
    data.loc[551, "open_ask"] += .05
    r = review_wait(data, wait(data), cfg, 558)
    packet = learning_packet([r], {}, r["known_at"])
    assert packet["newly_available"][0]["status"] == "entry_rejected"
    assert "buy" not in packet["newly_available"][0]
    assert not packet["related"]
