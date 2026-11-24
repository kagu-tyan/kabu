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


def test_feedback_reviews_new_results_and_never_future():
    packets = []
    def decide(p):
        packets.append(p)
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        raw["forecast"]["horizon_bars"] = 8
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=25,max_calls=6))
    assert not result["stopped"]
    assert len(packets) >= 3
    assert packets[0]["forecast_feedback"]["required_review"] is None
    assert packets[0]["context_change"] is None
    assert packets[1]["forecast_feedback"]["required_review"] is None
    assert packets[1]["forecast_feedback"]["pending_progress"][0]["elapsed_bars"] == 4
    assert packets[2]["forecast_feedback"]["required_review"]["forecast_index"] == 550
    assert packets[2]["forecast_feedback"]["recent_bias_by_horizon"][0]["n"] == 1
    for p in packets:
        for f in p["forecast_feedback"]["latest_resolved"]:
            assert pd.Timestamp(f["resolved_at"]) <= pd.Timestamp(p["known_at"])
            assert f["actual_minus_predicted_pips"] == pytest.approx(f["actual_pips"]-f["predicted_pips"], abs=.0002)
        for f in p["forecast_feedback"]["pending_progress"]:
            assert f["elapsed_bars"] < f["horizon_bars"]
    decisions = [e for e in result["journal"] if e["event"] == "decision"]
    assert decisions[2]["forecast_review"]["forecast_index"] == 550
    assert decisions[2]["forecast_review_source"] == "program"
    assert decisions[2]["forecast_feedback"]["required_review"] is not None


def test_feedback_facts_owned_by_program_not_model():
    from fxai.research.trader_replay import validate_forecast_review
    raw = {"forecast_review": {"forecast_index": 1}, "learning_update": "test"}
    result = validate_forecast_review(raw, {"required_review": None})
    assert result["forecast_review"] is None
    assert result["forecast_review_source"] == "program"
    feedback = {"required_review": {"forecast_index": 550, "predicted_pips": 0.0, "actual_pips": -6.6}}
    for raw in ({"learning_update": "test"},
                {"forecast_review": {"forecast_index": 1, "actual_pips": 6.6}, "learning_update": "test"}):
        result = validate_forecast_review(raw, feedback)
        assert result["forecast_review"] == feedback["required_review"]
        assert result["forecast_review_source"] == "program"
        assert result["learning_update"] == "test"


def test_missing_empty_review_is_safe_but_learning_update_required():
    from fxai.research.trader_replay import validate_forecast_review
    assert validate_forecast_review({"learning_update": "initial evidence"}, {"required_review": None})["forecast_review"] is None
    with pytest.raises(ValueError, match="learning_update"):
        validate_forecast_review({}, {"required_review": None})


def test_validation_error_diagnostic_without_raw_model_text():
    def decide(p):
        raw = smoke_decision(p)
        del raw["learning_update"]
        raw["untrusted_secret"] = "DO_NOT_LOG"
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=5,max_calls=2))
    error = next(e for e in result["journal"] if e["event"] == "decision_error")
    assert result["stopped"]
    assert error["stage"] == "forecast_review_validation"
    assert "learning_update" in error["validation_message"]
    assert "learning_update" not in error["present_fields"]
    assert "DO_NOT_LOG" not in str(error)
    def fail(p):
        raise ValueError("DO_NOT_LOG")
    result = replay(candles(), fail, ReplayConfig(start_index=550,bars=5,max_calls=2))
    error = next(e for e in result["journal"] if e["event"] == "decision_error")
    assert error["stage"] == "model_request"
    assert "DO_NOT_LOG" not in str(error)


def test_forecast_benchmarks_same_horizon_and_causal():
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        return raw
    cfg = ReplayConfig(start_index=550,bars=25,max_calls=5,forecast_horizon=8)
    data = candles()
    result = replay(data, decide, cfg)
    assert not result["stopped"]
    scored = [f for f in result["forecasts"] if f["status"] == "scored"]
    assert scored and all(f["forecast"]["horizon_bars"] == 8 for f in scored)
    assert result["forecast_comparison"]["by_horizon"]["8"]["n"] == len(scored)
    assert result["forecast_comparison"]["by_horizon"]["4"]["n"] == 0
    assert result["forecast_comparison"]["overall"]["uniform_zero"]["mean_brier"] == pytest.approx(2/3)
    assert all(f["benchmark_scores"]["uniform_zero"]["absolute_error_pips"] == abs(f["actual_pips"]) for f in scored)
    short = replay(data, decide, ReplayConfig(start_index=550,bars=2,max_calls=1,forecast_horizon=8))
    assert result["forecasts"][0]["benchmarks"] == short["forecasts"][0]["benchmarks"]


def test_fixed_horizon_rejects_wrong_horizon_without_relabeling():
    def decide(p):
        raw = smoke_decision(p)
        raw["forecast"]["horizon_bars"] = 4
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=10,max_calls=2,forecast_horizon=8))
    assert result["stopped"] and not result["forecasts"]
    error = next(e for e in result["journal"] if e["event"] == "decision_error")
    assert "fixed horizon" in error["validation_message"]


def test_ready_mixed_context_is_observed(monkeypatch):
    import fxai.research.trader_replay as trader
    def mixed_context(data):
        ctx = build_market_context(data)
        ctx.loc[550:, "market_regime"] = "mixed"
        ctx.loc[550:, "market_phase"] = "uncertain"
        return ctx
    monkeypatch.setattr(trader, "build_market_context", mixed_context)
    packets = []
    def decide(p):
        packets.append(p)
        raw = smoke_decision(p)
        raw["action"] = "WAIT"
        return raw
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=13,max_calls=5))
    assert len(packets) == result["calls"] == 3
    assert all(p["context_ready"] and p["context"]["market_phase"] == "uncertain" for p in packets)
    assert result["decision_gate"]["ready_by_regime"] == {"mixed": 3}
    assert result["decision_gate"]["ready_by_phase"] == {"uncertain": 3}
    assert result["decision_gate"]["context_not_ready"] == 0


def test_missing_context_still_skips_and_reports(monkeypatch):
    import fxai.research.trader_replay as trader
    def unavailable_context(data):
        ctx = build_market_context(data)
        ctx.loc[550:, "context_ready"] = False
        return ctx
    monkeypatch.setattr(trader, "build_market_context", unavailable_context)
    def decide(p):
        pytest.fail("Missing data must not call the trader while flat")
    result = replay(candles(), decide, ReplayConfig(start_index=550,bars=13,max_calls=5))
    assert result["calls"] == 0
    assert result["decision_gate"]["flat_scheduled"] == 3
    assert result["decision_gate"]["context_not_ready"] == 3
    assert result["decision_gate"]["ready_by_phase"] == {}


def test_self_review_causal_and_retrieved_after_exit():
    from fxai.research.trader_replay import REFLECTION_FIELDS
    packets, evidence = [], []
    def decide(p):
        packets.append(p)
        raw = smoke_decision(p)
        raw["action"] = "EXIT" if p["position"] else ("BUY" if len(packets) == 1 else "WAIT")
        return raw
    def reflect(p):
        evidence.append(p)
        return {k: "provisional test lesson" for k in REFLECTION_FIELDS}
    cfg = ReplayConfig(start_index=550,bars=17,max_calls=8,max_reflection_calls=1)
    result = replay(candles(), decide, cfg, reflect=reflect)
    assert len(result["trades"]) == 1
    assert result["reflection_calls"] == result["completed_self_reviews"] == 1
    assert len(evidence) == 1
    trade = result["trades"][0]
    assert trade["exit_reason"] == "review_exit"
    assert evidence[0]["trade"]["exit_index"] == trade["exit_index"]
    assert evidence[0]["trade"]["exit_price"] == trade["exit_price"]
    assert evidence[0]["trade"]["stop_history"][0]["source"] == "initial"
    assert all(pd.Timestamp(f["known_at"]) <= pd.Timestamp(evidence[0]["prior_observation_cutoff"])
               for f in evidence[0]["resolved_forecasts"])
    assert not packets[0]["recent_self_reviews"]
    assert any(p["recent_self_reviews"] for p in packets)
    for p in packets:
        assert all(pd.Timestamp(r["known_at"]) <= pd.Timestamp(p["known_at"]) for r in p["recent_self_reviews"])
    assert trade["self_review"]["status"] == "unverified_hypothesis"
    assert any(e["event"] == "self_review" for e in result["journal"])


def test_self_review_error_does_not_change_execution_and_budget_is_bounded():
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "EXIT" if p["position"] else "BUY"
        return raw
    def reflect(p):
        raise RuntimeError("DO_NOT_LOG")
    cfg = ReplayConfig(start_index=550,bars=25,max_calls=10,max_reflection_calls=1)
    result = replay(candles(), decide, cfg, reflect=reflect)
    baseline = replay(candles(), decide, ReplayConfig(start_index=550,bars=25,max_calls=10))
    assert result["metrics"] == baseline["metrics"]
    assert len(result["trades"]) >= 2
    assert result["reflection_calls"] == 1 and result["completed_self_reviews"] == 0
    assert result["trades"][0]["self_review_status"] == "error"
    assert result["trades"][1]["self_review_status"] == "budget_exhausted"
    assert "DO_NOT_LOG" not in str(result)
    assert not result["stopped"]


def test_self_review_schema_requires_all_fields():
    from fxai.research.trader_replay import REFLECTION_FIELDS, validate_self_review
    raw = {k: "test" for k in REFLECTION_FIELDS}
    raw["untrusted"] = "ignored"
    assert set(validate_self_review(raw)) == set(REFLECTION_FIELDS)
    del raw["lesson"]
    with pytest.raises(ValueError):
        validate_self_review(raw)
