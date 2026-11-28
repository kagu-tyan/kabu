import numpy as np
import pandas as pd
import pytest
import json

from fxai.research.trader_replay import Experience, ReplayConfig, SYSTEM_PROMPT, _context, apply_evidence_probe, apply_parent_context_guard, location_playbook, replay, smoke_decision, validate_decision
from fxai.research.market_context import build_market_context
from fxai.research.trader_experience_bank import load_experience_bank, retrieve_experience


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


def test_market_context_includes_basic_dow_structure():
    ctx = build_market_context(candles())
    row = ctx.iloc[550]
    assert row["dow_high_sequence"] in {"higher_high", "lower_high", "equal_high", "unknown"}
    assert row["dow_low_sequence"] in {"higher_low", "lower_low", "equal_low", "unknown"}
    assert row["dow_trend"] in {"up_structure", "down_structure", "expanding_structure",
                                "compressing_structure", "unknown"}
    assert "dow_invalidation_level" in ctx.columns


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


def test_wait_while_holding_is_repaired_to_hold():
    raw = smoke_decision({"position": {"reviews": []}, "fixed_forecast_horizon": 4,
                          "risk_limits": {"max_risk_pips": 8}})
    raw["action"] = "WAIT"
    raw.pop("updated_expectation")
    result = validate_decision(raw, {"side": 1}, ReplayConfig())
    assert result["action"] == "HOLD"
    assert result["action_repair"]["from"] == "WAIT"
    assert result["updated_expectation"] == raw["reason"]


def test_flat_decision_requires_explicit_opportunity_review():
    raw = smoke_decision({"position": None, "context_ready": True,
                          "context": {"market_regime": "range"},
                          "fixed_forecast_horizon": 4,
                          "risk_limits": {"max_risk_pips": 8}})
    del raw["opportunity_review"]
    result = validate_decision(raw, None, ReplayConfig())
    assert result["opportunity_review_warnings"] == [{"field": "opportunity_review", "issue": "missing"}]
    assert result["opportunity_review"]["buy_case"] == "missing"


def test_opportunity_review_warns_future_hypothetical_without_stopping():
    raw = smoke_decision({"position": None, "context_ready": True,
                          "context": {"market_regime": "range"},
                          "fixed_forecast_horizon": 4,
                          "risk_limits": {"max_risk_pips": 8}})
    raw["opportunity_review"]["buy_case"] = "価格が下限に近づいた場合だけ買いを検討します"
    result = validate_decision(raw, None, ReplayConfig())
    assert result["opportunity_review_warnings"] == [{"field": "buy_case", "issue": "future_hypothetical"}]
    raw = smoke_decision({"position": None, "context_ready": True,
                          "context": {"market_regime": "range"},
                          "fixed_forecast_horizon": 4,
                          "risk_limits": {"max_risk_pips": 8}})
    raw["opportunity_review"]["buy_case"] = "価格が下限に接近して反発を待ちます"
    result = validate_decision(raw, None, ReplayConfig())
    assert result["opportunity_review_warnings"] == [{"field": "buy_case", "issue": "future_hypothetical"}]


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


def test_prompt_requires_location_specific_playbook():
    assert "market-location reasoning" in SYSTEM_PROMPT
    assert "trend-continuation BUY" in SYSTEM_PROMPT
    assert "lower-edge BUY" in SYSTEM_PROMPT
    assert "upper-edge SELL" in SYSTEM_PROMPT
    assert "Range is a trading context" in SYSTEM_PROMPT
    assert "range_location_96" in SYSTEM_PROMPT
    assert "Every market_read must name the current playbook candidate" in SYSTEM_PROMPT


def test_range_location_context_marks_edges_and_center():
    data = pd.DataFrame({"timestamp": pd.date_range("2023-01-02", periods=130, freq="15min", tz="UTC")})
    close = np.full(130, 100.0)
    close[110] = 99.2
    close[115] = 100.0
    close[120] = 100.8
    for side, delta in (("mid", 0), ("bid", -.002), ("ask", .002)):
        data[f"open_{side}"] = close + delta
        data[f"close_{side}"] = close + delta
        data[f"high_{side}"] = 101.0 + delta
        data[f"low_{side}"] = 99.0 + delta
    ctx = build_market_context(data)
    assert ctx.loc[110, "range_location_96"] == "lower_edge"
    assert ctx.loc[115, "range_location_96"] == "center"
    assert ctx.loc[120, "range_location_96"] == "upper_edge"


def test_location_playbook_uses_current_location():
    lower = location_playbook({"range_location_96": "lower_edge", "market_regime": "range", "market_phase": "range"})
    assert lower["primary_candidate"] == "range-edge BUY mean reversion"
    assert "SELL downside breakout" in lower["opposing_candidate"]
    center = location_playbook({"range_location_96": "center", "market_regime": "range", "market_phase": "range"})
    assert "center-chop WAIT" in center["primary_candidate"]
    assert "current bar" in SYSTEM_PROMPT


def test_persistent_experience_bank_recalls_similar_wait_shadow(tmp_path):
    record = {
        "journal": [{
            "event": "decision", "origin_index": 10, "known_at": "2023-01-01T00:00:00Z",
            "action": "WAIT", "market_read": "range lower edge", "reason": "test",
            "opportunity_review": {"buy_case": "now buy", "sell_case": "now sell", "wait_condition": "now wait"},
            "forecast": {"horizon_bars": 8, "up": .4, "flat": .3, "down": .3, "expected_move_pips": 1},
            "observed_context": {"market_regime": "range", "market_phase": "range",
                                 "regime_volatility": "normal", "range_location_96": "lower_edge",
                                 "momentum_4": 0, "momentum_16": 0, "momentum_change_4": 0,
                                 "body_balance": 0, "upper_wick_ratio": 0, "lower_wick_ratio": 0,
                                 "rsi_change": 0, "macd_hist_change": 0, "pullback_atr": 1,
                                 "rebound_atr": 1, "regime_volatility_ratio": 1,
                                 "regime_medium_direction_score": 0, "regime_long_direction_score": 0,
                                 "range_position_96": .1, "dist_range_high_atr": 5,
                                 "dist_range_low_atr": 1}
        }],
        "wait_reviews": [{
            "origin_index": 10, "status": "completed", "classification": "buy_positive",
            "actual_midpoint_pips": 5, "buy": {"pnl_pips": 4}, "sell": {"pnl_pips": -8}
        }],
        "trades": [],
    }
    (tmp_path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    memories = load_experience_bank(tmp_path)
    packet = retrieve_experience(memories, record["journal"][0]["observed_context"])
    assert packet["memory_count"] == 1
    assert packet["similar"][0]["outcome"]["classification"] == "buy_positive"
    assert packet["similar"][0]["context"]["range_location_96"] == "lower_edge"
    assert packet["outcome_evidence"]["wait_shadow"]["buy_positive"] == 1
    assert packet["outcome_evidence"]["wait_shadow"]["mean_buy_pips"] == 4


def test_experience_bank_prefers_outcome_memory_on_equal_distance():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "center"}
    memories = [
        {"memory_id": "no_outcome", "context": context, "action": "WAIT", "outcome": None},
        {"memory_id": "with_outcome", "context": context, "action": "WAIT",
         "outcome": {"type": "wait_shadow", "classification": "sell_positive"}},
    ]
    packet = retrieve_experience(memories, context)
    assert packet["similar"][0]["memory_id"] == "with_outcome"
    assert packet["outcome_evidence"]["n"] == 1
    assert packet["outcome_evidence"]["nearest"][0]["memory_id"] == "with_outcome"


def test_experience_bank_recommends_probe_from_nearest_wait_shadows():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "lower_edge"}
    memories = []
    for i, sell_pips in enumerate((6.0, 8.0, -2.0, 5.0)):
        memories.append({"memory_id": f"m{i}", "context": context, "action": "WAIT",
                         "outcome": {"type": "wait_shadow", "classification": "sell_positive",
                                     "buy_pnl_pips": -10.0, "sell_pnl_pips": sell_pips},
                         "outcome_label": "win_wait_sell" if sell_pips > 0 else "loss_wait"})
    packet = retrieve_experience(memories, context)
    assert packet["outcome_evidence"]["evidence_probe"]["side"] == "SELL"
    assert packet["outcome_evidence"]["evidence_probe"]["mean_pips"] == 4.25
    assert packet["winning_playbooks"]


def test_experience_bank_blocks_probe_when_similar_executions_keep_losing():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "upper_edge"}
    memories = [
        {"memory_id": f"wait{i}", "context": context, "action": "WAIT",
         "outcome": {"type": "wait_shadow", "buy_pnl_pips": -8.0, "sell_pnl_pips": 10.0},
         "outcome_label": "win_wait_sell"}
        for i in range(3)
    ]
    memories.extend([
        {"memory_id": f"exec{i}", "context": context, "action": "SELL",
         "outcome": {"type": "executed_trade", "side": "SELL", "exit_reason": "hard_stop",
                     "actual_exit_pips": -8.0, "original_horizon_signed_direction_pips": 18.0},
         "outcome_label": "direction_ok_timing_loss"}
        for i in range(3)
    ])
    packet = retrieve_experience(memories, context)
    probe = packet["outcome_evidence"]["evidence_probe"]
    assert probe["side"] is None
    assert "timing/stop" in probe["reason"]
    assert packet["loss_warnings"]
    avoid = packet["outcome_evidence"]["loss_avoidance"]["avoid_sides"]
    assert any(row["side"] == "SELL" for row in avoid)


def test_experience_bank_preserves_post_exit_direction_diagnostic(tmp_path):
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "lower_edge"}
    record = {
        "journal": [{"event": "decision", "origin_index": 1, "known_at": "x",
                     "action": "SELL", "observed_context": context,
                     "forecast": {"horizon_bars": 8}}],
        "trades": [{"original_decision": {"origin_index": 1}, "entry_index": 2,
                    "side": -1, "pnl_yen": -80, "exit_reason": "hard_stop"}],
        "post_exit_reviews": [{"entry_index": 2, "status": "completed",
                               "actual_exit_pips": -8,
                               "original_horizon_signed_direction_pips": 21.8,
                               "initial_stop_shadow": {"status": "simulated"}}],
    }
    (tmp_path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    packet = retrieve_experience(load_experience_bank(tmp_path), context)
    outcome = packet["similar"][0]["outcome"]
    assert outcome["original_horizon_signed_direction_pips"] == 21.8
    assert packet["outcome_evidence"]["executed_trade"]["original_horizon_direction_positive"] == 1


def test_replay_packet_includes_past_trader_experience():
    packets = []
    memory = {"memory_id": "test:1", "known_at": "x", "action": "WAIT",
              "context": {"market_regime": "up", "market_phase": "continuation",
                          "regime_volatility": "normal", "range_location_96": "center"},
              "outcome": {"type": "wait_shadow", "classification": "buy_positive"}}
    def decide(p):
        packets.append(p)
        return smoke_decision(p)
    replay(candles(), decide, ReplayConfig(start_index=550, bars=5, max_calls=1),
           experience_memories=[memory])
    assert packets[0]["past_trader_experience"]["memory_count"] == 1


def test_evidence_probe_trading_converts_wait_to_bounded_probe():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "context": {},
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "SELL",
                        "reason": "nearest similar side stats show positive expectancy",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["model_action"] == "WAIT"
    assert result["action"] == "SELL"
    assert result["plan"]["risk_pips"] == 8.0


def test_opportunity_gate_rejects_hard_stop_dominated_execution():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "upper_edge"}
    memories = [
        {"memory_id": f"wait{i}", "context": context, "action": "WAIT",
         "outcome": {"type": "wait_shadow", "buy_pnl_pips": -10.0, "sell_pnl_pips": 12.0},
         "outcome_label": "win_wait_sell"}
        for i in range(3)
    ]
    memories.extend([
        {"memory_id": f"exec_loss{i}", "context": context, "action": "SELL",
         "outcome": {"type": "executed_trade", "side": "SELL",
                     "actual_exit_pips": -8.0, "exit_reason": "hard_stop"},
         "outcome_label": "loss_executed"}
        for i in range(2)
    ])
    packet = retrieve_experience(memories, context)
    stats = packet["outcome_evidence"]["nearest_side_stats"]["SELL"]
    assert stats["executed_hard_stops"] == 2
    assert packet["outcome_evidence"]["opportunity_entry_gate"]["leading_side"] is None


def test_opportunity_gate_blocks_parent_range_non_edge_auto_entry():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "upper_half",
               "parent_trade_bias": "range_tactics"}
    memories = [
        {"memory_id": f"m{i}", "context": context, "action": "WAIT",
         "outcome": {"type": "wait_shadow", "buy_pnl_pips": -10.0, "sell_pnl_pips": 8.0},
         "outcome_label": "win_wait_sell"}
        for i in range(5)
    ]
    packet = retrieve_experience(memories, context)
    gate = packet["outcome_evidence"]["opportunity_entry_gate"]
    assert gate["leading_side"] is None
    assert gate["blocked_candidates"][0]["side"] == "SELL"


def test_evidence_probe_reentry_guard_blocks_same_failed_setup():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "SELL",
                        "reason": "nearest similar side stats show positive expectancy",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [{
            "side": "SELL",
            "same_setup": True,
            "exit_reason": "hard_stop",
            "realized_pips": -8.0,
            "entry_index": 551,
            "original_horizon_signed_direction_pips": 12.0,
        }],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["action"] == "WAIT"
    assert result["opportunity_probe_guard"]["blocked_side"] == "SELL"
    assert "better entry" in result["opportunity_probe_guard"]["reason"]


def test_evidence_probe_reentry_guard_blocks_repeated_side_losses():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "SELL",
                        "reason": "nearest similar side stats show positive expectancy",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [
            {"side": "SELL", "same_setup": False, "exit_reason": "hard_stop",
             "realized_pips": -8.0, "entry_index": 555},
            {"side": "SELL", "same_setup": False, "exit_reason": "hard_stop",
             "realized_pips": -8.0, "entry_index": 551},
        ],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["action"] == "WAIT"
    assert result["opportunity_probe_guard"]["blocked_side"] == "SELL"
    assert "lost twice" in result["opportunity_probe_guard"]["reason"]


def test_evidence_probe_uses_range_boundary_structural_risk():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "current_mid": 90.00,
        "spread_pips": 0.5,
        "context": {
            "parent_trade_bias": "range_tactics",
            "range_location_96": "upper_edge",
            "range_high_96": 90.05,
            "range_low_96": 89.50,
        },
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "SELL",
                        "reason": "clean upper-edge range fade",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["action"] == "SELL"
    assert result["plan"]["risk_pips"] == pytest.approx(6.5)


def test_evidence_probe_blocks_range_entry_when_structural_stop_too_wide():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "current_mid": 90.00,
        "spread_pips": 0.5,
        "context": {
            "parent_trade_bias": "range_tactics",
            "range_location_96": "upper_edge",
            "range_high_96": 90.30,
            "range_low_96": 89.50,
        },
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "SELL",
                        "reason": "clean upper-edge range fade",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["action"] == "WAIT"
    assert result["opportunity_probe_guard"]["blocked_side"] == "SELL"
    assert "structural stop" in result["opportunity_probe_guard"]["reason"]


def test_evidence_probe_blocks_trend_entry_when_swing_stop_too_wide():
    decision = {
        "action": "WAIT",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "current_mid": 90.00,
        "spread_pips": 0.5,
        "context": {
            "parent_trade_bias": "prefer_buy",
            "swing_low_16": 89.85,
            "swing_high_16": 90.20,
        },
        "past_trader_experience": {
            "outcome_evidence": {
                "opportunity_entry_gate": {
                    "leading_side": {
                        "side": "BUY",
                        "reason": "clean parent-trend continuation",
                    },
                },
                "evidence_probe": {},
            },
        },
        "recent_probe_outcomes": [],
    }
    result = apply_evidence_probe(decision, packet, ReplayConfig(evidence_probe_trading=True))
    assert result["action"] == "WAIT"
    assert result["opportunity_probe_guard"]["blocked_side"] == "BUY"
    assert "recent swing" in result["opportunity_probe_guard"]["reason"]


def test_parent_context_guard_blocks_range_middle_entry():
    decision = {
        "action": "SELL",
        "opportunity_review": {
            "buy_case": "Synthetic BUY case only",
            "sell_case": "Synthetic SELL case only",
            "wait_condition": "Synthetic WAIT condition only",
        },
    }
    packet = {
        "position": None,
        "context": {
            "parent_trade_bias": "range_tactics",
            "range_location_96": "upper_half",
            "dow_trend": "compressing_structure",
        },
    }
    result = apply_parent_context_guard(decision, packet)
    assert result["action"] == "WAIT"
    assert result["parent_context_guard"]["blocked_side"] == "SELL"


def test_experience_loss_guard_converts_loss_dominant_entry_to_wait():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "upper_edge"}
    memories = [
        {"memory_id": f"loss{i}", "context": context, "action": "SELL",
         "outcome": {"type": "executed_trade", "side": "SELL", "exit_reason": "hard_stop",
                     "actual_exit_pips": -8.0},
         "outcome_label": "loss_executed"}
        for i in range(3)
    ]
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "SELL"
        raw["thesis"] = "copy loss-dominant side"
        raw["invalidation"] = "test"
        raw["extension_condition"] = "test"
        raw["risk_pips"] = 8.0
        return raw
    result = replay(candles(), decide,
                    ReplayConfig(start_index=550, bars=5, max_calls=1,
                                 experience_loss_guard=True),
                    experience_memories=memories)
    decision = next(e for e in result["journal"] if e["event"] == "decision")
    assert decision["model_action"] == "SELL"
    assert decision["action"] == "WAIT"
    assert decision["experience_loss_guard"]["side"] == "SELL"


def test_winning_playbook_only_blocks_entry_without_nearby_win():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "upper_edge"}
    memories = [
        {"memory_id": "far_win", "context": {"market_regime": "down", "market_phase": "countertrend",
                                             "regime_volatility": "normal", "range_location_96": "lower_edge"},
         "action": "BUY", "outcome": {"type": "executed_trade", "side": "BUY", "actual_exit_pips": 12.0},
         "outcome_label": "win_executed"}
    ]
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "BUY"
        raw["thesis"] = "unsupported buy"
        raw["invalidation"] = "test"
        raw["extension_condition"] = "test"
        raw["risk_pips"] = 8.0
        return raw
    result = replay(candles(), decide,
                    ReplayConfig(start_index=550, bars=5, max_calls=1,
                                 winning_playbook_only=True),
                    experience_memories=memories)
    decision = next(e for e in result["journal"] if e["event"] == "decision")
    assert decision["model_action"] == "BUY"
    assert decision["action"] == "WAIT"
    assert decision["winning_playbook_gate"]["blocked_side"] == "BUY"


def test_winning_playbook_only_allows_nearby_win():
    context = _context(build_market_context(candles()).iloc[550])
    memories = [
        {"memory_id": "near_win", "context": context,
         "action": "BUY", "outcome": {"type": "executed_trade", "side": "BUY", "actual_exit_pips": 12.0},
         "outcome_label": "win_executed"}
    ]
    def decide(p):
        raw = smoke_decision(p)
        raw["action"] = "BUY"
        raw["thesis"] = "supported buy"
        raw["invalidation"] = "test"
        raw["extension_condition"] = "test"
        raw["risk_pips"] = 8.0
        return raw
    result = replay(candles(), decide,
                    ReplayConfig(start_index=550, bars=5, max_calls=1,
                                 winning_playbook_only=True),
                    experience_memories=memories)
    decision = next(e for e in result["journal"] if e["event"] == "decision")
    assert decision["action"] == "BUY"


def test_month_pattern_gate_blocks_loss_dominant_calendar_month():
    context = {"market_regime": "range", "market_phase": "range",
               "regime_volatility": "normal", "range_location_96": "center"}
    memories = [
        {"memory_id": f"jan_sell_loss{i}", "known_at": f"2025-01-0{i + 1}T00:00:00Z",
         "month_of_year": "01", "context": context, "action": "SELL",
         "outcome": {"type": "executed_trade", "side": "SELL",
                     "actual_exit_pips": -5.0, "exit_reason": "hard_stop"},
         "outcome_label": "loss_executed"}
        for i in range(8)
    ]
    packet = retrieve_experience(memories, context, known_at="2026-01-10T00:00:00Z")
    month_gate = packet["outcome_evidence"]["month_pattern_gate"]
    assert month_gate["month_of_year"] == "01"
    assert month_gate["avoid_sides"][0]["side"] == "SELL"
    avoid = packet["outcome_evidence"]["loss_avoidance"]["avoid_sides"]
    assert any(row["side"] == "SELL" and row.get("month_of_year") == "01" for row in avoid)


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
