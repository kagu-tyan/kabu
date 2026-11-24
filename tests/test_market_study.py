import numpy as np
import pandas as pd
import pytest

from fxai.research.market_study import compare, observations, study, HORIZONS


def sample(n=900):
    x = np.arange(n)
    c = 90 + .07*np.sin(x/11) + .04*np.sin(x/3)
    d = pd.DataFrame({"timestamp": pd.date_range("2023-12-25", periods=n, freq="15min", tz="UTC")})
    for side, offset in (("mid", 0), ("bid", -.002), ("ask", .002)):
        d[f"open_{side}"] = c-.001+offset
        d[f"close_{side}"] = c+offset
        d[f"high_{side}"] = c+.005+offset
        d[f"low_{side}"] = c-.005+offset
    return d


def test_observations_mature_and_match_prefix():
    d = sample()
    for h in HORIZONS:
        full = observations(d, h)
        prefix = observations(d.iloc[:800], h)
        assert not full.empty
        assert (full["origin_index"].diff().dropna() >= h+1).all()
        assert ((full["outcome_known_at"]-full["known_at"]) == pd.Timedelta(minutes=15*h)).all()
        split = pd.Timestamp("2024-01-01", tz="UTC")
        assert ((full["known_at"] < split) == (full["outcome_known_at"] < split)).all()
        pd.testing.assert_frame_equal(prefix, full.loc[full["origin_index"]+h < 800].reset_index(drop=True))
        for row in full.itertuples():
            expected = (d.iloc[row.origin_index+h]["close_mid"]-d.iloc[row.origin_index]["close_mid"])/.01
            assert row.return_pips == pytest.approx(expected)


def test_matching_uses_disjoint_controls_and_event_weights():
    rows = []
    for month, event, returns in [("2023-01", True, [-10,-10]), ("2023-01", False, [10]),
                                  ("2023-02", True, [10]), ("2023-02", False, [-10,-10,-10]),
                                  ("2023-03", True, [-20])]:
        for r in returns:
            rows.append(dict(month=month, market_regime="range", regime_volatility="normal", session=0,
                             parent=True, event=event, return_pips=r, down=r<=-5, up=r>=5, flat=False,
                             down_excursion_pips=max(0,-r), up_excursion_pips=max(0,r), short_proxy_pips=-r-.4))
    result = compare(pd.DataFrame(rows), "parent", "event")
    assert result["event"]["n"] == 4
    assert result["matched_event_n"] == 3
    assert result["matched_control_n"] == 4
    assert result["unmatched_event_n"] == 1
    assert result["matched"]["difference"]["down"] == pytest.approx(1/3)
    assert result["matched"]["difference"]["return_pips"] == pytest.approx(-20/3)
    assert result["support"] == "limited"


def test_study_serializes_even_without_matches():
    import json
    result = study(sample())
    assert len(result["results"]) == 9
    json.dumps(result, allow_nan=False)


def test_all_anchors_contains_primary_and_distributions():
    d = sample()
    for h in HORIZONS:
        all_rows = observations(d, h, all_anchors=True)
        primary = observations(d, h)
        assert len(all_rows) >= len(primary)
        pd.testing.assert_frame_equal(primary, all_rows.loc[all_rows["origin_index"] % (h+1) == 0].reset_index(drop=True))
    from fxai.research.market_study import summarize
    summary = summarize(observations(d, 4, all_anchors=True))
    q = summary["distribution"]["return_pips"]
    assert q["0.1"] <= q["0.5"] <= q["0.9"]
    assert summary["distribution"]["up_excursion_pips"]["0.1"] >= 0


def test_memory_snapshot_ignores_future_and_requires_support():
    from fxai.research.market_study import build_memory
    d = sample()
    original = build_memory(d, 800)
    changed = d.copy()
    for col in changed.columns:
        if col != "timestamp":
            changed.loc[800:, col] += 1.0
    assert original == build_memory(changed, 800)
    assert original["known_at"] == (d.iloc[799]["timestamp"]+pd.Timedelta(minutes=15)).isoformat()
    assert not original["records"]  # less than four months of support
    assert len(original["cautions"]) == 9
    assert all(r["status"] == "inconclusive" for r in original["cautions"])


def test_memory_recall_only_applicable_and_no_future():
    from fxai.research.market_study import recall_memory
    known = "2024-06-01T00:00:00+00:00"
    snapshot = {"known_at": known, "records": [
        {"hypothesis": h, "known_at": known} for h in ("break_low", "strong_momentum", "shallow_rebound")]}
    ctx = {"market_regime": "mixed", "regime_volatility": "normal", "momentum_4": -2.1, "rebound_atr": 0.6}
    result = recall_memory(snapshot, ctx, break_low=True, continuous_lookback=True, known_at=known)
    assert [r["hypothesis"] for r in result] == ["break_low", "strong_momentum"]
    assert not recall_memory(snapshot, ctx, break_low=False, continuous_lookback=True, known_at=known)
    assert not recall_memory(snapshot, ctx, break_low=True, continuous_lookback=False, known_at=known)
    with pytest.raises(ValueError, match="Future"):
        recall_memory(snapshot, ctx, break_low=True, continuous_lookback=True, known_at="2024-05-01T00:00:00+00:00")


def test_evidence_screen_rejects_reversal_and_low_support():
    from copy import deepcopy
    from fxai.research.market_study import evidence_status
    p = {"matched_event_n": 40, "matched_control_n": 30, "event": {"n": 50},
         "matched": {"difference": {"down": .1, "return_pips": -2}},
         "monthly": [{"down_frequency_difference": .1, "return_difference_pips": -2} for _ in range(5)]}
    primary = {"earlier": deepcopy(p), "later": deepcopy(p)}
    sensitivity = deepcopy(primary)
    assert evidence_status(primary, sensitivity)["status"] == "provisional_replicated_association"
    sensitivity["later"]["matched"]["difference"]["return_pips"] = 1
    assert evidence_status(primary, sensitivity)["status"] == "not_promoted"
    primary["later"]["matched_event_n"] = 5
    assert any("insufficient_support" in x for x in evidence_status(primary, sensitivity)["reasons"])


def test_replay_memory_opt_in_uses_frozen_cutoff():
    from fxai.research.trader_replay import replay, ReplayConfig, smoke_decision
    packets = []
    def decide(packet):
        packets.append(packet)
        raw = smoke_decision(packet)
        raw["action"] = "WAIT"
        return raw
    d = sample()
    result = replay(d, decide, ReplayConfig(start_index=800, bars=12, max_calls=3, study_memory=True))
    assert result["market_study_snapshot"]["cutoff_index_exclusive"] == 800
    assert result["market_study_snapshot"]["records"] == []
    assert packets and all("market_study_memory" in p for p in packets)
    assert all(r["status"] == "inconclusive" for p in packets for r in p["market_study_memory"])
