import pandas as pd
import numpy as np
import pytest
from fxai.research.frozen_research_memory import POLICY,recall,landmark_state,hit
from fxai.research.trader_replay import STEP


def fixture():
    c=np.full(110,90.)
    c[101:105]=[90.05,90.11,90.14,90.18]
    data=pd.DataFrame({"timestamp":pd.date_range("2025-01-02",periods=len(c),freq="15min",tz="UTC"),"close_mid":c})
    ctx=pd.DataFrame({"context_ready":True,"market_regime":"up","regime_volatility":"normal","momentum_4":3.,
                      "momentum_change_4":1.,"rsi_change":6.,"body_balance":.8,"upper_wick_ratio":.2,
                      "lower_wick_ratio":.2,"break_high":True},index=data.index)
    pos={"side":1,"original_decision":{"origin_index":100}}
    return data,ctx,pos


def test_landmark_only_at_first_close_and_no_future_dependence():
    data,ctx,pos=fixture()
    assert landmark_state(data,ctx,101,pos) is None
    state=landmark_state(data,ctx,102,pos)
    assert state["direction"]=="up" and state["elapsed_bars"]==2
    assert state["arrival_pips"]==pytest.approx(11)
    assert landmark_state(data,ctx,103,pos) is None
    data.loc[103:,"close_mid"]=70
    assert landmark_state(data,ctx,102,pos)==state
    data.loc[102:,"timestamp"]+=STEP
    assert landmark_state(data,ctx,102,pos) is None


def test_recall_includes_negative_evidence_and_rejects_future_snapshot():
    data,ctx,pos=fixture()
    snapshot={"policy":POLICY,"known_at":"2025-01-01T00:00:00+00:00","records":[
        {"family":"endpoint","fingerprint":"a","hypothesis":{"scope":"uptrend","base":"any","conditions":["strong_up"],"horizon_bars":4},"status":"not_replicated"},
        {"family":"endpoint","fingerprint":"b","hypothesis":{"scope":"downtrend","base":"any","conditions":["strong_down"],"horizon_bars":4}},
        {"family":"landmark","fingerprint":"c","hypothesis":{"scope":"all","condition":"fast_arrival","horizon_bars":4},"evidence":{"status":"exploratory_consistent_sign"}},
        {"family":"landmark","fingerprint":"d","hypothesis":{"scope":"all","condition":"large_overshoot","horizon_bars":4}}]}
    r=recall(snapshot,data,ctx,102,pos,4)
    assert [x["fingerprint"] for x in r["endpoint"]]==["a"]
    assert [x["fingerprint"] for x in r["landmark"]]==["c"]
    assert r["observed_landmark"]["relative_to_position"]=="favorable"
    assert not recall(snapshot,data,ctx,102,None,4)["landmark"]
    assert not recall(snapshot,data,ctx,103,pos,4)["landmark"]
    snapshot["known_at"]="2026-01-01T00:00:00+00:00"
    with pytest.raises(ValueError,match="not available"):
        recall(snapshot,data,ctx,102,pos,4)


def test_hit_rejects_missing_numeric_values():
    assert not hit({"x":np.nan},("x","ge",2))
    assert not hit({},("x","eq",True))
    assert hit({"x":2},("x","ge",2))
