import json
import numpy as np
import pandas as pd
import pytest
from fxai.research.landmark_study import first_landmarks,outcome_labels,catalog,evaluate,validate,frames,STRIDE


def test_first_landmark_is_observed_not_best_future_move():
    a,l,s = first_landmarks([90,90.05,90.11,89.80,89.70,89.60])
    assert (a[0],l[0],s[0])==(0,2,1)
    assert (a[1],l[1],s[1])==(1,3,-1)
    assert len(first_landmarks([90,90.01])[0])==0


def test_outcomes_competing_close_and_intrabar_ambiguity():
    x = outcome_labels([[11,15],[11,15],[5,6]], [[-11,-12],[-12,-15],[-4,-5]],
                       [[10,-12],[-12,11],[1,2]],[11,11,11])
    assert x["extend_before_origin"].tolist()==[True,False,False]
    assert x["origin_before_extend"].tolist()==[False,True,False]
    assert x["unresolved_close"].tolist()==[False,False,True]
    assert x["same_bar_both_10"].tolist()==[True,True,False]
    assert x["giveback_10"].tolist()==[True,False,False]


def test_support_only_catalog_and_matched_evaluation():
    rows=[]
    for period,year in (("earlier",2023),("later",2024)):
        for month in range(1,5):
            for i in range(12):
                rows.append({"period":period,"month":f"{year}-{month:02}","market_regime":"up",
                             "regime_volatility":"normal","direction":"up","alignment":"aligned","primary":True,
                             "signed_momentum":3 if i<6 else 0,"signed_acceleration":0,"momentum_delta":0,
                             "signed_rsi_change":0,"signed_body_balance":0,"adverse_wick_ratio":0,
                             "elapsed_bars":3,"arrival_pips":11})
    f=pd.DataFrame(rows)
    positive=f["signed_momentum"].gt(2).to_numpy()
    close=np.where(positive,11,0)[:,None]
    labels=outcome_labels(close,close,close,np.full(len(f),11))
    fs={4:(f,labels)}
    offered=catalog(fs)
    assert offered==catalog({4:(f,None)})
    h={"scope":"all","condition":"momentum_aligned","horizon_bars":4,"expected_difference":"higher","rationale":"test"}
    h,_=validate({"hypothesis":h,"review":None},offered,"extend_before_origin",None)
    r=evaluate(fs,h,"extend_before_origin")
    assert r["primary"]["earlier"]["matched_event_n"]==24
    assert r["primary"]["earlier"]["matched"]["difference"]["extend_before_origin"]==1
    assert r["evidence"]["status"]=="exploratory_consistent_sign"
    json.dumps(r,allow_nan=False)
    with pytest.raises(ValueError):
        validate({"hypothesis":{**h,"condition":"unknown"},"review":None},offered,"extend_before_origin",None)


def test_frames_features_are_causal_and_horizons_separate():
    n=900
    rng=np.random.default_rng(41)
    c=90+np.cumsum(rng.normal(0,.05,n))
    data=pd.DataFrame({"timestamp":pd.date_range("2023-01-01",periods=n,freq="15min",tz="UTC")})
    for side,offset in (("mid",0),("bid",-.002),("ask",.002)):
        for k,v in (("open",c),("close",c),("high",c+.01),("low",c-.01)):
            data[f"{k}_{side}"]=v+offset
    full=frames(data)
    prefix=frames(data.iloc[:800])
    for h,(f,y) in prefix.items():
        assert len(f)>0
        a,b=full[h]
        keep=a["anchor_index"].isin(f["anchor_index"])
        pd.testing.assert_frame_equal(f,a.loc[keep].reset_index(drop=True))
        pd.testing.assert_frame_equal(y,b.loc[keep].reset_index(drop=True))
        assert (f["landmark_index"]-f["anchor_index"]).between(1,4).all()
        assert (f.loc[f["primary"],"anchor_index"]%STRIDE==0).all()
        assert (f["outcome_known_at"]>f["known_at"]).all()
