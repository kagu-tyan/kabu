import json
import numpy as np
import pandas as pd
import pytest
from fxai.research.market_path import path_labels, compare_paths, path_screen
from fxai.research.autonomous_market_study import validate_path_question


def test_barrier_order_ambiguity_and_close_milestones():
    high = np.array([[12,15,22,22],[2,13,15,15],[12,15,15,15],[3,4,5,6],[12,13,13,13]],float)
    low = np.array([[-2,0,10,0],[-12,-2,0,0],[-12,0,0,0],[-3,-4,-5,-6],[-2,-1,-1,-2]],float)
    close = np.array([[11,14,21,8],[-11,11,12,12],[0,11,12,12],[0,1,2,3],[11,12,0,-1]],float)
    up = path_labels(high,low,close,"up")
    assert up["favorable_first_10"].tolist() == [True,False,False,False,True]
    assert up["adverse_first_10"].tolist() == [False,True,False,False,False]
    assert up["same_bar_both_10"].tolist() == [False,False,True,False,False]
    assert up["neither_10"].tolist() == [False,False,False,True,False]
    assert up["close10_then_close20"].tolist() == [True,False,False,False,False]
    assert up["close10_then_origin"].tolist() == [False,False,False,False,True]
    assert up["close10_unresolved"].tolist() == [False,True,True,False,False]
    assert up["close_giveback_10"].tolist() == [True,False,False,False,True]
    assert up["first_favorable_bar"].iloc[1] == 2
    assert np.isnan(up["first_favorable_bar"].iloc[3])
    down = path_labels(high,low,close,"down")
    assert down["favorable_first_10"].equals(up["adverse_first_10"])
    assert down["same_bar_both_10"].equals(up["same_bar_both_10"])


def test_matching_and_conditional_denominators():
    labels = path_labels([[11,21],[11,12],[1,2],[1,2]],[[0,0],[0,0],[-11,-12],[-11,-12]],
                         [[11,21],[11,12],[-11,-12],[-11,-12]],"up").add_prefix("path_up_")
    frame = labels.assign(month="2023-01",market_regime="range",regime_volatility="normal",
                          session=0,_event=[True,True,False,False])
    result = compare_paths(frame,"up","close10_then_close20")
    assert result["matched"]["difference"]["close10_then_close20"] == .5
    assert result["raw_matched_event"]["after_close10"]["close10_then_close20"] == {"n":1,"fraction":.5}
    assert result["raw_matched_control"]["after_close10"]["close10_then_close20"]["fraction"] is None
    assert compare_paths(frame.iloc[:0],"up")["matched"] is None
    json.dumps(result,allow_nan=False)


def test_path_question_allowlist():
    assert validate_path_question({"metric":"adverse_first_10","expected_difference":"lower","rationale":"test"})["metric"] == "adverse_first_10"
    with pytest.raises(ValueError):
        validate_path_question({"metric":"future_code","expected_difference":"lower","rationale":"test"})


def test_path_screen_separate_from_endpoint_direction():
    p = {"matched_event_n":30,"matched_control_n":30,"monthly":[{"difference":.1}]*4,
         "matched":{"difference":{"favorable_first_10":.1}}}
    periods = {"earlier":p,"later":p}
    endpoint = {k:{n:{"event":{"n":30}} for n in periods} for k in ("primary","overlapping_sensitivity")}
    assert path_screen(periods,periods,"favorable_first_10","higher",endpoint)["status"] == "exploratory_consistent_sign"
    assert path_screen(periods,periods,"favorable_first_10","lower",endpoint)["status"] == "not_replicated"


def test_attach_paths_alignment_and_future_boundary():
    from fxai.research.market_path import attach_paths
    c = np.array([90.,90.11,90.21,90.08,90.04,90.50])
    data = pd.DataFrame({"timestamp":pd.date_range("2023-01-01",periods=len(c),freq="15min",tz="UTC")})
    for side,offset in (("mid",0),("bid",-.002),("ask",.002)):
        for key,values in (("open",c),("close",c),("high",c+.01),("low",c-.01)):
            data[f"{key}_{side}"] = values+offset
    frame = pd.DataFrame({"origin_index":[0,1]},index=[7,9])
    result = attach_paths(data,frame,3)
    assert result.index.tolist() == [7,9]
    assert result.loc[7,"path_up_close10_then_close20"]
    assert result.loc[7,"path_up_close_giveback_10"]
    assert result.loc[7,"path_up_signed_terminal"] == pytest.approx(8)
    assert result.loc[9,"path_down_signed_terminal"] == pytest.approx(7)
    altered = data.copy()
    for k in altered.columns.drop("timestamp"):
        altered.loc[5,k] += 1
    pd.testing.assert_frame_equal(result,attach_paths(altered,frame,3))
    altered = data.copy()
    altered.loc[2:,"timestamp"] += pd.Timedelta(minutes=15)
    with pytest.raises(ValueError,match="Non-contiguous"):
        attach_paths(altered,frame,3)
