from copy import deepcopy
import json
import numpy as np
import pandas as pd
import pytest
from fxai.research.autonomous_market_study import TEMPLATES, validate, fingerprint, evaluate


def test_strict_vocabulary_and_duplicate_comparisons():
    h = deepcopy(TEMPLATES[1])
    a = validate(h)
    h["conditions"].reverse()
    h["direction"] = "up"
    assert fingerprint(a) == fingerprint(validate(h))
    for patch in ({"conditions": ["future_return"]}, {"horizon_bars": True},
                  {"scope": "anything"}, {"conditions": ["strong_down", "strong_down"]},
                  {"threshold": 1}, {"base": "break_low", "conditions": ["break_low"]}):
        with pytest.raises(ValueError):
            validate({**a, **patch})


def test_evaluation_uses_disjoint_controls_and_excludes_missing_features():
    rows = []
    for period, month in (("earlier","2023-01"),("later","2024-01")):
        for i, wick, ret in [(0,.4,10),(5,.2,-10),(10,np.nan,100),(15,.5,15)]:
            rows.append(dict(period=period, month=month, origin_index=i, market_regime="range",
                             regime_volatility="normal", session=0, break_low=True, lower_wick_ratio=wick,
                             return_pips=ret, up=ret>=5, down=ret<=-5, flat=False,
                             down_excursion_pips=max(0,-ret), up_excursion_pips=max(0,ret),
                             short_proxy_pips=-ret-.4))
    result = evaluate(pd.DataFrame(rows), TEMPLATES[0])
    assert result["status"] == "inconclusive"
    for p in result["primary"].values():
        assert p["event"]["n"] == 2 and p["control"]["n"] == 1
        assert p["matched"]["difference"]["up"] == 1
        assert p["matched"]["difference"]["return_pips"] == pytest.approx(22.5)
    json.dumps(result, allow_nan=False)


def test_observation_matches_evaluation_support_without_outcome_labels():
    from fxai.research.autonomous_market_study import ATOMS, observe, shortlist
    rows = []
    for period, year in (("earlier",2023),("later",2024)):
        for month in range(1,5):
            for i in range(12):
                r = {v[0]: 0.0 for v in ATOMS.values()}
                r.update(period=period, month=f"{year}-{month:02}", origin_index=len(rows)*5,
                         market_regime="range", regime_volatility="normal", session=0,
                         break_low=i<6, break_high=False, lower_wick_ratio=.4 if i<6 else .2)
                rows.append(r)
    frame = pd.DataFrame(rows)
    observed = observe({4: frame})
    catalog = observed["candidates"]
    c = next(c for c in catalog if c["scope"]=="range_mixed" and c["base"]=="any" and c["conditions"]==["lower_wicks"])
    for p in c["primary"].values():
        assert p == {"events":24,"controls":24,"matched_events":24,"matched_controls":24,"months":4}
    with_outcomes = frame.assign(return_pips=1000, up=True, down=False, flat=False,
                                 down_excursion_pips=0, up_excursion_pips=1000, short_proxy_pips=-1000)
    assert observe({4: with_outcomes}) == observed
    h = {k:c[k] for k in ("scope","base","conditions","horizon_bars")}
    result = evaluate(with_outcomes, {**h,"direction":"up","rationale":"test"})
    for name,p in result["primary"].items():
        assert p["matched_event_n"] == c["primary"][name]["matched_events"]
        assert p["matched_control_n"] == c["primary"][name]["matched_controls"]
    assert c["fingerprint"] not in {x["fingerprint"] for x in shortlist(observed, {c["fingerprint"]})}
    json.dumps(observed, allow_nan=False)


def test_observed_response_requires_catalog_and_grounded_review_target():
    from fxai.research.autonomous_market_study import validate_observed_response
    h = validate(TEMPLATES[0])
    c = {"fingerprint":fingerprint(h)}
    assert validate_observed_response({"hypothesis":h,"review":None}, None, [c]) == (h,None)
    with pytest.raises(ValueError):
        validate_observed_response({"hypothesis":h,"review":None}, None, [])
    previous = {"fingerprint":"prior"}
    with pytest.raises(ValueError):
        validate_observed_response({"hypothesis":h,"review":None}, previous, [c])
    review = {k:"test" for k in ("finding","possible_explanation","uncertainty","next_question")}
    _, saved = validate_observed_response({"hypothesis":h,"review":review}, previous, [c])
    assert saved["reviewed_fingerprint"] == "prior"
    assert saved["status"] == "unverified_interpretation"


def test_observe_empty_period_and_scope():
    from fxai.research.autonomous_market_study import ATOMS, observe
    row = {v[0]: 0.0 for v in ATOMS.values()}
    row.update(period="earlier", month="2023-01", origin_index=0,
               market_regime="range", regime_volatility="normal", session=0,
               break_low=False, break_high=False)
    frame = pd.DataFrame([row])
    for data in (frame, frame.iloc[:0]):
        report = observe({4: data})
        assert report["candidates"] == []
        assert len(report["overview"]) == 12
        assert all(r["periods"]["later"]["primary"] == 0 for r in report["overview"])
        assert all(r["periods"]["later"]["all_anchors"] == 0 for r in report["overview"])
        json.dumps(report, allow_nan=False)
