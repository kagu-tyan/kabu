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
