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
