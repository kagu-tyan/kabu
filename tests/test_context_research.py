import numpy as np
import pandas as pd
import pytest

from fxai.research.context_features import attach_context, gate_signals
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec
from fxai.research.generated_features import apply_generated_features


def candles(n=800):
    rng = np.random.default_rng(42)
    close = 90 + np.cumsum(rng.normal(.015, .03, n))
    opened = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"timestamp": pd.date_range("2023-01-02", periods=n, freq="15min", tz="UTC"),
                         "open_mid": opened, "close_mid": close,
                         "high_mid": np.maximum(opened, close)+.02,
                         "low_mid": np.minimum(opened, close)-.02})


def test_context_is_causal():
    data = candles()
    full = attach_context(data[["timestamp"]], data)
    prefix = data.iloc[:650]
    truncated = attach_context(prefix[["timestamp"]], prefix)
    pd.testing.assert_frame_equal(full.iloc[:650].reset_index(drop=True), truncated)
    assert full["ctx_ready"].iloc[:384].eq(0).all()


def test_exact_timestamp_join():
    data = candles()
    features = data[["timestamp"]].copy()
    features.loc[0, "timestamp"] -= pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="absent"):
        attach_context(features, data)


def test_uncertain_context_blocks_signal():
    data = candles(100)
    features = attach_context(data[["timestamp"]], data)
    signals = pd.DataFrame({"timestamp": data["timestamp"], "signal": 1, "reason": "test"})
    output = gate_signals(signals, features)
    assert output["signal"].eq(0).all()
    assert output["context_blocked"].all()


def test_conflicting_rules_and_nan():
    data = pd.DataFrame({"timestamp": pd.date_range("2023-01-01", periods=2, tz="UTC"), "x": [1., np.nan]})
    condition = FeatureCondition("x", "!=", 0)
    assert condition.evaluate(data).tolist() == [True, False]
    strategy = StrategySpec("test", "test", "test", [SignalRule("BUY", [condition]), SignalRule("SELL", [condition])])
    assert strategy.generate_signals(data)["signal"].tolist() == [0, 0]


def test_generated_features_preserve_timeline():
    data = pd.DataFrame({"x": np.arange(100, dtype=float)})
    spec = {"name": "ai_feat_lag_test", "formula": {"op": "lag", "periods": 2, "value": {"op": "column", "name": "x"}}}
    output = apply_generated_features(data, [spec])
    assert len(output) == len(data)
    assert output["ai_feat_lag_test"].iloc[:2].isna().all()


def test_broad_direction_survives_short_pullback():
    from fxai.research.market_regime import classify_market_regime
    from fxai.research.market_context import build_market_context
    data = candles(800)
    close = 90 + np.arange(len(data)) * .02
    close[-8:] = close[-9] - np.arange(1,9)*.03
    opened = np.r_[close[0],close[:-1]]
    data["close_mid"] = close
    data["open_mid"] = opened
    data["high_mid"] = np.maximum(opened,close)+.02
    data["low_mid"] = np.minimum(opened,close)-.02
    regime = classify_market_regime(data).iloc[-1]
    assert regime["market_regime"] == "up"
    assert build_market_context(data).iloc[-1]["market_phase"] in {"countertrend","structure_break_candidate"}


def test_gap_temporarily_disables_context():
    data = candles()
    data.loc[790:, "timestamp"] += pd.Timedelta(hours=2)
    result = attach_context(data[["timestamp"]], data)
    assert result["ctx_ready"].iloc[790:798].eq(0).all()
