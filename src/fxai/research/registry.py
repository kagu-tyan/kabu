from __future__ import annotations

from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


def get_strategy(strategy_id: str) -> StrategySpec:
    strategies = {strategy.strategy_id: strategy for strategy in built_in_strategies()}
    if strategy_id not in strategies:
        raise ValueError(f"Unknown strategy_id: {strategy_id}. Available: {sorted(strategies)}")
    return strategies[strategy_id]


def built_in_strategies() -> list[StrategySpec]:
    return [
        StrategySpec(
            strategy_id="trend_pullback_v1",
            name="Trend Pullback V1",
            hypothesis=(
                "In a clear regime, short-term pullbacks with acceptable spread can offer mean-reversion entries "
                "without fighting the larger trend."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("regime_up", "==", 1),
                        FeatureCondition("rsi_14", "<=", 45),
                        FeatureCondition("macd_hist_pips", ">=", -0.5),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("regime_down", "==", 1),
                        FeatureCondition("rsi_14", ">=", 55),
                        FeatureCondition("macd_hist_pips", "<=", 0.5),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
            ],
            metadata={
                "source": "seed",
                "risk_note": "Baseline research-loop smoke strategy, not a production strategy.",
            },
        ),
        StrategySpec(
            strategy_id="volatility_breakout_v1",
            name="Volatility Breakout V1",
            hypothesis=(
                "When short-term volatility expands above the longer baseline and ADX confirms direction, "
                "continuation entries may overcome spread costs."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("regime_up", "==", 1),
                        FeatureCondition("adx_14", ">=", 25),
                        FeatureCondition("volatility_20_pips", ">=", 6),
                        FeatureCondition("macd_hist_pips", ">", 0),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("regime_down", "==", 1),
                        FeatureCondition("adx_14", ">=", 25),
                        FeatureCondition("volatility_20_pips", ">=", 6),
                        FeatureCondition("macd_hist_pips", "<", 0),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
            ],
            metadata={"source": "seed", "family": "breakout"},
        ),
        StrategySpec(
            strategy_id="range_reversion_v1",
            name="Range Reversion V1",
            hypothesis=(
                "In weak-trend environments, Bollinger extremes with low ADX may revert enough to pay spread costs."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 18),
                        FeatureCondition("bb_position", "<=", 0.12),
                        FeatureCondition("rsi_14", "<=", 35),
                        FeatureCondition("spread_pips", "<=", 1.2),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 18),
                        FeatureCondition("bb_position", ">=", 0.88),
                        FeatureCondition("rsi_14", ">=", 65),
                        FeatureCondition("spread_pips", "<=", 1.2),
                    ],
                ),
            ],
            metadata={"source": "seed", "family": "mean_reversion"},
        ),
        StrategySpec(
            strategy_id="range_reversion_loose_v1",
            name="Range Reversion Loose V1",
            hypothesis=(
                "A slightly wider range-reversion entry may increase trade count while keeping spread and weak-trend filters."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 20),
                        FeatureCondition("bb_position", "<=", 0.20),
                        FeatureCondition("rsi_14", "<=", 40),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 20),
                        FeatureCondition("bb_position", ">=", 0.80),
                        FeatureCondition("rsi_14", ">=", 60),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
            ],
            metadata={"source": "derived_from_range_reversion_v1", "family": "mean_reversion"},
        ),
        StrategySpec(
            strategy_id="range_reversion_strict_v1",
            name="Range Reversion Strict V1",
            hypothesis=(
                "Only the strongest range extremes should be traded, reducing false reversions and drawdown."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 15),
                        FeatureCondition("bb_position", "<=", 0.08),
                        FeatureCondition("rsi_14", "<=", 30),
                        FeatureCondition("spread_pips", "<=", 1.0),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 15),
                        FeatureCondition("bb_position", ">=", 0.92),
                        FeatureCondition("rsi_14", ">=", 70),
                        FeatureCondition("spread_pips", "<=", 1.0),
                    ],
                ),
            ],
            metadata={"source": "derived_from_range_reversion_v1", "family": "mean_reversion"},
        ),
        StrategySpec(
            strategy_id="range_reversion_position_v1",
            name="Range Reversion Position V1",
            hypothesis=(
                "Bollinger extremes are more useful when price is also near the recent 96-bar range boundary."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 20),
                        FeatureCondition("bb_position", "<=", 0.18),
                        FeatureCondition("range_position_96", "<=", 0.20),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 20),
                        FeatureCondition("bb_position", ">=", 0.82),
                        FeatureCondition("range_position_96", ">=", 0.80),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
            ],
            metadata={"source": "derived_from_range_reversion_v1", "family": "mean_reversion"},
        ),
        StrategySpec(
            strategy_id="range_reversion_sweep_best_v1",
            name="Range Reversion Sweep Best V1",
            hypothesis=(
                "A wider ADX allowance with moderate Bollinger/RSI edges may increase active trades while preserving "
                "drawdown control across multiple cached Dukascopy windows."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 22),
                        FeatureCondition("bb_position", "<=", 0.15),
                        FeatureCondition("rsi_14", "<=", 38),
                        FeatureCondition("spread_pips", "<=", 1.0),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("adx_14", "<=", 22),
                        FeatureCondition("bb_position", ">=", 0.85),
                        FeatureCondition("rsi_14", ">=", 62),
                        FeatureCondition("spread_pips", "<=", 1.0),
                    ],
                ),
            ],
            metadata={"source": "range_reversion_sweep", "family": "mean_reversion"},
        ),
        StrategySpec(
            strategy_id="fib_regime_continuation_v1",
            name="Fib Regime Continuation V1",
            hypothesis=(
                "A retracement into the middle Fibonacci zone during an established regime may restart trend continuation."
            ),
            rules=[
                SignalRule(
                    side="BUY",
                    conditions=[
                        FeatureCondition("regime_up", "==", 1),
                        FeatureCondition("fib_position_384", ">=", 0.35),
                        FeatureCondition("fib_position_384", "<=", 0.65),
                        FeatureCondition("rsi_14", "<=", 50),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
                SignalRule(
                    side="SELL",
                    conditions=[
                        FeatureCondition("regime_down", "==", 1),
                        FeatureCondition("fib_position_384", ">=", 0.35),
                        FeatureCondition("fib_position_384", "<=", 0.65),
                        FeatureCondition("rsi_14", ">=", 50),
                        FeatureCondition("spread_pips", "<=", 1.5),
                    ],
                ),
            ],
            metadata={"source": "seed", "family": "retracement"},
        ),
    ]
