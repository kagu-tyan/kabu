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
        )
    ]
