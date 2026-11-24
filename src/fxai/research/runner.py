from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY
from fxai.research.context_features import CONTEXT_POLICY, attach_context, gate_signals
from fxai.research.evaluator import evaluate_research_result
from fxai.research.generated_features import apply_generated_features
from fxai.research.memory import save_experiment_record
from fxai.research.strategy_spec import SignalRule, StrategySpec


@dataclass(frozen=True)
class ResearchRunConfig:
    initial_cash: float = 100_000.0
    units: int = 10_000
    monthly_target_yen: float = 0.0
    max_drawdown_yen: float = 10_000.0
    slippage_pips: float = 0.0
    compare_without_context: bool = False


def run_research_strategy(
    strategy: StrategySpec,
    *,
    dataset_path: Path,
    candles_path: Path,
    output_dir: Path,
    config: ResearchRunConfig | None = None,
) -> dict:
    config = config or ResearchRunConfig()
    features = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    if features.empty or candles.empty:
        raise ValueError("Empty research dataset or candles")
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    if features["timestamp"].duplicated().any() or candles["timestamp"].duplicated().any():
        raise ValueError("Duplicate research timestamps")
    if not features["timestamp"].isin(candles["timestamp"]).all():
        raise ValueError("Research dataset does not match candle timestamps")
    policy = strategy.metadata.get("context_policy")
    if policy is not None and policy != CONTEXT_POLICY:
        raise ValueError(f"Unsupported context policy: {policy}")
    features = features.drop(columns=[c for c in features if c == "target" or c.startswith("future_")])
    if policy == CONTEXT_POLICY:
        features = attach_context(features, candles)
    features = apply_generated_features(features, strategy.metadata.get("generated_features"))
    signals_df = strategy.generate_signals(features)
    if policy == CONTEXT_POLICY:
        signals_df = gate_signals(signals_df, features)
    context_diagnostics = None
    if policy == CONTEXT_POLICY:
        context_diagnostics = {
            "policy": policy,
            "ready_rows": int(features["ctx_ready"].eq(1).sum()),
            "evaluated_feature_rows": len(features),
            "blocked_signals": int(signals_df["context_blocked"].sum()),
        }
    signals = _signals_to_candle_index(candles, signals_df)

    result = run_backtest(
        candles,
        signals,
        AUDJPY,
        BacktestConfig(initial_cash=config.initial_cash, units=config.units, slippage_pips=config.slippage_pips),
    )
    evaluation = evaluate_research_result(
        result.trades,
        result.equity_curve,
        candles["timestamp"],
        monthly_target_yen=config.monthly_target_yen,
        max_drawdown_yen=config.max_drawdown_yen,
    )

    if policy == CONTEXT_POLICY and config.compare_without_context:
        # Same data/costs, removing only explicit context conditions and readiness gate.
        # Generated features may still contain context; do not call this a full ablation.
        simpler = replace(strategy, rules=[
            SignalRule(side=rule.side, conditions=[c for c in rule.conditions if not c.feature.startswith("ctx_")])
            for rule in strategy.rules
        ])
        baseline_signals = simpler.generate_signals(features)
        baseline = run_backtest(candles, _signals_to_candle_index(candles, baseline_signals), AUDJPY,
                                BacktestConfig(initial_cash=config.initial_cash, units=config.units, slippage_pips=config.slippage_pips))
        context_diagnostics["without_explicit_context_filters"] = baseline.metrics
    record = {
        "strategy": strategy.to_dict(),
        "dataset": str(dataset_path),
        "candles": str(candles_path),
        "config": {
            "initial_cash": config.initial_cash,
            "units": config.units,
            "monthly_target_yen": config.monthly_target_yen,
            "max_drawdown_yen": config.max_drawdown_yen,
            "slippage_pips": config.slippage_pips,
        },
        "evaluation": evaluation,
        "backtest_metrics": result.metrics,
        "context_diagnostics": context_diagnostics,
        "analysis": _analysis_note(evaluation),
    }
    record_path = save_experiment_record(record, output_dir)
    record["record_path"] = str(record_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = record_path.stem
    signals_df.to_csv(output_dir / f"{stem}_signals.csv", index=False, encoding="utf-8-sig")
    result.trades.to_csv(output_dir / f"{stem}_trades.csv", index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(output_dir / f"{stem}_equity.csv", index=False, encoding="utf-8-sig")
    return record


def _signals_to_candle_index(candles: pd.DataFrame, signals: pd.DataFrame) -> pd.Series:
    candle_times = pd.to_datetime(candles["timestamp"], utc=True)
    signal_by_time = {
        timestamp: signal
        for timestamp, signal in zip(
            pd.to_datetime(signals["timestamp"], utc=True),
            signals["signal"].astype(int),
        )
    }
    return pd.Series([signal_by_time.get(timestamp, 0) for timestamp in candle_times], index=candles.index)


def _analysis_note(evaluation: dict) -> str:
    if evaluation["passed"]:
        return "Strategy passed the current research gate. It still requires untouched-period validation."
    if evaluation["verdict"] == "FAIL_PROFIT":
        return "Strategy failed because monthly pace did not reach the target."
    if evaluation["verdict"] == "FAIL_DRAWDOWN":
        return "Strategy failed because drawdown exceeded the limit."
    return "Strategy failed both profit and drawdown requirements."
