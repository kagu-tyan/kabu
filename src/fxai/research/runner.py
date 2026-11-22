from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY
from fxai.research.evaluator import evaluate_research_result
from fxai.research.generated_features import apply_generated_features
from fxai.research.memory import save_experiment_record
from fxai.research.strategy_spec import StrategySpec


@dataclass(frozen=True)
class ResearchRunConfig:
    initial_cash: float = 100_000.0
    units: int = 10_000
    monthly_target_yen: float = 0.0
    max_drawdown_yen: float = 10_000.0
    slippage_pips: float = 0.0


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
    features = apply_generated_features(features, strategy.metadata.get("generated_features"))
    signals_df = strategy.generate_signals(features)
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
        signals_df["timestamp"],
        monthly_target_yen=config.monthly_target_yen,
        max_drawdown_yen=config.max_drawdown_yen,
    )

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
