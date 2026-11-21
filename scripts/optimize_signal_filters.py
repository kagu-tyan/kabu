from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY, PROCESSED_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep confidence and no-trade-hour filters without increasing position size. "
            "This is a research tool; validate winners on a separate period."
        )
    )
    parser.add_argument("--predictions", help="Walk-forward predictions CSV.")
    parser.add_argument("--candles", help="M15 candle parquet.")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--max-units", type=int, default=10_000)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--monthly-target-yen", type=float, default=5_000.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--slippage-pips", type=float, default=0.0)
    parser.add_argument("--confidence-min", type=float, default=0.50)
    parser.add_argument("--confidence-max", type=float, default=0.85)
    parser.add_argument("--confidence-step", type=float, default=0.05)
    parser.add_argument("--max-block-hours", type=int, default=2)
    parser.add_argument("--top", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.units > args.max_units:
        raise SystemExit(f"units must be <= max-units: units={args.units}, max={args.max_units}")

    predictions_path = Path(args.predictions) if args.predictions else _latest_predictions_file()
    candles_path = Path(args.candles) if args.candles else _latest_m15_file()
    predictions = pd.read_csv(predictions_path)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)

    if predictions.empty:
        raise SystemExit(f"No predictions found: {predictions_path}")

    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)

    confidence_values = _confidence_values(args.confidence_min, args.confidence_max, args.confidence_step)
    hour_sets = _blocked_hour_sets(args.max_block_hours)
    evaluation_months = _timestamp_months(predictions["timestamp"])

    reports = []
    for min_confidence in confidence_values:
        for blocked_hours in hour_sets:
            signals = _build_signals(candles, predictions, min_confidence, blocked_hours)
            result = run_backtest(
                candles,
                signals,
                AUDJPY,
                BacktestConfig(
                    initial_cash=args.initial_cash,
                    units=args.units,
                    slippage_pips=args.slippage_pips,
                ),
            )
            reports.append(
                _build_report(
                    result.metrics,
                    result.trades,
                    min_confidence=min_confidence,
                    blocked_hours=blocked_hours,
                    monthly_target_yen=args.monthly_target_yen,
                    max_drawdown_yen=args.max_drawdown_yen,
                    units=args.units,
                    evaluation_months=evaluation_months,
                )
            )

    results = pd.DataFrame(reports)
    results = results.sort_values(
        ["passed", "monthly_pace", "max_drawdown", "average_trade_pips", "trade_count"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = predictions_path.stem.replace("_predictions", "")
    output_csv = output_dir / f"{stem}_filter_sweep_units{args.units}.csv"
    output_json = output_dir / f"{stem}_filter_sweep_units{args.units}_top.json"
    results.to_csv(output_csv, index=False, encoding="utf-8-sig")
    top_records = results.head(args.top).to_dict(orient="records")
    output_json.write_text(json.dumps(top_records, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Predictions: {predictions_path}")
    print(f"Candles: {candles_path}")
    print(f"Units cap used: {args.units:,} / {args.max_units:,}")
    print(f"Candidates: {len(results):,}")
    print("")
    print(results.head(args.top).to_string(index=False))
    print("")
    print(f"Saved CSV: {output_csv}")
    print(f"Saved top JSON: {output_json}")
    return 0


def _build_signals(
    candles: pd.DataFrame,
    predictions: pd.DataFrame,
    min_confidence: float,
    blocked_hours: tuple[int, ...],
) -> pd.Series:
    blocked = set(blocked_hours)
    signals_by_time = {}
    for row in predictions.itertuples(index=False):
        timestamp = row.timestamp
        signal = int(row.raw_predicted_target) if float(row.confidence) >= min_confidence else 0
        if timestamp.hour in blocked:
            signal = 0
        signals_by_time[timestamp] = signal
    return pd.Series([signals_by_time.get(timestamp, 0) for timestamp in candles["timestamp"]], index=candles.index)


def _build_report(
    metrics: dict,
    trades: pd.DataFrame,
    *,
    min_confidence: float,
    blocked_hours: tuple[int, ...],
    monthly_target_yen: float,
    max_drawdown_yen: float,
    units: int,
    evaluation_months: float,
) -> dict:
    period_months = evaluation_months
    total_pnl = float(metrics["total_pnl"])
    monthly_pace = total_pnl / period_months if period_months else 0.0
    max_drawdown = float(metrics["max_drawdown"])
    total_pips = total_pnl / units / AUDJPY.pip_size if units else 0.0
    trade_count = int(metrics["trade_count"])
    average_trade_pips = total_pips / trade_count if trade_count else 0.0
    passed_profit = monthly_pace >= monthly_target_yen
    passed_drawdown = abs(max_drawdown) <= max_drawdown_yen
    return {
        "min_confidence": round(float(min_confidence), 4),
        "blocked_hours_utc": ",".join(str(hour) for hour in blocked_hours),
        "units": int(units),
        "trade_count": trade_count,
        "total_pnl": total_pnl,
        "monthly_pace": monthly_pace,
        "max_drawdown": max_drawdown,
        "return_pct": float(metrics["return_pct"]),
        "win_rate": float(metrics["win_rate"]),
        "profit_factor": metrics["profit_factor"],
        "average_profit": float(metrics["average_profit"]),
        "average_loss": float(metrics["average_loss"]),
        "total_pips": total_pips,
        "average_trade_pips": average_trade_pips,
        "passed_profit": bool(passed_profit),
        "passed_drawdown": bool(passed_drawdown),
        "passed": bool(passed_profit and passed_drawdown),
    }


def _timestamp_months(timestamps: pd.Series) -> float:
    if timestamps.empty:
        return 0.0
    values = pd.to_datetime(timestamps, utc=True)
    days = max((values.max() - values.min()).total_seconds() / 86400, 1.0)
    return days / 30.4375


def _confidence_values(min_value: float, max_value: float, step: float) -> list[float]:
    values = []
    current = min_value
    while current <= max_value + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


def _blocked_hour_sets(max_size: int) -> list[tuple[int, ...]]:
    hours = range(24)
    sets: list[tuple[int, ...]] = [()]
    for size in range(1, max_size + 1):
        sets.extend(tuple(combo) for combo in itertools.combinations(hours, size))
    return sets


def _latest_predictions_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    candidates = list(data_dir.glob("*_predictions.csv"))
    if not candidates:
        raise SystemExit("No walk-forward predictions found. Run scripts/walk_forward_lightgbm.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _latest_m15_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet"))
    if not candidates:
        raise SystemExit("No M15 parquet found. Run a download script first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
