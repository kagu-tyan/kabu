from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY, PROCESSED_DIR


TARGET_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_TARGET = {value: key for key, value in TARGET_TO_CLASS.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Walk-forward LightGBM evaluation for AUD/JPY.")
    parser.add_argument("--dataset", help="Dataset parquet. Defaults to newest AUDJPY dataset.")
    parser.add_argument("--candles", help="M15 candle parquet. Defaults to newest AUDJPY M15 file.")
    parser.add_argument("--train-size", type=int, default=250)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--min-confidence", type=float, default=0.45)
    parser.add_argument(
        "--blocked-hours-utc",
        default="",
        help="Comma-separated UTC hours to force WAIT, for example: 17,22",
    )
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--units", type=int, default=1_000)
    parser.add_argument("--slippage-pips", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset) if args.dataset else _latest_dataset_file()
    candles_path = Path(args.candles) if args.candles else _latest_m15_file()
    dataset = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    blocked_hours = _parse_blocked_hours(args.blocked_hours_utc)

    if len(dataset) < args.train_size + args.test_size:
        raise SystemExit(
            f"Dataset too small for walk-forward: rows={len(dataset)}, "
            f"required={args.train_size + args.test_size}"
        )

    feature_columns = [
        column
        for column in dataset.columns
        if column not in {"timestamp", "future_return_pips", "target"}
    ]
    predictions = []
    fold_metrics = []

    fold = 0
    start = 0
    while start + args.train_size + args.test_size <= len(dataset):
        train = dataset.iloc[start : start + args.train_size]
        test = dataset.iloc[start + args.train_size : start + args.train_size + args.test_size]
        model = _train_model(train, feature_columns)
        probabilities = model.predict_proba(test[feature_columns])
        predicted_classes = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        predicted_targets = [CLASS_TO_TARGET[int(value)] for value in predicted_classes]
        filtered_targets = [
            target if score >= args.min_confidence else 0
            for target, score in zip(predicted_targets, confidence)
        ]
        filtered_targets = [
            0 if pd.Timestamp(row.timestamp).hour in blocked_hours else target
            for row, target in zip(test.itertuples(index=False), filtered_targets)
        ]
        actual_targets = test["target"].astype(int).tolist()

        predictions.extend(
            {
                "timestamp": row.timestamp,
                "fold": fold,
                "actual_target": int(actual),
                "predicted_target": int(predicted),
                "raw_predicted_target": int(raw_predicted),
                "confidence": float(score),
            }
            for row, actual, predicted, raw_predicted, score in zip(
                test.itertuples(index=False),
                actual_targets,
                filtered_targets,
                predicted_targets,
                confidence,
            )
        )
        fold_metrics.append(
            {
                "fold": fold,
                "train_start": str(train["timestamp"].iloc[0]),
                "train_end": str(train["timestamp"].iloc[-1]),
                "test_start": str(test["timestamp"].iloc[0]),
                "test_end": str(test["timestamp"].iloc[-1]),
                "accuracy_after_confidence_filter": float(accuracy_score(actual_targets, filtered_targets)),
                "raw_accuracy": float(accuracy_score(actual_targets, predicted_targets)),
            }
        )
        fold += 1
        start += args.test_size

    predictions_df = pd.DataFrame(predictions)
    signals = _predictions_to_candle_signals(candles, predictions_df)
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

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    output_dir.mkdir(parents=True, exist_ok=True)
    blocked_suffix = f"_block{','.join(str(hour) for hour in sorted(blocked_hours))}" if blocked_hours else ""
    stem = (
        f"{dataset_path.stem}_wf_train{args.train_size}_test{args.test_size}"
        f"_c{args.min_confidence:g}{blocked_suffix}"
    )
    report_path = output_dir / f"{stem}_report.json"
    predictions_path = output_dir / f"{stem}_predictions.csv"
    trades_path = output_dir / f"{stem}_trades.csv"
    equity_path = output_dir / f"{stem}_equity.csv"

    report = {
        "instrument": AUDJPY.symbol,
        "dataset": str(dataset_path),
        "candles": str(candles_path),
        "train_size": args.train_size,
        "test_size": args.test_size,
        "min_confidence": args.min_confidence,
        "blocked_hours_utc": sorted(blocked_hours),
        "fold_count": fold,
        "prediction_count": int(len(predictions_df)),
        "accuracy": float(
            accuracy_score(predictions_df["actual_target"], predictions_df["predicted_target"])
        ),
        "raw_accuracy": float(
            accuracy_score(predictions_df["actual_target"], predictions_df["raw_predicted_target"])
        ),
        "confusion_matrix_labels": ["SELL", "WAIT", "BUY"],
        "confusion_matrix": confusion_matrix(
            predictions_df["actual_target"],
            predictions_df["predicted_target"],
            labels=[-1, 0, 1],
        ).tolist(),
        "backtest_metrics": result.metrics,
        "folds": fold_metrics,
        "note": "Small samples are only pipeline checks. Use longer periods before judging profitability.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_df.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    result.trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(equity_path, index=False, encoding="utf-8-sig")

    print(f"Dataset: {dataset_path}")
    print(f"Folds: {fold}")
    print(f"Predictions: {len(predictions_df):,}")
    print(f"Accuracy: {report['accuracy']:.3f}")
    print(f"Raw accuracy: {report['raw_accuracy']:.3f}")
    print(f"Blocked hours UTC: {sorted(blocked_hours)}")
    print(f"AI signal PnL: {result.metrics['total_pnl']:.0f} JPY")
    print(f"Trades: {result.metrics['trade_count']}")
    print(f"Max drawdown: {result.metrics['max_drawdown']:.0f} JPY")
    print(f"Saved report: {report_path}")
    return 0


def _train_model(train: pd.DataFrame, feature_columns: list[str]) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )
    model.fit(train[feature_columns], train["target"].map(TARGET_TO_CLASS))
    return model


def _parse_blocked_hours(value: str) -> set[int]:
    if not value.strip():
        return set()
    hours = {int(part.strip()) for part in value.split(",") if part.strip()}
    invalid = [hour for hour in hours if hour < 0 or hour > 23]
    if invalid:
        raise ValueError(f"Invalid UTC hour(s): {invalid}")
    return hours


def _predictions_to_candle_signals(candles: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    candle_times = pd.to_datetime(candles["timestamp"], utc=True)
    signal_by_time = {
        timestamp: signal
        for timestamp, signal in zip(
            pd.to_datetime(predictions["timestamp"], utc=True),
            predictions["predicted_target"].astype(int),
        )
    }
    return pd.Series([signal_by_time.get(timestamp, 0) for timestamp in candle_times], index=candles.index)


def _latest_dataset_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*_dataset.parquet"))
    if not candidates:
        raise SystemExit("No dataset parquet found. Run scripts/build_dataset.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _latest_m15_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet"))
    if not candidates:
        raise SystemExit("No M15 parquet found. Run scripts/download_audjpy.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
