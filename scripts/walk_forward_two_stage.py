from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.backtest.engine import BacktestConfig, run_backtest
from fxai.config import AUDJPY, PROCESSED_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage walk-forward: opportunity first, direction second.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--min-opportunity-confidence", type=float, default=0.55)
    parser.add_argument("--min-direction-confidence", type=float, default=0.50)
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--units", type=int, default=1_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    candles_path = Path(args.candles)
    dataset = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    feature_columns = [
        column
        for column in dataset.columns
        if column not in {"timestamp", "future_return_pips", "target"}
    ]
    if len(dataset) < args.train_size + args.test_size:
        raise SystemExit("Dataset too small for requested train/test sizes.")

    predictions = []
    fold = 0
    start = 0
    while start + args.train_size + args.test_size <= len(dataset):
        train = dataset.iloc[start : start + args.train_size].copy()
        test = dataset.iloc[start + args.train_size : start + args.train_size + args.test_size].copy()
        opportunity_model = _train_opportunity_model(train, feature_columns)
        direction_model = _train_direction_model(train, feature_columns)

        opportunity_prob = opportunity_model.predict_proba(test[feature_columns])[:, 1]
        direction_prob = direction_model.predict_proba(test[feature_columns])
        direction_class = direction_prob.argmax(axis=1)
        direction_conf = direction_prob.max(axis=1)
        raw_direction = [1 if value == 1 else -1 for value in direction_class]

        predicted = []
        for opp_score, direction, dir_score in zip(opportunity_prob, raw_direction, direction_conf):
            if opp_score < args.min_opportunity_confidence or dir_score < args.min_direction_confidence:
                predicted.append(0)
            else:
                predicted.append(direction)

        predictions.extend(
            {
                "timestamp": row.timestamp,
                "fold": fold,
                "actual_target": int(row.target),
                "predicted_target": int(pred),
                "raw_predicted_target": int(raw),
                "opportunity_confidence": float(opp_score),
                "direction_confidence": float(dir_score),
                "confidence": float(min(opp_score, dir_score)),
            }
            for row, pred, raw, opp_score, dir_score in zip(
                test.itertuples(index=False),
                predicted,
                raw_direction,
                opportunity_prob,
                direction_conf,
            )
        )
        fold += 1
        start += args.test_size

    predictions_df = pd.DataFrame(predictions)
    signals = _predictions_to_candle_signals(candles, predictions_df)
    result = run_backtest(
        candles,
        signals,
        AUDJPY,
        BacktestConfig(initial_cash=args.initial_cash, units=args.units),
    )

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{dataset_path.stem}_twostage_train{args.train_size}_test{args.test_size}"
        f"_opp{args.min_opportunity_confidence:g}_dir{args.min_direction_confidence:g}"
    )
    report_path = output_dir / f"{stem}_report.json"
    predictions_path = output_dir / f"{stem}_predictions.csv"
    trades_path = output_dir / f"{stem}_trades.csv"
    equity_path = output_dir / f"{stem}_equity.csv"

    report = {
        "instrument": AUDJPY.symbol,
        "dataset": str(dataset_path),
        "candles": str(candles_path),
        "fold_count": fold,
        "prediction_count": int(len(predictions_df)),
        "opportunity_confidence": args.min_opportunity_confidence,
        "direction_confidence": args.min_direction_confidence,
        "accuracy": float(accuracy_score(predictions_df["actual_target"], predictions_df["predicted_target"])),
        "backtest_metrics": result.metrics,
        "note": "Two-stage prototype: opportunity detection before direction.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_df.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    result.trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(equity_path, index=False, encoding="utf-8-sig")

    print(f"Folds: {fold}")
    print(f"Predictions: {len(predictions_df):,}")
    print(f"Accuracy: {report['accuracy']:.3f}")
    print(f"AI signal PnL: {result.metrics['total_pnl']:.0f} JPY")
    print(f"Trades: {result.metrics['trade_count']}")
    print(f"Max drawdown: {result.metrics['max_drawdown']:.0f} JPY")
    print(f"Saved report: {report_path}")
    return 0


def _train_opportunity_model(train: pd.DataFrame, feature_columns: list[str]) -> lgb.LGBMClassifier:
    target = (train["target"] != 0).astype(int)
    model = _base_model(objective="binary")
    model.fit(train[feature_columns], target)
    return model


def _train_direction_model(train: pd.DataFrame, feature_columns: list[str]) -> lgb.LGBMClassifier:
    directional = train[train["target"] != 0].copy()
    target = (directional["target"] == 1).astype(int)
    model = _base_model(objective="binary")
    model.fit(directional[feature_columns], target)
    return model


def _base_model(*, objective: str) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective=objective,
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )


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


if __name__ == "__main__":
    raise SystemExit(main())
