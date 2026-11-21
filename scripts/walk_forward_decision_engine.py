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
from fxai.decision.engine import make_final_decision


TARGET_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_TARGET = {value: key for key, value in TARGET_TO_CLASS.items()}
SIGNAL_TO_TARGET = {"SELL": -1, "WAIT": 0, "BUY": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Walk-forward validation through the final decision engine.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candles", required=True)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=200)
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
        train = dataset.iloc[start : start + args.train_size]
        test = dataset.iloc[start + args.train_size : start + args.train_size + args.test_size]
        model = _train_model(train, feature_columns)
        probabilities = model.predict_proba(test[feature_columns])

        for row, proba in zip(test.itertuples(index=False), probabilities):
            predicted_class = int(proba.argmax())
            model_signal = CLASS_TO_TARGET[predicted_class]
            model_confidence = float(proba.max())
            row_series = pd.Series(row._asdict())
            decision = make_final_decision(
                row_series,
                model_signal=model_signal,
                model_confidence=model_confidence,
            )
            predictions.append(
                {
                    "timestamp": row.timestamp,
                    "fold": fold,
                    "actual_target": int(row.target),
                    "predicted_target": SIGNAL_TO_TARGET[decision.signal],
                    "raw_predicted_target": int(model_signal),
                    "confidence": model_confidence,
                    "opportunity_score": decision.opportunity_score,
                    "edge_score": decision.edge_score,
                    "risk_pips": decision.risk_pips,
                    "reward_pips": decision.reward_pips,
                    "reward_risk": decision.reward_risk,
                    "max_hold_bars": decision.max_hold_bars,
                    "wait_type": decision.wait_type,
                    "expected_value_score": decision.expected_value_score,
                    "market_context": decision.market_context,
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
        BacktestConfig(initial_cash=args.initial_cash, units=args.units),
    )

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_path.stem}_decision_engine_train{args.train_size}_test{args.test_size}"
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
        "accuracy": float(accuracy_score(predictions_df["actual_target"], predictions_df["predicted_target"])),
        "signal_counts": {str(k): int(v) for k, v in predictions_df["predicted_target"].value_counts().sort_index().items()},
        "wait_types": {str(k): int(v) for k, v in predictions_df["wait_type"].value_counts().sort_index().items()},
        "backtest_metrics": result.metrics,
        "note": "Final decision engine walk-forward validation.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_df.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    result.trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    result.equity_curve.to_csv(equity_path, index=False, encoding="utf-8-sig")

    print(f"Folds: {fold}")
    print(f"Predictions: {len(predictions_df):,}")
    print(f"Accuracy: {report['accuracy']:.3f}")
    print(f"Signals: {report['signal_counts']}")
    print(f"WAIT types: {report['wait_types']}")
    print(f"AI signal PnL: {result.metrics['total_pnl']:.0f} JPY")
    print(f"Trades: {result.metrics['trade_count']}")
    print(f"Max drawdown: {result.metrics['max_drawdown']:.0f} JPY")
    print(f"Saved report: {report_path}")
    return 0


def _train_model(train: pd.DataFrame, feature_columns: list[str]) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )
    model.fit(train[feature_columns], train["target"].map(TARGET_TO_CLASS))
    return model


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
