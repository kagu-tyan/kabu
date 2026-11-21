from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR, PROJECT_ROOT


TARGET_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_TARGET = {value: key for key, value in TARGET_TO_CLASS.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a first LightGBM classifier for AUD/JPY signals.")
    parser.add_argument("--dataset", help="Path to dataset parquet. Defaults to newest AUDJPY dataset.")
    parser.add_argument("--test-ratio", type=float, default=0.3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset) if args.dataset else _latest_dataset_file()
    data = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    if len(data) < 300:
        raise SystemExit("Dataset is too small to train. Build more historical data first.")

    feature_columns = [
        column
        for column in data.columns
        if column not in {"timestamp", "future_return_pips", "target"}
    ]
    split_index = int(len(data) * (1 - args.test_ratio))
    train = data.iloc[:split_index]
    test = data.iloc[split_index:]

    x_train = train[feature_columns]
    y_train = train["target"].map(TARGET_TO_CLASS)
    x_test = test[feature_columns]
    y_test = test["target"].map(TARGET_TO_CLASS)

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
    model.fit(x_train, y_train)
    predicted_class = model.predict(x_test)
    predicted_target = [CLASS_TO_TARGET[int(value)] for value in predicted_class]
    actual_target = [CLASS_TO_TARGET[int(value)] for value in y_test]

    metrics = {
        "instrument": AUDJPY.symbol,
        "dataset": str(dataset_path),
        "rows": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "accuracy": float(accuracy_score(actual_target, predicted_target)),
        "labels": ["SELL", "WAIT", "BUY"],
        "confusion_matrix": confusion_matrix(actual_target, predicted_target, labels=[-1, 0, 1]).tolist(),
        "classification_report": classification_report(
            actual_target,
            predicted_target,
            labels=[-1, 0, 1],
            target_names=["SELL", "WAIT", "BUY"],
            zero_division=0,
            output_dict=True,
        ),
        "note": "This first model is only a pipeline check. It is not a tradable model.",
    }

    output_dir = PROJECT_ROOT / "models" / AUDJPY.symbol
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = dataset_path.stem.replace("_dataset", "")
    model_path = output_dir / f"{stem}_lightgbm.joblib"
    metrics_path = output_dir / f"{stem}_lightgbm_metrics.json"
    joblib.dump({"model": model, "feature_columns": feature_columns}, model_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Dataset: {dataset_path}")
    print(f"Rows train/test: {len(train):,}/{len(test):,}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Saved model:   {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print("Note: this is a pipeline check, not a tradable model.")
    return 0


def _latest_dataset_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    candidates = list(data_dir.glob(f"{AUDJPY.symbol}_M15_*_dataset.parquet"))
    if not candidates:
        raise SystemExit("No dataset parquet found. Run scripts/build_dataset.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
