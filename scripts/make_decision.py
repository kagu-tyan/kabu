from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.decision.engine import make_final_decision


CLASS_TO_TARGET = {0: -1, 1: 0, 2: 1}
TARGET_TO_CLASS = {-1: 0, 0: 1, 1: 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a structured final AUD/JPY decision.")
    parser.add_argument("--dataset", help="Dataset parquet. Defaults to newest AUDJPY dataset.")
    parser.add_argument("--train-tail", type=int, default=2500, help="Rows used to train the local decision model.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset) if args.dataset else _latest_dataset_file()
    data = pd.read_parquet(dataset_path).sort_values("timestamp").reset_index(drop=True)
    if len(data) < 500:
        raise SystemExit("Dataset is too small for a decision model.")

    feature_columns = [
        column
        for column in data.columns
        if column not in {"timestamp", "future_return_pips", "target"}
    ]
    current = data.iloc[-1]
    train = data.iloc[max(0, len(data) - args.train_tail - 1) : -1]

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
    current_features = pd.DataFrame([current[feature_columns].to_dict()]).apply(pd.to_numeric)
    probabilities = model.predict_proba(current_features)[0]
    predicted_class = int(probabilities.argmax())
    model_signal = CLASS_TO_TARGET[predicted_class]
    model_confidence = float(probabilities.max())

    decision = make_final_decision(
        current,
        model_signal=model_signal,
        model_confidence=model_confidence,
    )
    payload = {
        "instrument": AUDJPY.symbol,
        "dataset": str(dataset_path),
        "timestamp": str(current["timestamp"]),
        "model_signal": model_signal,
        "model_probabilities": {
            "SELL": float(probabilities[0]),
            "WAIT": float(probabilities[1]),
            "BUY": float(probabilities[2]),
        },
        "decision": decision.to_dict(),
        "note": "Prototype final decision. Must be validated by walk-forward and paper trading before use.",
    }

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "decisions"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset_path.stem}_decision.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Timestamp: {payload['timestamp']}")
    print(f"Model signal: {model_signal}")
    print(f"Final signal: {decision.signal}")
    print(f"Wait type: {decision.wait_type}")
    print(f"Opportunity: {decision.opportunity_score:.2f}")
    print(f"Edge: {decision.edge_score:.2f}")
    print(f"Confidence: {decision.confidence:.3f}")
    print(f"EV score: {decision.expected_value_score:.3f}")
    print(f"Context: {decision.market_context}")
    for note in decision.judgment_notes:
        print(f"- {note}")
    print(f"Saved decision: {output_path}")
    return 0


def _latest_dataset_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    candidates = list(data_dir.glob("*.parquet"))
    if not candidates:
        raise SystemExit("No dataset parquet found. Run scripts/build_dataset.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
