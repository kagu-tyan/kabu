from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR


TARGET_NAMES = {-1: "SELL", 0: "WAIT", 1: "BUY"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BUY/SELL/WAIT signals, including missed WAIT opportunities.")
    parser.add_argument("--predictions", help="Walk-forward predictions CSV. Defaults to newest predictions file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictions_path = Path(args.predictions) if args.predictions else _latest_predictions_file()
    predictions = pd.read_csv(predictions_path)
    if predictions.empty:
        raise SystemExit(f"No predictions found: {predictions_path}")

    actual = predictions["actual_target"].astype(int)
    predicted = predictions["predicted_target"].astype(int)
    raw_predicted = predictions["raw_predicted_target"].astype(int)
    wait_mask = predicted == 0
    action_mask = predicted != 0
    missed_mask = wait_mask & (actual != 0)
    correct_wait_mask = wait_mask & (actual == 0)
    escape_wait_mask = wait_mask & (actual != 0) & (raw_predicted == actual)
    blind_wait_mask = wait_mask & (actual != 0) & (raw_predicted != actual)
    strategic_wait_mask = wait_mask & (actual == 0) & (raw_predicted != 0)
    neutral_wait_mask = wait_mask & (actual == 0) & (raw_predicted == 0)
    wrong_action_mask = action_mask & (predicted != actual)
    correct_action_mask = action_mask & (predicted == actual)

    report = {
        "instrument": AUDJPY.symbol,
        "predictions": str(predictions_path),
        "total_predictions": int(len(predictions)),
        "signal_counts": _value_counts(predicted),
        "actual_counts": _value_counts(actual),
        "wait_count": int(wait_mask.sum()),
        "wait_rate_pct": float(wait_mask.mean() * 100),
        "correct_wait_count": int(correct_wait_mask.sum()),
        "strategic_wait_count": int(strategic_wait_mask.sum()),
        "neutral_wait_count": int(neutral_wait_mask.sum()),
        "escape_wait_count": int(escape_wait_mask.sum()),
        "blind_wait_count": int(blind_wait_mask.sum()),
        "missed_opportunity_count": int(missed_mask.sum()),
        "missed_buy_count": int((missed_mask & (actual == 1)).sum()),
        "missed_sell_count": int((missed_mask & (actual == -1)).sum()),
        "missed_opportunity_rate_of_wait_pct": float(missed_mask.sum() / wait_mask.sum() * 100) if wait_mask.sum() else 0.0,
        "action_count": int(action_mask.sum()),
        "action_accuracy_pct": float(correct_action_mask.sum() / action_mask.sum() * 100) if action_mask.sum() else 0.0,
        "wrong_action_count": int(wrong_action_mask.sum()),
        "escape_score": float(escape_wait_mask.sum() * 2 + blind_wait_mask.sum() - strategic_wait_mask.sum()),
        "note": "WAIT is only good when it avoids low-edge periods. Missed opportunities indicate overly defensive behavior.",
    }

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{predictions_path.stem}_signal_evaluation.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Predictions: {predictions_path}")
    print(f"WAIT rate: {report['wait_rate_pct']:.1f}%")
    print(f"Correct WAIT: {report['correct_wait_count']}")
    print(f"Strategic WAIT: {report['strategic_wait_count']}")
    print(f"Escape WAIT: {report['escape_wait_count']}")
    print(f"Blind WAIT: {report['blind_wait_count']}")
    print(f"Missed opportunities: {report['missed_opportunity_count']}")
    print(f"Missed rate of WAIT: {report['missed_opportunity_rate_of_wait_pct']:.1f}%")
    print(f"Action accuracy: {report['action_accuracy_pct']:.1f}%")
    print(f"Escape score: {report['escape_score']:.0f}")
    print(f"Saved report: {output_path}")
    return 0


def _value_counts(values: pd.Series) -> dict[str, int]:
    counts = values.value_counts().to_dict()
    return {TARGET_NAMES[int(key)]: int(counts.get(key, 0)) for key in (-1, 0, 1)}


def _latest_predictions_file() -> Path:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "walk_forward"
    candidates = list(data_dir.glob("*_predictions.csv"))
    if not candidates:
        raise SystemExit("No walk-forward predictions found. Run scripts/walk_forward_lightgbm.py first.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
