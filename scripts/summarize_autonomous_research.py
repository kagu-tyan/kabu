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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize autonomous research runs.")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "research" / "autonomous_runs"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    rows = []
    for index, path in enumerate(sorted(input_dir.glob("*.json"), key=lambda item: item.stat().st_mtime), start=1):
        record = _read_json(path)
        if record.get("data_role") != "research":
            continue
        strategy = record.get("strategy", {})
        metadata = strategy.get("metadata", {})
        generated_features = metadata.get("generated_features", [])
        evaluation = record.get("evaluation", {})
        selection = record.get("selection_evaluation", {})
        rows.append(
            {
                "research_no": index,
                "strategy_id": strategy.get("strategy_id"),
                "hypothesis": strategy.get("hypothesis"),
                "generated_features": "; ".join(
                    f"{item.get('name')}: {item.get('description', '')}" for item in generated_features
                ),
                "feature_formulas": json.dumps(
                    {item.get("name"): item.get("formula") for item in generated_features},
                    ensure_ascii=False,
                ),
                "research_total_pnl": evaluation.get("total_pnl"),
                "research_positive_month_rate": evaluation.get("positive_month_rate"),
                "research_worst_month_pnl": evaluation.get("worst_month_pnl"),
                "research_max_drawdown": evaluation.get("max_drawdown"),
                "research_trade_count": evaluation.get("trade_count"),
                "research_stability_score": record.get("research_stability_score"),
                "research_verdict": evaluation.get("verdict"),
                "selection_total_pnl": selection.get("total_pnl"),
                "selection_positive_month_rate": selection.get("positive_month_rate"),
                "selection_worst_month_pnl": selection.get("worst_month_pnl"),
                "selection_max_drawdown": selection.get("max_drawdown"),
                "selection_trade_count": selection.get("trade_count"),
                "selection_stability_score": record.get("selection_stability_score"),
                "selection_verdict": selection.get("verdict"),
                "changed_from_previous": metadata.get("research_direction"),
                "record_path": str(path),
            }
        )

    result = pd.DataFrame(rows)
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "autonomous_research_summary.csv"
    json_path = output_dir / "autonomous_research_summary.json"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(result.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")
    print(result.to_string(index=False) if not result.empty else "No autonomous research records found.")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    return 0


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"data_role": "invalid_json", "path": str(path)}


if __name__ == "__main__":
    raise SystemExit(main())
