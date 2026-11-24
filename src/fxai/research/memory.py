from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def save_experiment_record(record: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    strategy_id = record.get("strategy", {}).get("strategy_id", "unknown_strategy")
    path = output_dir / f"{timestamp}_{strategy_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    index_path = output_dir / "experiments.jsonl"
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"path": str(path), **record["evaluation"]}, ensure_ascii=False) + "\n")
    return path
