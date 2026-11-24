"""Audit saved replay trades against the same partition; no API or orders."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.trader_replay import ReplayConfig, prepare_candles, STEP
from fxai.research.post_exit_review import review_trade, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--report", type=Path, nargs="+", required=True)
    a = p.parse_args()
    paths = load_partition_manifest(a.split_manifest)
    training_path = paths["research_candles"]
    training_hash = file_sha256(training_path)
    training = prepare_candles(pd.read_parquet(training_path))
    for path in a.report:
        report = json.loads(path.read_text(encoding="utf-8"))
        role = report["data_role"]
        if report["policy"] not in ("trader_replay_v9", "trader_replay_v10", "trader_replay_v11", "trader_replay_v12") or role not in ("research", "selection"):
            p.error("Unsupported replay policy or data role")
        if report["research_candles_sha256"] != training_hash or report["replay_candles_sha256"] != file_sha256(paths[role+"_candles"]):
            p.error("Report data hash mismatch")
        data = training
        offset = 0
        if role == "selection":
            chosen = prepare_candles(pd.read_parquet(paths["selection_candles"]))
            if training.iloc[-1]["timestamp"] + STEP > chosen.iloc[0]["timestamp"]:
                p.error("Partition overlap")
            offset = len(training)
            data = pd.concat([training, chosen], ignore_index=True)
        cfg = ReplayConfig(**report["config"])
        cfg.validate()
        if report["partition_offset"] != offset or cfg.start_index != offset+report["partition_start_index"]:
            p.error("Partition offset mismatch")
        end = cfg.start_index + cfg.bars - 1
        indices = data.index[data["timestamp"] == pd.Timestamp(report["processed_through_bar"])]
        if len(indices) != 1 or not cfg.start_index <= indices[0] <= end:
            p.error("Invalid processed-through index")
        last = int(indices[0])
        # A stopped run may have processed only the last open, not its close.
        # Conservatively exclude its final candle from delayed diagnostics.
        if report["stopped"]:
            last -= 1
        reviews = []
        for t in report["trades"]:
            origin = t["original_decision"]["origin_index"]
            entry, exit_i = t["entry_index"], t["exit_index"]
            if not cfg.start_index <= origin < entry <= exit_i <= end or exit_i > indices[0]:
                p.error("Trade outside replay window")
            if (data.iloc[entry]["timestamp"] != pd.Timestamp(t["entry_bar"]) or
                data.iloc[exit_i]["timestamp"] != pd.Timestamp(t["exit_bar"]) or
                data.iloc[origin]["timestamp"]+STEP != pd.Timestamp(t["original_decision"]["known_at"])):
                p.error("Trade timestamps mismatch")
            review = review_trade(data, t, cfg, last)
            if review is not None:
                reviews.append(review)
        print(json.dumps({"report": path.name, "summary": summarize(report["trades"], reviews),
                          "reviews": reviews}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
