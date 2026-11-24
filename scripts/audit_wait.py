"""Audit saved WAIT decisions, with no API calls and no orders."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.trader_replay import ReplayConfig, prepare_candles, STEP
from fxai.research.wait_review import POLICY, WARNING, review_wait, summarize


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
        data, offset = training, 0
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
        last = int(indices[0]) - int(report["stopped"])
        # Never inspect candles after the original replay's completed observation window.
        data = data.iloc[:last+1]
        decisions = [d for d in report["journal"] if d["event"] == "decision"]
        waits = [d for d in decisions if d["action"] == "WAIT"]
        reviews, pending = [], []
        seen = set()
        for d in waits:
            i = d["origin_index"]
            if type(i) is not int or not cfg.start_index <= i <= last or i in seen:
                p.error("Invalid or duplicate WAIT origin")
            seen.add(i)
            if (data.iloc[i]["timestamp"]+STEP != pd.Timestamp(d["known_at"]) or
                not math.isclose(float(data.iloc[i]["close_mid"]), d["origin_mid"], rel_tol=0, abs_tol=1e-9)):
                p.error("WAIT origin mismatch")
            r = review_wait(data, d, cfg, last)
            if r is None:
                pending.append(d["known_at"])
            else:
                reviews.append(r)
        print(json.dumps({"policy": POLICY, "report": path.name, "mode": report["mode"],
                          "fixed_risk_pips": cfg.max_risk_pips, "warning": WARNING,
                          "summary": summarize(waits, reviews), "pending_at": pending,
                          "reviews": reviews}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
