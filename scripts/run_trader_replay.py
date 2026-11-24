"""Run a bounded, chronological research-only simulation of the trader brain."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.trader_replay import ReplayConfig, SYSTEM_PROMPT, replay, smoke_decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=2000)
    p.add_argument("--bars", type=int, default=48)
    p.add_argument("--max-api-calls", type=int, default=12)
    p.add_argument("--forecast-horizon", type=int, choices=(4, 8, 16), default=None,
                   help="Fix forecast horizon in M15 bars for comparable experiments.")
    p.add_argument("--use-llm", action="store_true", help="Explicitly enable paid LLM calls; otherwise deterministic smoke.")
    a = p.parse_args()
    if not 1 <= a.max_api_calls <= 100 or not 1 <= a.bars <= 2000:
        p.error("Require 1..100 calls and 1..2000 bars per run")
    paths = load_partition_manifest(a.split_manifest)
    source = paths["research_candles"]
    config = ReplayConfig(start_index=a.start_index, bars=a.bars, max_calls=a.max_api_calls,
                          forecast_horizon=a.forecast_horizon)
    usage = []
    if a.use_llm:
        llm = LLMConfig.from_env()
        print(f"Requested model: {llm.model}; fixed horizon: {a.forecast_horizon}", flush=True)
        def decide(packet):
            result = generate_json_with_usage(SYSTEM_PROMPT, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
            usage.append({"model": result.model, "usage": result.usage})
            print(f"Decision {len(usage)}/{a.max_api_calls} at {packet['known_at']}: {result.payload.get('action')}", flush=True)
            return result.payload
    else:
        decide = smoke_decision
    result = replay(pd.read_parquet(source), decide, config)
    result.update(data_role="research", research_candles_sha256=file_sha256(source),
                  source=str(source), mode="llm" if a.use_llm else "smoke", llm_usage=usage)
    out = ROOT / "research" / ("trader_replays" if a.use_llm else "trader_replay_smoke")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(dest)
    for event in result["journal"]:
        if event["event"] == "decision_error":
            print("Decision rejected: " + json.dumps(event, ensure_ascii=True), flush=True)
    print(json.dumps(result["metrics"], indent=2))
    print("Forecast comparison (same scored observations):")
    print(json.dumps(result["forecast_comparison"]["overall"], indent=2))
    print(f"Decisions attempted: {result['calls']}; stopped: {result['stopped']}; mode: {result['mode']}")
    print(f"Saved: {dest}")
    return 1 if any(e["event"]=="decision_error" for e in result["journal"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
