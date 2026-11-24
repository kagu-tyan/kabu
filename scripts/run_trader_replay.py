"""Run a bounded chronological simulation; research or selection, never final."""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.trader_replay import ReplayConfig, SYSTEM_PROMPT, REFLECTION_PROMPT, replay, smoke_decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=2000, help="Index relative to chosen partition.")
    p.add_argument("--data-role", choices=("research","selection"), default="research")
    p.add_argument("--research-memory", action="store_true", help="Freeze paid autonomous studies from research only; selection replay required.")
    p.add_argument("--dynamic-timing", action="store_true", help="Opt into bounded event-driven flat reviews.")
    p.add_argument("--wait-learning", action="store_true", help="Recall matured WAIT shadows; no additional API calls.")
    p.add_argument("--post-exit-learning", action="store_true", help="Recall matured post-exit diagnostics; no additional API calls.")
    p.add_argument("--study-memory", action="store_true", help="Build frozen research memory from candles before the replay start.")
    p.add_argument("--bars", type=int, default=48)
    p.add_argument("--max-api-calls", type=int, default=12)
    p.add_argument("--max-reflection-calls", type=int, default=0,
                   help="Separate paid post-trade review call budget; 0 disables reviews.")
    p.add_argument("--forecast-horizon", type=int, choices=(4, 8, 16), default=None,
                   help="Fix forecast horizon in M15 bars for comparable experiments.")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high"),
                   help="Opt into a reasoning-capable model request without temperature.")
    p.add_argument("--max-completion-tokens", type=int,
                   help="Optional per-call completion token limit (includes reasoning tokens).")
    p.add_argument("--use-llm", action="store_true", help="Explicitly enable paid LLM calls; otherwise deterministic smoke.")
    a = p.parse_args()
    if not 1 <= a.max_api_calls <= 100 or not 1 <= a.bars <= 2000:
        p.error("Require 1..100 calls and 1..2000 bars per run")
    if a.max_completion_tokens is not None and not 1 <= a.max_completion_tokens <= 32768:
        p.error("Require 1..32768 completion tokens")
    if not 0 <= a.max_reflection_calls <= 20:
        p.error("Require 0..20 reflection calls")
    if not a.use_llm and (a.reasoning_effort is not None or a.max_completion_tokens is not None or a.max_reflection_calls):
        p.error("Model request settings require --use-llm")
    paths = load_partition_manifest(a.split_manifest)
    if a.research_memory and a.data_role!="selection":
        p.error("Full research memory requires later selection data")
    if a.data_role=="selection" and a.study_memory:
        p.error("Use only the frozen research memory option for selection comparison")
    from fxai.research.trader_replay import prepare_candles, STEP
    source = paths[a.data_role+"_candles"]
    research_source = paths["research_candles"]
    research_digest = file_sha256(research_source)
    chosen = prepare_candles(pd.read_parquet(source))
    if a.start_index<1 or a.start_index+a.bars>len(chosen):
        p.error("Replay range outside chosen partition")
    data = chosen
    offset = 0
    snapshot = None
    if a.data_role=="selection":
        training = prepare_candles(pd.read_parquet(research_source))
        if training.iloc[-1]["timestamp"]+STEP>chosen.iloc[0]["timestamp"]:
            p.error("Research and selection overlap")
        offset = len(training)
        data = pd.concat([training,chosen],ignore_index=True)
        if a.research_memory:
            from fxai.research.frozen_research_memory import build_snapshot
            reports = list((ROOT/"research"/"autonomous_market_studies").glob("*.json"))+list((ROOT/"research"/"landmark_studies").glob("*.json"))
            print("Recomputing frozen research evidence from research partition only (no API calls)...",flush=True)
            snapshot = build_snapshot(training,research_digest,reports)
            print(f"Frozen studies: {len(snapshot['records'])}; cutoff: {snapshot['known_at']}",flush=True)
    config = ReplayConfig(start_index=offset+a.start_index, bars=a.bars, max_calls=a.max_api_calls,
                          forecast_horizon=a.forecast_horizon, max_reflection_calls=a.max_reflection_calls,
                          study_memory=a.study_memory, post_exit_learning=a.post_exit_learning,
                          wait_learning=a.wait_learning, dynamic_timing=a.dynamic_timing)
    usage = []
    model_settings = None
    reflect = None
    if a.use_llm:
        llm = replace(LLMConfig.from_env(), reasoning_effort=a.reasoning_effort,
                      max_completion_tokens=a.max_completion_tokens)
        model_settings = {"requested_model": llm.model, "reasoning_effort": llm.reasoning_effort,
                          "max_completion_tokens": llm.max_completion_tokens,
                          "temperature": 0.7 if llm.reasoning_effort is None else None,
                          "timeout_seconds": llm.timeout_seconds}
        print(f"Requested model: {llm.model}; fixed horizon: {a.forecast_horizon}; reasoning: {a.reasoning_effort}", flush=True)
        prompt = SYSTEM_PROMPT
        if a.wait_learning:
            from fxai.research.wait_review import LEARNING_PROMPT
            prompt += "\n" + LEARNING_PROMPT
        if a.dynamic_timing:
            from fxai.research.decision_timing import TIMING_PROMPT
            prompt += "\n" + TIMING_PROMPT
        def decide(packet):
            result = generate_json_with_usage(prompt, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
            usage.append({"purpose": "decision", "model": result.model, "usage": result.usage})
            count = sum(u["purpose"] == "decision" for u in usage)
            print(f"Decision {count}/{a.max_api_calls} at {packet['known_at']}: {result.payload.get('action')}", flush=True)
            return result.payload
        if a.max_reflection_calls:
            def reflect(packet):
                print(f"Post-trade review at {packet['known_at']}", flush=True)
                result = generate_json_with_usage(REFLECTION_PROMPT, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
                usage.append({"purpose": "reflection", "model": result.model, "usage": result.usage})
                return result.payload
    else:
        decide = smoke_decision
    result = replay(data, decide, config, reflect=reflect, research_snapshot=snapshot)
    result.update(data_role=a.data_role, research_candles_sha256=research_digest,
                  replay_candles_sha256=file_sha256(source), partition_start_index=a.start_index,
                  partition_offset=offset, research_memory_enabled=a.research_memory,
                  source=str(source), mode="llm" if a.use_llm else "smoke", llm_usage=usage,
                  model_settings=model_settings)
    out = ROOT / "research" / ("trader_replays" if a.use_llm else "trader_replay_smoke")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(dest)
    for event in result["journal"]:
        if event["event"] in ("decision_error", "self_review_error"):
            print("Event rejected: " + json.dumps(event, ensure_ascii=True), flush=True)
    print(json.dumps(result["metrics"], indent=2))
    print("Forecast comparison (same scored observations):")
    print(json.dumps(result["forecast_comparison"]["overall"], indent=2))
    print("Decision gate diagnostics:")
    print(json.dumps(result["decision_gate"], indent=2))
    if result["calls"] == 0:
        print("No decision attempted; inspect scheduled bars and context readiness. This is not a model WAIT.")
    print(f"Decisions attempted: {result['calls']}; stopped: {result['stopped']}; mode: {result['mode']}")
    print(f"Reflection attempts: {result['reflection_calls']}; completed: {result['completed_self_reviews']}")
    if result["market_study_snapshot"] is not None:
        snapshot = result["market_study_snapshot"]
        recalled = sum(bool(e.get("market_study_memory")) for e in result["journal"] if e["event"] == "decision")
        print(f"Study memory: cutoff={snapshot['known_at']}; records={len(snapshot['records'])}; cautions={len(snapshot.get('cautions', []))}; decisions with recall={recalled}")
    if snapshot is not None:
        recalls = [e["autonomous_research_memory"] for e in result["journal"] if e["event"]=="decision"]
        print("Autonomous research recall:",json.dumps({"records":len(snapshot["records"]),
            "endpoint_decisions":sum(bool(r["endpoint"]) for r in recalls),
            "landmark_decisions":sum(bool(r["landmark"]) for r in recalls),
            "observed_landmarks":sum(r["observed_landmark"] is not None for r in recalls)}))
    if result["post_exit_summary"] is not None:
        print("Post-exit learning:", json.dumps(result["post_exit_summary"]))
    if result["wait_summary"] is not None:
        recalls = [e["wait_learning"] for e in result["journal"] if e["event"] == "decision"]
        print("WAIT learning:", json.dumps(result["wait_summary"]))
        print("WAIT recall:", json.dumps({"new_decisions": sum(bool(r["newly_available"]) for r in recalls),
                                         "related_decisions": sum(bool(r["related"]) for r in recalls)}))
    print(f"Saved: {dest}")
    return 1 if any(e["event"]=="decision_error" for e in result["journal"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
