"""Retrospective BOSS-only or paired AI replay, with optional decision budget."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.boss_physics import PROMPT, M, load_model, observation
from fxai.research.boss_context import REVIEW_PROMPT, compact_packet, physics_review
from fxai.research.boss_physics_first import PHYSICS_FIRST_PROMPT, physics_first_packet, physics_first_review
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.minute_monitor import load_cached_minutes
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.trader_replay import (
    SYSTEM_PROMPT, STEP, ReplayConfig, prepare_candles, replay, smoke_decision
)
from fxai.research.wait_review import LEARNING_PROMPT
from fxai.research.decision_timing import TIMING_PROMPT

# Do not give the replay model the aggregate strategy performance discovered later.
BOSS_PROMPT = "\n".join(line for line in PROMPT.splitlines()
                        if not line.startswith("歴史的既存台帳"))
BOSS_PROMPT += "\n過去の研究は参考仮説にすぎない。方向予測の優位性は未確立。"


def minute_features(minutes):
    # Input is timestamped at bar open; only completed bars are visible.
    z = minutes.sort_values("timestamp").copy()
    t = pd.to_datetime(z.timestamp, utc=True)
    return pd.DataFrame(dict(
        Time=t.to_numpy(dtype="datetime64[ms]").astype("int64") + M,
        High=z.high_mid.to_numpy(), Low=z.low_mid.to_numpy(),
        Close=z.close_mid.to_numpy(),
    ))


def causal_observation(m1, known_at, model):
    now = pd.Timestamp(known_at)
    end = now.value // 10**6
    lo = end - 10 * 24 * 60 * M
    visible = m1[(m1.Time > lo) & (m1.Time <= end)]
    result = observation(visible, now, model, "mid")
    result["historical_price_source"] = "Dukascopy M1 paired BID/ASK; high/low midpoint proxies"
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=4000)
    p.add_argument("--bars", type=int, default=96)
    p.add_argument("--max-calls", type=int, default=12, help="Decision budget per variant; 0 disables it")
    p.add_argument("--variant", choices=("both", "boss", "baseline", "boss3", "physics-compare"), default="both")
    p.add_argument("--llm-model", default="gpt-6-luna")
    p.add_argument("--use-llm", action="store_true", help="Explicitly permit paid calls")
    a = p.parse_args(argv)
    if not 0 <= a.max_calls <= 100 or not 1 <= a.bars <= 2000:
        p.error("Require 0..100 calls (0 = unlimited), 1..2000 bars")
    return a


def main():
    a = parse_args()
    variants = {"both": ("baseline", "boss"), "physics-compare": ("boss", "boss3")}.get(a.variant, (a.variant,))
    max_calls = a.max_calls or None
    model = load_model(a.model)
    paths = load_partition_manifest(a.split_manifest)
    research = prepare_candles(pd.read_parquet(paths["research_candles"]))
    selected = prepare_candles(pd.read_parquet(paths["selection_candles"]))
    if not 1 <= a.start_index or a.start_index+a.bars > len(selected):
        p.error("Selection range outside partition")
    if research.iloc[-1].timestamp+STEP > selected.iloc[0].timestamp:
        p.error("Partitions overlap")
    start = selected.iloc[a.start_index].timestamp
    end = selected.iloc[a.start_index+a.bars-1].timestamp+STEP
    if pd.Timestamp(model["cutoff"]) > start-pd.Timedelta(minutes=16):
        p.error("Physics model must precede the replay: train through 2024 to test 2025")
    # Same cached input feed as the M15 partition; no network or MT5 orders.
    minutes = load_cached_minutes(start-pd.Timedelta(days=10), end)
    m1 = minute_features(minutes)
    data = pd.concat([research, selected], ignore_index=True)
    config = ReplayConfig(start_index=len(research)+a.start_index, bars=a.bars,
                          max_calls=max_calls, units=10000, initial_cash=100000,
                          max_risk_pips=100, max_drawdown_yen=10000,
                          forecast_horizon=8, dynamic_timing=True,
                          wait_learning=True, post_exit_learning=True)
    from dataclasses import replace
    llm = replace(LLMConfig.from_env(), model=a.llm_model) if a.use_llm else None
    common = SYSTEM_PROMPT+"\n"+LEARNING_PROMPT+"\n"+TIMING_PROMPT
    out = ROOT/"research"/"boss_ai_replays"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print("RANGE", start, end, "MODE", "LLM" if llm else "SMOKE",
          "VARIANTS", ",".join(variants), "MAX_CALLS_TOTAL",
          "UNLIMITED" if max_calls is None else max_calls*len(variants), flush=True)
    summary = {}
    for variant in variants:
        audits = []
        prompt = common + ("\n"+BOSS_PROMPT+"\n"+REVIEW_PROMPT if variant in ("boss", "boss3") else "")
        if variant == "boss3":
            prompt = PHYSICS_FIRST_PROMPT + "\n" + prompt
        def decide(packet):
            packet = compact_packet(packet)
            physics = None
            if variant in ("boss", "boss3"):
                physics = causal_observation(m1, packet["known_at"], model)
                packet["boss_physics"] = physics
            if variant == "boss3":
                packet = physics_first_packet(packet, audits)
            if llm:
                result = generate_json_with_usage(prompt, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
                raw, usage = result.payload, result.usage
            else:
                raw, usage = smoke_decision(packet), None
            audit = {"known_at": packet["known_at"], "action": raw.get("action"), "usage": usage}
            if physics is not None:
                audit["physics"] = physics
                audit["boss_review"] = physics_review(raw.get("boss_review"), physics)
            if variant == "boss3":
                audit["physics_first_review"] = physics_first_review(raw.get("physics_first_review"))
                audit["physics_comparison"] = packet["physics_comparison"]
            audits.append(audit)
            print("DECISION", variant, packet["known_at"], raw.get("action"),
                  physics.get("activity_status") if physics else "", flush=True)
            return raw
        result = replay(data, decide, config, experience_memories=[])
        result.update(variant=variant, mode="llm" if llm else "smoke", physics_cutoff=model["cutoff"],
                      model_sha256=file_sha256(a.model), audit=audits,
                      selection_sha256=file_sha256(paths["selection_candles"]),
                      start_index=a.start_index, external_experience_bank=False,
                      retrospective=True, execution_interval_minutes=15)
        if variant == "boss3":
            import hashlib
            result.update(physics_first_version="v1", prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest())
        (out/(variant+".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        summary[variant] = {"metrics":result["metrics"], "calls":result["calls"],
                            "stopped":result["stopped"], "processed_through_bar":result["processed_through_bar"],
                            "max_calls":max_calls, "budget_skipped_bars":result["decision_gate"]["budget_skipped_bars"],
                            "decision_errors":sum(e["event"]=="decision_error" for e in result["journal"]),
                            "physics_available":sum(e.get("physics",{}).get("activity_status")=="available" for e in audits)}
        print("RESULT",variant,json.dumps(summary[variant]),flush=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),encoding="utf-8")
    print("SAVED",out,flush=True)
    return int(any(v["decision_errors"] or not v["calls"] for v in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
