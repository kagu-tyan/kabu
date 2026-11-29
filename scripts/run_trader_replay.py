"""Run a bounded chronological simulation; research or selection, never final."""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.trader_replay import ACTIVE_OPPORTUNITY_PROMPT, REFLECTION_PROMPT, ReplayConfig, SYSTEM_PROMPT, replay, smoke_decision
from fxai.research.trader_experience_bank import load_experience_bank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=2000, help="Index relative to chosen partition.")
    p.add_argument("--latest", action="store_true", help="Use the latest complete window in the chosen partition.")
    p.add_argument("--data-role", choices=("research","selection"), default="research")
    p.add_argument("--dynamic-timing", action="store_true", help="Opt into bounded event-driven flat reviews.")
    p.add_argument("--minute-monitor", action="store_true", help="Use cached M1 execution and AI-owned one-minute monitoring.")
    p.add_argument("--wait-learning", action="store_true", help="Recall matured WAIT shadows; no additional API calls.")
    p.add_argument("--post-exit-learning", action="store_true", help="Recall matured post-exit diagnostics; no additional API calls.")
    p.add_argument("--active-opportunity", action="store_true", help="Ask the model to evaluate opportunity cost before choosing WAIT.")
    p.add_argument("--evidence-probe-trading", action="store_true",
                   help="Research-only: convert WAIT into a small BUY/SELL probe when nearest matured memories favor a side.")
    p.add_argument("--winning-playbook-only", action="store_true",
                   help="Only open trades backed by nearby winning replay memories.")
    p.add_argument("--bars", type=int, default=48)
    p.add_argument("--max-api-calls", type=int, default=12)
    p.add_argument("--initial-cash", type=float, default=100000.0)
    p.add_argument("--units", type=int, default=1000)
    p.add_argument("--max-drawdown-yen", type=float, default=2000.0)
    p.add_argument("--max-risk-pips", type=float, default=15.0)
    p.add_argument("--max-reflection-calls", type=int, default=0,
                   help="Separate paid post-trade review call budget; 0 disables reviews.")
    p.add_argument("--forecast-horizon", type=int, choices=(4, 8, 16), default=None,
                   help="Fix forecast horizon in M15 bars for comparable experiments.")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high"),
                   help="Opt into a reasoning-capable model request without temperature.")
    p.add_argument("--max-completion-tokens", type=int,
                   help="Optional per-call completion token limit (includes reasoning tokens).")
    p.add_argument("--use-llm", action="store_true", help="Explicitly enable paid LLM calls; otherwise deterministic smoke.")
    p.add_argument("--disable-experience-bank", action="store_true",
                   help="Do not recall saved trader_replays as prior simulated experience.")
    p.add_argument("--disable-core-memory", action="store_true", help="Run the original trader without the new learning circuit.")
    a = p.parse_args()
    minute_monitor = a.minute_monitor or os.environ.get("FXAI_MINUTE_MONITOR") == "1"
    if minute_monitor and a.dynamic_timing:
        p.error("Minute monitoring replaces legacy dynamic timing")
    if not 1 <= a.max_api_calls <= 100 or not 1 <= a.bars <= 2000:
        p.error("Require 1..100 calls and 1..2000 bars per run")
    if a.units <= 0 or a.initial_cash <= 0 or a.max_drawdown_yen <= 0 or a.max_risk_pips <= 0:
        p.error("Cash, units, drawdown and risk must be positive")
    if a.max_completion_tokens is not None and not 1 <= a.max_completion_tokens <= 32768:
        p.error("Require 1..32768 completion tokens")
    if not 0 <= a.max_reflection_calls <= 20:
        p.error("Require 0..20 reflection calls")
    if not a.use_llm and (a.reasoning_effort is not None or a.max_completion_tokens is not None or a.max_reflection_calls):
        p.error("Model request settings require --use-llm")
    paths = load_partition_manifest(a.split_manifest)
    from fxai.research.trader_replay import prepare_candles, STEP
    source = paths[a.data_role+"_candles"]
    research_source = paths["research_candles"]
    research_digest = file_sha256(research_source)
    chosen = prepare_candles(pd.read_parquet(source))
    if a.latest:
        a.start_index = max(1, len(chosen) - a.bars)
    if a.start_index<1 or a.start_index+a.bars>len(chosen):
        p.error("Replay range outside chosen partition")
    data = chosen
    offset = 0
    if a.data_role=="selection":
        training = prepare_candles(pd.read_parquet(research_source))
        if training.iloc[-1]["timestamp"]+STEP>chosen.iloc[0]["timestamp"]:
            p.error("Research and selection overlap")
        offset = len(training)
        data = pd.concat([training,chosen],ignore_index=True)
    config = ReplayConfig(start_index=offset+a.start_index, bars=a.bars, max_calls=a.max_api_calls,
                          initial_cash=a.initial_cash, units=a.units,
                          max_drawdown_yen=a.max_drawdown_yen, max_risk_pips=a.max_risk_pips,
                          forecast_horizon=a.forecast_horizon, max_reflection_calls=a.max_reflection_calls,
                          post_exit_learning=a.post_exit_learning, wait_learning=a.wait_learning,
                          dynamic_timing=a.dynamic_timing,
                          evidence_probe_trading=a.evidence_probe_trading,
                          winning_playbook_only=a.winning_playbook_only)
    minute_candles = None
    if minute_monitor:
        from fxai.research.minute_monitor import load_cached_minutes
        first = data.iloc[config.start_index]["timestamp"]
        end = data.iloc[config.start_index + config.bars - 1]["timestamp"] + STEP
        # Four hours of preceding minute prices for forecast feedback. Read only
        # dates actually represented by the selected M15 history.
        from_time = max(data.iloc[0]["timestamp"], first - pd.Timedelta(hours=4))
        minute_candles = load_cached_minutes(from_time, end)
        print(f"M1 monitor: {len(minute_candles)} cached minutes; one-minute checks; no API for monitoring", flush=True)
    usage = []
    model_settings = None
    reflect = None
    core = None
    out = ROOT / "research" / ("trader_replays" if a.use_llm else "trader_replay_smoke")
    experience_memories = [] if a.disable_experience_bank else load_experience_bank(ROOT / "research" / "trader_replays")
    if a.use_llm:
        llm = replace(LLMConfig.from_env(), reasoning_effort=a.reasoning_effort,
                      max_completion_tokens=a.max_completion_tokens)
        model_settings = {"requested_model": llm.model, "reasoning_effort": llm.reasoning_effort,
                          "max_completion_tokens": llm.max_completion_tokens,
                          "temperature": 0.7 if llm.reasoning_effort is None else None,
                          "timeout_seconds": llm.timeout_seconds}
        print(f"Requested model: {llm.model}; fixed horizon: {a.forecast_horizon}; reasoning: {a.reasoning_effort}", flush=True)
        prompt = SYSTEM_PROMPT
        if minute_monitor:
            from fxai.research.minute_monitor import MONITOR_PROMPT
            prompt += "\n" + MONITOR_PROMPT
        if a.active_opportunity:
            prompt += "\n" + ACTIVE_OPPORTUNITY_PROMPT
        if a.wait_learning:
            from fxai.research.wait_review import LEARNING_PROMPT
            prompt += "\n" + LEARNING_PROMPT
        if a.dynamic_timing:
            from fxai.research.decision_timing import TIMING_PROMPT
            prompt += "\n" + TIMING_PROMPT
        if not a.disable_core_memory and os.environ.get("FXAI_DISABLE_CORE_MEMORY") != "1":
            from fxai.research.trader_core_memory import CoreMemory, causal_bank
            cutoff = (data.iloc[config.start_index]["timestamp"] + STEP).isoformat()
            selection_digest = file_sha256(paths["selection_candles"])
            experience_memories = causal_bank(experience_memories, ROOT / "research" / "trader_replays", cutoff,
                                              research_digest=research_digest, selection_digest=selection_digest)
            def learn(learning_prompt, payload):
                response = generate_json_with_usage(learning_prompt, json.dumps(payload, ensure_ascii=False, allow_nan=False), llm)
                usage.append({"purpose": "core_learning", "model": response.model, "usage": response.usage})
                return response.payload
            core = CoreMemory(ROOT / "research" / "trader_core_memory", cutoff, experience_memories, learn,
                              scope=f"AUDJPY:{research_digest}:{selection_digest}:{llm.model}:bank={not a.disable_experience_bank}",
                              max_calls=a.max_api_calls + 1)
            print(f"Core memory: {core.initial_task_count} tasks, {len(experience_memories)} causal experiences; learning budget {core.max_calls}", flush=True)
        def decide(packet):
            if minute_monitor:
                monitor = packet.get("minute_monitor") or {}
                print("Wake " + str(packet["known_at"]) + ": " + json.dumps(monitor, ensure_ascii=True), flush=True)
            if core is not None:
                try:
                    packet = core.prepare(packet)
                except Exception as exc:
                    core.errors.append({"known_at": packet.get("known_at"), "stage": "prepare", "error_type": type(exc).__name__})
            result = generate_json_with_usage(prompt, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
            usage.append({"purpose": "decision", "model": result.model, "usage": result.usage})
            count = sum(u["purpose"] == "decision" for u in usage)
            action = result.payload.get("action")
            message = (f"Decision {count}/{a.max_api_calls} at {packet['known_at']}: "
                       f"{action} @ mid {packet['current_mid']:.3f} "
                       f"(spread {packet['spread_pips']:.1f}p)")
            print(message.encode("cp932", errors="replace").decode("cp932"), flush=True)
            if minute_monitor:
                from fxai.research.minute_monitor import validate_watch_plan
                raw_plan = result.payload.get("watch_plan")
                try:
                    plan = validate_watch_plan(raw_plan, packet["current_mid"])
                    status = "valid"
                except ValueError as exc:
                    plan = raw_plan
                    status = "invalid: " + str(exc)
                line = "Watch plan (" + status + "): " + json.dumps(plan, ensure_ascii=False)
                print(line.encode("cp932", errors="replace").decode("cp932"), flush=True)
                review_line = "Plan review: " + json.dumps(result.payload.get("plan_review"), ensure_ascii=False)
                print(review_line.encode("cp932", errors="replace").decode("cp932"), flush=True)
            if core is not None:
                try:
                    core.record_decision(packet["known_at"], result.payload)
                except Exception as exc:
                    core.errors.append({"known_at": packet.get("known_at"), "stage": "record_decision", "error_type": type(exc).__name__})
            return result.payload
        if a.max_reflection_calls:
            def reflect(packet):
                message = f"Post-trade review at {packet['known_at']}"
                print(message.encode("cp932", errors="replace").decode("cp932"), flush=True)
                result = generate_json_with_usage(REFLECTION_PROMPT, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
                usage.append({"purpose": "reflection", "model": result.model, "usage": result.usage})
                return result.payload
    else:
        def decide(packet):
            raw = smoke_decision(packet)
            if minute_monitor:
                mid = packet["current_mid"]
                raw["watch_plan"] = {"above_price": mid+.05, "below_price": mid-.05, "above_reason": "Smoke", "below_reason": "Smoke", "reason": "Smoke"}
            return raw
    result = replay(data, decide, config, reflect=reflect, experience_memories=experience_memories, minute_candles=minute_candles)
    if core is not None:
        try:
            result["core_memory"] = core.finish(result)
        except Exception as exc:
            result["core_memory"] = {"enabled": True, "run_id": core.run_id, "errors": core.errors + [{"stage": "finish", "error_type": type(exc).__name__}], "learning_history": core.history, "applications": list(core.decisions.values())}
        print(f"Core learning: {core.calls}/{core.max_calls} requests, {len(core.tasks)} tasks, {len(core.errors)} errors", flush=True)
    else:
        result["core_memory"] = {"enabled": False}
    result.update(data_role=a.data_role, research_candles_sha256=research_digest,
                  replay_candles_sha256=file_sha256(source), partition_start_index=a.start_index,
                  partition_offset=offset, source=str(source), mode="llm" if a.use_llm else "smoke", llm_usage=usage,
                  model_settings=model_settings, active_opportunity=a.active_opportunity,
                  evidence_probe_trading=a.evidence_probe_trading,
                  winning_playbook_only=a.winning_playbook_only,
                  account_settings={"initial_cash": a.initial_cash, "units": a.units,
                                    "max_drawdown_yen": a.max_drawdown_yen,
                                    "max_risk_pips": a.max_risk_pips},
                  experience_bank={"enabled": not a.disable_experience_bank,
                                   "memory_count": len(experience_memories)})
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
    if minute_monitor:
        print("Minute monitoring:", json.dumps(result["minute_monitor"]), flush=True)
    print("Decision gate diagnostics:")
    print(json.dumps(result["decision_gate"], indent=2))
    if result["calls"] == 0:
        print("No decision attempted; inspect scheduled bars and context readiness. This is not a model WAIT.")
    print(f"Decisions attempted: {result['calls']}; stopped: {result['stopped']}; mode: {result['mode']}")
    print(f"Reflection attempts: {result['reflection_calls']}; completed: {result['completed_self_reviews']}")
    if result["trades"]:
        print("Trade summary:")
        def price_text(value):
            return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"
        for trade in result["trades"]:
            side = "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else "UNKNOWN"
            pnl = trade.get("pnl_yen", 0.0)
            pips = pnl / a.units / 0.01 if a.units else 0.0
            print(
                f"- {side} entry {price_text(trade.get('entry_price'))} -> "
                f"exit {price_text(trade.get('exit_price'))} "
                f"({pips:+.1f}p, {pnl:+.0f} yen, {trade.get('exit_reason')})",
                flush=True,
            )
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
