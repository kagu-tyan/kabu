"""Opt-in bounded research loop, no trading and no selection/final analysis."""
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
from fxai.research.autonomous_market_study import POLICY, WORKFLOW, ATOMS, SCOPES, BASES, PATH_PROMPT, Research, validate, fingerprint, brief, shortlist, validate_path_response
from fxai.research.market_path import QUESTIONS, PATH_POLICY
from fxai.research.market_study import POLICY as BASELINE_POLICY
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.trader_replay import prepare_candles, STEP

MAX_DATASET_EXPERIMENTS = 30


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", required=True, type=Path)
    p.add_argument("--baseline-report", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--use-llm", action="store_true")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    p.add_argument("--max-completion-tokens", type=int, default=4096)
    a = p.parse_args()
    if not 1 <= a.rounds <= 10 or not 1 <= a.max_completion_tokens <= 8192:
        p.error("Require 1..10 rounds and 1..8192 completion tokens")
    if a.reasoning_effort and not a.use_llm:
        p.error("Reasoning effort requires --use-llm")
    if not a.use_llm and a.rounds > 3:
        p.error("Offline smoke supports at most three rounds")
    source = load_partition_manifest(a.split_manifest)["research_candles"]
    digest = file_sha256(source)
    baseline = json.loads(a.baseline_report.read_text(encoding="utf-8"))
    if baseline.get("policy") != BASELINE_POLICY or baseline.get("data_role") != "research" or baseline.get("research_candles_sha256") != digest:
        p.error("Baseline report must match research data hash and study policy")
    baseline_memory = []
    for row in baseline["results"]:
        baseline_memory.append({"hypothesis": row["hypothesis"], "horizon_bars": row["horizon_bars"],
                                "evidence": row["evidence"],
                                "primary": {name: {"matched_events": v["matched_event_n"],
                                    "difference": v["matched"]["difference"] if v["matched"] else None}
                                    for name,v in row["periods"].items()},
                                "sensitivity": {name: {"matched_events": v["matched_event_n"],
                                    "difference": v["matched"]["difference"] if v["matched"] else None}
                                    for name,v in row["all_anchor_sensitivity"].items()}})
    data = prepare_candles(pd.read_parquet(source))
    known = (data.iloc[-1]["timestamp"]+STEP).isoformat()
    mode = "llm" if a.use_llm else "smoke"
    out = ROOT / "research" / ("autonomous_market_studies" if a.use_llm else "autonomous_market_study_smoke")
    out.mkdir(parents=True, exist_ok=True)
    history, reviews = {}, []
    # Prevent concurrent processes from bypassing the dataset cap.
    lock = out / (digest + ".lock")
    with lock.open("x", encoding="utf-8") as handle:
        handle.write("Research running. Remove only after confirming no process is running.")
    try:
        # Recheck history under lock, to avoid a stale concurrent snapshot.
        if a.use_llm:
            for path in sorted(out.glob("*.json")):
                old = json.loads(path.read_text(encoding="utf-8"))
                if (old.get("policy"), old.get("data_role"), old.get("research_candles_sha256"), old.get("mode"), old.get("known_at")) != (POLICY, "research", digest, mode, known):
                    continue
                for event in old["rounds"]:
                    if event.get("review"):
                        reviews.append(event["review"])
                    if event.get("status") == "evaluated":
                        r = event["result"]
                        if fingerprint(validate(r["hypothesis"])) != r["fingerprint"]:
                            raise ValueError("Invalid stored hypothesis fingerprint")
                        history[r["fingerprint"]] = brief(r)
        if a.use_llm and len(history) >= MAX_DATASET_EXPERIMENTS:
            p.error("Dataset exploration limit reached; independent validation is required")
        llm = replace(LLMConfig.from_env(), reasoning_effort=a.reasoning_effort,
                      max_completion_tokens=a.max_completion_tokens) if a.use_llm else None
        report = {"policy": POLICY, "workflow": WORKFLOW, "path_policy": PATH_POLICY, "data_role": "research", "mode": mode,
                  "research_candles_sha256": digest, "baseline_report_sha256": file_sha256(a.baseline_report),
                  "known_at": known, "rounds": [], "prior_experiments": len(history),
                  "model_settings": {"model": llm.model, "reasoning_effort": llm.reasoning_effort,
                                     "max_completion_tokens": llm.max_completion_tokens} if llm else None,
                  "warning": "Exploratory repeated research data; not independent validation. Never import into earlier replay or automatically trade."}
        dest = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
        def save():
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(dest)
        save()
        research = Research(data)
        print("Observing eligible market states and matched sample support (no API calls)...", flush=True)
        observation = research.observe()
        report["observation"] = observation
        print(f"Support-feasible comparisons: {len(observation['candidates'])}", flush=True)
        save()
        # Reserve comparisons already explored in the fixed baseline, even if rejected.
        baseline_keys = set()
        for h in (4,8,16):
            for base, conditions in (("any", ["break_low"]), ("break_low", ["strong_down"])):
                baseline_keys.add(fingerprint({"scope":"range_mixed","base":base,"conditions":conditions,"horizon_bars":h}))
        for i in range(a.rounds):
            if a.use_llm and len(history) >= MAX_DATASET_EXPERIMENTS:
                break
            catalog = shortlist(observation, set(history) | baseline_keys)
            if not catalog:
                print("No remaining support-feasible comparison; stopping without another model call.", flush=True)
                break
            previous = next(reversed(history.values()), None) if history else None
            event = {"round": i+1, "status": "attempt_started",
                     "offered_fingerprints": [c["fingerprint"] for c in catalog],
                     "previous_result_fingerprint": previous["fingerprint"] if previous else None}
            report["rounds"].append(event)
            save()
            stage = "proposal"
            try:
                if llm:
                    packet = {"scope": SCOPES, "base": BASES, "conditions": ATOMS, "horizons": [4,8,16],
                              "observation": [{"scope": r["scope"], "base": r["base"], "horizon_bars": r["horizon_bars"],
                                               "periods": {p: {"primary": v["primary"], "all_anchors": v["all_anchors"]} for p,v in r["periods"].items()}}
                                              for r in observation["overview"]],
                              "candidate_catalog": catalog, "previous_result": previous,
                              "prior_interpretations": reviews[-5:],
                              "baseline_research": baseline_memory,
                              "prior_research": [{k:v for k,v in r.items() if k != "path_study"} for r in list(history.values())[-12:]],
                              "recent_path_research": [{"fingerprint":r["fingerprint"],"hypothesis":r["hypothesis"],
                                  "question":r["path_study"]["question"],"evidence":r["path_study"]["evidence"],
                                  "primary":{p:v["question_values"] for p,v in r["path_study"]["primary"].items()}}
                                  for r in list(history.values())[-6:] if "path_study" in r],
                              "path_questions": QUESTIONS,
                              "tested_comparisons": [{"scope": r["hypothesis"]["scope"], "base": r["hypothesis"]["base"],
                                 "conditions": r["hypothesis"]["conditions"], "horizon_bars": r["hypothesis"]["horizon_bars"]} for r in history.values()],
                              "remaining_dataset_experiments": MAX_DATASET_EXPERIMENTS-len(history)}
                    response = generate_json_with_usage(PATH_PROMPT, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
                    event["usage"] = response.usage
                    event["model"] = response.model
                    raw = response.payload
                else:
                    c = catalog[0]
                    raw = {"hypothesis": {**{k: c[k] for k in ("scope", "base", "conditions", "horizon_bars")},
                                          "direction": "down", "rationale": "Offline support plumbing check, not a research recommendation."},
                           "path_question": {"metric":list(QUESTIONS)[i], "expected_difference":"higher", "rationale":"Synthetic path plumbing check."},
                           "review": {k: "Synthetic smoke review only." for k in ("finding", "possible_explanation", "uncertainty", "next_question")} if previous else None}
                stage = "validation"
                h, review, question = validate_path_response(raw, previous, catalog)
                event["path_question"] = question
                if review:
                    event["review"] = review
                    reviews.append(review)
                    print("  Previous study review: " + review["finding"], flush=True)
                    print("  Possible explanation (unverified): " + review["possible_explanation"], flush=True)
                    print("  Next question: " + review["next_question"], flush=True)
                key = fingerprint(h)
                event["hypothesis"] = h
                if key in history or key in baseline_keys:
                    event["status"] = "duplicate"
                else:
                    stage = "evaluation"
                    result = research.evaluate(h, question)
                    event.update(status="evaluated", result=result)
                    history[key] = brief(result)
                print(f"Round {i+1}: {h['scope']} / {h['base']} / {h['conditions']} / {h['direction']} / {h['horizon_bars']} bars", flush=True)
                if event["status"] == "evaluated":
                    print(f"  {result['status']}: {', '.join(result['reasons']) or 'passed provisional screen'}", flush=True)
                    for label in ("primary", "overlapping_sensitivity"):
                        for period, stats in result[label].items():
                            m = stats["matched"]
                            delta = (f"{h['direction']}_delta={100*m['difference'][h['direction']]:+.1f}pp "
                                     f"return_delta={m['difference']['return_pips']:+.2f}pips") if m else "no match"
                            print(f"    {label}/{period}: matched={stats['matched_event_n']} controls={stats['matched_control_n']} {delta}", flush=True)
                    path = result["path_study"]
                    metric = question["metric"]
                    print(f"  Path: {metric} / {question['expected_difference']} / {path['evidence']['status']}", flush=True)
                    for label in ("primary","overlapping_sensitivity"):
                        for period, stats in path[label].items():
                            m = stats["matched"]
                            if not m:
                                print(f"    path/{label}/{period}: no match", flush=True)
                                continue
                            e,c = m["event"],m["control"]
                            detail = stats["raw_matched_event"]
                            timing = detail["timing_bars"]["first_favorable_bar"]["p50"]
                            print(f"    path/{label}/{period}: event={100*e[metric]:.1f}% control={100*c[metric]:.1f}% delta={100*m['difference'][metric]:+.1f}pp", flush=True)
                            print(f"      favorable/adverse first={100*e['favorable_first_10']:.1f}%/{100*e['adverse_first_10']:.1f}% ambiguous={100*e['same_bar_both_10']:.1f}% neither={100*e['neither_10']:.1f}% median_favorable_bar={timing} adverse_p90={detail['excursions_pips']['adverse_excursion']['p90']:.1f}pips", flush=True)
                            print(f"      close10_n={detail['close10_n']} after_close10={detail['after_close10']}", flush=True)
                else:
                    print("  duplicate; skipped", flush=True)
            except Exception as exc:
                event.update(status="error", stage=stage, error_type=type(exc).__name__)
                print(f"Round {i+1}: error ({stage}, {type(exc).__name__})", flush=True)
                save()
                # Stop on infrastructure/evaluation errors; invalid proposals consume a round.
                if stage != "validation":
                    print(f"Saved: {dest}")
                    return 1
            save()
        print(f"Mode: {mode}; rounds: {len(report['rounds'])}; unique autonomous experiments: {len(history)}")
        print("Reviews this run: " + str(sum("review" in e for e in report["rounds"])))
        print(f"Saved: {dest}")
        return 0
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
