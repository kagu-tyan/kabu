"""Bounded research after an observed milestone; no orders or holdout access."""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
from fxai.research.landmark_study import POLICY, ATOMS, QUESTIONS, PROMPT, frames, catalog, shortlist, validate, evaluate, fingerprint
from fxai.research.autonomous_market_study import POLICY as PRIOR_POLICY, brief
from fxai.research.partitions import load_partition_manifest,file_sha256
from fxai.research.llm import LLMConfig,generate_json_with_usage
from fxai.research.trader_replay import prepare_candles,STEP

MAX_EXPERIMENTS = 10


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",required=True,type=Path)
    p.add_argument("--prior-report",type=Path)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--use-llm",action="store_true")
    p.add_argument("--reasoning-effort",choices=("low","medium","high"))
    p.add_argument("--max-completion-tokens",type=int,default=4096)
    a = p.parse_args()
    if not 1<=a.rounds<=(5 if a.use_llm else 3) or not 1<=a.max_completion_tokens<=8192 or (a.reasoning_effort and not a.use_llm):
        p.error("Invalid bounded research options")
    source = load_partition_manifest(a.split_manifest)["research_candles"]
    digest = file_sha256(source)
    data = prepare_candles(pd.read_parquet(source))
    known = (data.iloc[-1]["timestamp"]+STEP).isoformat()
    prior = []
    if a.prior_report:
        old = json.loads(a.prior_report.read_text(encoding="utf-8"))
        if (old.get("policy"),old.get("data_role"),old.get("research_candles_sha256"),old.get("known_at"),old.get("mode"))!=(PRIOR_POLICY,"research",digest,known,"llm"):
            p.error("Prior report must match paid research data and cutoff")
        prior = [brief(e["result"]) for e in old["rounds"] if e.get("status")=="evaluated"][-5:]
    mode = "llm" if a.use_llm else "smoke"
    out = ROOT/"research"/("landmark_studies" if a.use_llm else "landmark_study_smoke")
    out.mkdir(parents=True,exist_ok=True)
    lock = out/(digest+".lock")
    with lock.open("x",encoding="utf-8") as f:
        f.write("Remove only after confirming no research process is running.")
    try:
        history = {}
        if a.use_llm:
            for path in sorted(out.glob("*.json")):
                old = json.loads(path.read_text(encoding="utf-8"))
                if (old.get("policy"),old.get("data_role"),old.get("research_candles_sha256"),old.get("known_at"),old.get("mode"))!=(POLICY,"research",digest,known,mode):
                    continue
                for e in old["rounds"]:
                    if e.get("status")=="evaluated":
                        r = e["result"]
                        if fingerprint(r["hypothesis"])!=r["fingerprint"]:
                            raise ValueError("Invalid stored fingerprint")
                        history[r["fingerprint"]] = r
        if len(history)>=MAX_EXPERIMENTS:
            p.error("Landmark exploration cap reached; independent validation required")
        llm = replace(LLMConfig.from_env(),reasoning_effort=a.reasoning_effort,max_completion_tokens=a.max_completion_tokens) if a.use_llm else None
        report = {"policy":POLICY,"data_role":"research","research_candles_sha256":digest,"known_at":known,"mode":mode,
                  "prior_report_sha256":file_sha256(a.prior_report) if a.prior_report else None,
                  "prior_experiments":len(history),"rounds":[],
                  "model_settings":{"model":llm.model,"reasoning_effort":llm.reasoning_effort,"max_completion_tokens":llm.max_completion_tokens} if llm else None,
                  "warning":"Separate new exploratory family, same reused research data. No independent validation or executable trading rules."}
        dest = out/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
        def save():
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            tmp.replace(dest)
        save()
        print("Building causal landmark features and separate future labels...",flush=True)
        fs = frames(data)
        candidates = catalog(fs)
        report["catalog"] = candidates
        report["sample_counts"] = {str(h):{p:{"all_anchors":int(f["period"].eq(p).sum()),"primary":int((f["period"].eq(p)&f["primary"]).sum())} for p in ("earlier","later")} for h,(f,_) in fs.items()}
        print("Landmark samples:",report["sample_counts"],flush=True)
        print("Support-feasible comparisons:",len(candidates),flush=True)
        save()
        for i in range(a.rounds):
            if len(history)>=MAX_EXPERIMENTS:
                break
            offered = shortlist(candidates,set(history))
            if not offered:
                print("No remaining support-feasible comparison.",flush=True)
                break
            question = list(QUESTIONS)[len(history)%len(QUESTIONS)]
            previous = next(reversed(history.values()),None)
            event = {"round":i+1,"status":"attempt_started","question":question,"offered_fingerprints":[c["fingerprint"] for c in offered]}
            report["rounds"].append(event)
            save()
            stage = "proposal"
            try:
                if llm:
                    packet = {"question":question,"question_definition":QUESTIONS[question],"conditions":ATOMS,
                              "candidate_catalog":offered,"previous_result":previous,
                              "prior_endpoint_path_research":prior,"tested_comparisons":[r["hypothesis"] for r in history.values()]}
                    response = generate_json_with_usage(PROMPT,json.dumps(packet,ensure_ascii=False,allow_nan=False),llm)
                    raw = response.payload
                    event.update(usage=response.usage,model=response.model)
                else:
                    raw = {"hypothesis":{**{k:offered[0][k] for k in ("scope","condition","horizon_bars")},"expected_difference":"higher","rationale":"Synthetic smoke only."},
                           "review":{k:"Synthetic smoke only." for k in ("finding","possible_explanation","uncertainty","next_question")} if previous else None}
                stage = "validation"
                h,review = validate(raw,offered,question,previous)
                event.update(hypothesis=h,review=review)
                if review:
                    for k in ("finding","possible_explanation","uncertainty","next_question"):
                        print(f"  {k}: {review[k]}",flush=True)
                stage = "evaluation"
                result = evaluate(fs,h,question)
                event.update(status="evaluated",result=result)
                history[result["fingerprint"]] = result
                print(f"Round {i+1}: {h['scope']} / {h['condition']} / {h['horizon_bars']} bars / {question} / {h['expected_difference']}",flush=True)
                print("  Evidence:",result["evidence"],flush=True)
                for label in ("primary","overlapping_sensitivity"):
                    for period,r in result[label].items():
                        m = r["matched"]
                        if not m:
                            print(f"    {label}/{period}: no match",flush=True)
                            continue
                        e,c = m["event"],m["control"]
                        print(f"    {label}/{period}: matched={r['matched_event_n']} controls={r['matched_control_n']} event={100*e[question]:.1f}% control={100*c[question]:.1f}% delta={100*m['difference'][question]:+.1f}pp",flush=True)
                        print(f"      extend/origin/unresolved={100*e['extend_before_origin']:.1f}%/{100*e['origin_before_extend']:.1f}%/{100*e['unresolved_close']:.1f}% giveback={100*e['giveback_10']:.1f}% adverse_p90={r['raw_event_adverse_p90']:.1f}pips",flush=True)
            except Exception as exc:
                event.update(status="error",stage=stage,error_type=type(exc).__name__)
                print(f"Round {i+1}: error ({stage}, {type(exc).__name__})",flush=True)
                save()
                if stage!="validation":
                    print(f"Saved: {dest}",flush=True)
                    return 1
            save()
        print(f"Mode: {mode}; rounds: {len(report['rounds'])}; unique landmark experiments: {len(history)}",flush=True)
        print(f"Saved: {dest}",flush=True)
        return 0
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    raise SystemExit(main())
