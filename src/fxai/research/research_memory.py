"""Frozen research hypotheses re-evaluated only on original research candles."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from fxai.research import autonomous_market_study as auto, landmark_study as land
from fxai.research.market_path import PATH_POLICY, EPS
from fxai.research.partitions import file_sha256
from fxai.research.trader_replay import PIP, STEP, prepare_candles

POLICY = "frozen_autonomous_research_v1"
WARNING = ("Exploratory reused historical data, not calibrated probabilities or trading rules. "
           "Nonreplication is not proof of the opposite. Midpoint paths are not executable returns. "
           "Overlapping sensitivity is dependent. Landmark anchor is original forecast close, not fill or PnL; "
           "trade-selected anchors differ from historical sampling. Overshoot changes distance to origin; "
           "session, elapsed time and overshoot are not matched in landmark studies.")


def compact(result):
    return {label:{p:{"matched_events":r["matched_event_n"],"matched_controls":r["matched_control_n"],
                      "months":len(r["monthly"]),"matched":r["matched"],
                      **({"raw_event_adverse_p90":r["raw_event_adverse_p90"]} if "raw_event_adverse_p90" in r else {})}
                   for p,r in result[label].items()}
            for label in ("primary","overlapping_sensitivity")}


def build_snapshot(candles,digest,report_paths):
    data = prepare_candles(candles)
    cutoff = (data.iloc[-1]["timestamp"]+STEP).isoformat()
    specs = {"endpoint":{},"landmark":{}}
    sources = []
    for path in sorted(set(report_paths)):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("research_candles_sha256")!=digest:
            continue
        if raw.get("data_role")!="research" or raw.get("mode")!="llm" or raw.get("known_at")!=cutoff:
            raise ValueError("Invalid research report provenance")
        family = {auto.POLICY:"endpoint",land.POLICY:"landmark"}.get(raw.get("policy"))
        if family is None:
            raise ValueError("Unknown research report policy")
        for e in raw["rounds"]:
            if e.get("status")!="evaluated":
                continue
            r = e["result"]
            if family=="endpoint":
                h = auto.validate(r["hypothesis"])
                fp = auto.fingerprint(h)
                q = None
                if "path_study" in r:
                    if r["path_study"]["policy"]!=PATH_POLICY:
                        raise ValueError("Unknown path policy")
                    q = auto.validate_path_question(r["path_study"]["question"])
            else:
                h = r["hypothesis"]
                fp = land.fingerprint(h)
                q = r["question"]
                h,_ = land.validate({"hypothesis":h,"review":None},[{"fingerprint":fp}],q,None)
            if fp!=r["fingerprint"] or fp in specs[family]:
                raise ValueError("Duplicate or invalid research fingerprint")
            specs[family][fp] = (h,q)
        sources.append({"name":path.name,"sha256":file_sha256(path),"family":family})
    if not specs["endpoint"] or not specs["landmark"]:
        raise ValueError("Both paid research report families required")
    if len(specs["endpoint"])>30 or len(specs["landmark"])>10:
        raise ValueError("Research family cap exceeded")
    records = []
    researcher = auto.Research(data)
    for fp,(h,q) in specs["endpoint"].items():
        r = researcher.evaluate(h,q)
        rec = {"family":"endpoint","fingerprint":fp,"hypothesis":{k:v for k,v in h.items() if k!="rationale"},
               "status":r["status"],"reasons":r["reasons"],**compact(r)}
        if q is not None:
            p = r["path_study"]
            rec["path"] = {"question":{k:v for k,v in q.items() if k!="rationale"},
                           "evidence":p["evidence"],**compact(p)}
        records.append(rec)
    fs = land.frames(data)
    for fp,(h,q) in specs["landmark"].items():
        r = land.evaluate(fs,h,q)
        records.append({"family":"landmark","fingerprint":fp,"hypothesis":{k:v for k,v in h.items() if k!="rationale"},
                        "question":q,"evidence":r["evidence"],**compact(r)})
    return {"policy":POLICY,"known_at":cutoff,"research_candles_sha256":digest,
            "sources":sources,"records":records,"warning":WARNING}


def hit(state,rule):
    key,op,threshold = rule
    value = state.get(key)
    if value is None or pd.isna(value):
        return False
    if op=="eq":
        return bool(value==threshold)
    if not np.isfinite(value):
        return False
    return bool(value>=threshold if op=="ge" else value<=threshold)


def landmark_state(data,context,i,position):
    if not position:
        return None
    origin = position["original_decision"]["origin_index"]
    elapsed = i-origin
    if not 1<=elapsed<=land.WAIT_BARS or origin<95:
        return None
    if not data["timestamp"].iloc[origin-95:i+1].diff().iloc[1:].eq(STEP).all():
        return None
    old,current = context.iloc[origin],context.iloc[i]
    if not old["context_ready"] or not current["context_ready"]:
        return None
    c = data["close_mid"].iloc[origin:i+1].to_numpy()
    moves = (c[1:]-c[0])/PIP
    reached = np.flatnonzero(np.abs(moves)>=10-EPS)
    if not len(reached) or reached[0]!=elapsed-1:
        return None
    sign = 1 if moves[-1]>0 else -1
    direction = "up" if sign>0 else "down"
    regime = current["market_regime"]
    alignment = ("aligned" if regime==direction else "range_mixed" if regime in ("range","mixed")
                 else "opposed" if regime in ("up","down") else "transition")
    return {"direction":direction,"alignment":alignment,"elapsed_bars":elapsed,"arrival_pips":abs(moves[-1]),
            "signed_momentum":sign*current["momentum_4"],
            "signed_acceleration":sign*current["momentum_change_4"],
            "momentum_delta":sign*(current["momentum_4"]-old["momentum_4"]),
            "signed_rsi_change":sign*current["rsi_change"],
            "signed_body_balance":sign*current["body_balance"],
            "adverse_wick_ratio":current["upper_wick_ratio" if sign>0 else "lower_wick_ratio"]}


def recall(snapshot,data,context,i,position,horizon=None):
    known = data.iloc[i]["timestamp"]+STEP
    if snapshot.get("policy")!=POLICY or pd.Timestamp(snapshot["known_at"])>known:
        raise ValueError("Research memory not available at this time")
    current = context.iloc[i]
    result = {"known_at":snapshot["known_at"],"endpoint":[],"landmark":[],"observed_landmark":None,
              "endpoint_matching_count":0,"landmark_matching_count":0}
    if (i<95 or not current["context_ready"] or current["regime_volatility"] not in ("low","normal","high")
        or not data["timestamp"].iloc[i-95:i+1].diff().iloc[1:].eq(STEP).all()):
        return result
    state = landmark_state(data,context,i,position)
    if state is not None:
        result["observed_landmark"] = {"direction":state["direction"],"alignment":state["alignment"],
                                      "elapsed_bars":state["elapsed_bars"],"arrival_pips":float(state["arrival_pips"]),
                                      "relative_to_position":"favorable" if (state["direction"]=="up")== (position["side"]==1) else "adverse"}
    for r in snapshot["records"]:
        h = r["hypothesis"]
        if r["family"]=="endpoint":
            if current["market_regime"] not in auto.SCOPES[h["scope"]]:
                continue
            if h["base"]!="any" and not hit(current,auto.ATOMS[h["base"]]):
                continue
            if all(hit(current,auto.ATOMS[k]) for k in h["conditions"]):
                result["endpoint"].append(r)
        elif state is not None and (h["scope"]=="all" or h["scope"]==state["alignment"]) and hit(state,land.ATOMS[h["condition"]]):
            result["landmark"].append(r)
    result["endpoint"].sort(key=lambda r:(abs(r["hypothesis"]["horizon_bars"]-(horizon or 8)),
        -len(r["hypothesis"]["conditions"]),r["hypothesis"]["base"]=="any",r["fingerprint"]))
    result["landmark"].sort(key=lambda r:(r["hypothesis"]["scope"]=="all",
        abs(r["hypothesis"]["horizon_bars"]-(horizon or 8)),r["fingerprint"]))
    for k in ("endpoint","landmark"):
        result[k+"_matching_count"] = len(result[k])
        result[k] = result[k][:6]
    return result
