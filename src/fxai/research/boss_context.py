"""Presentation-only context compaction and auditable physics interpretation."""
from __future__ import annotations

from copy import deepcopy
import json

REVIEW_PROMPT = """【研究知識の活用記録】
全判断（WAIT/HOLD/EXITも含む）に boss_review を返せ。以下3項目それぞれについて、提供された現在の数値をどう解釈し、今回の判断のどの部分に影響したかを短い日本語で記録する。採用は義務ではない。使わなければ ignored とし理由を述べ、欠損なら unavailable とせよ。既存の判断内容を変える必要はない。
boss_review: {"reach":{"use":"used|ignored|unavailable","reason":"..."},"activity":{"use":"used|ignored|unavailable","reason":"..."},"v1_motion":{"use":"used|ignored|unavailable","reason":"..."}}
reachはReach/Clock、activityはForecastTravel/ClockTravel/ActivityRatio、v1_motionは運動・構造の診断。各reasonは400文字以内。到達確率を方向確率と混同しない。数値が判断の根拠でないなら正直に ignored とする。"""

OUTCOME_FIELDS = ("type","classification","actual_midpoint_pips","buy_pnl_pips","sell_pnl_pips",
                  "side","pnl_yen","pnl_pips","exit_reason","actual_exit_pips","original_horizon_signed_direction_pips")
MEMORY_FIELDS = ("memory_id","known_at","action","outcome_label","distance","forecast")
CONTEXT_FIELDS = ("market_regime","market_phase","regime_volatility","range_location_96","parent_trend",
                  "short_parent_alignment","parent_trade_bias","dow_trend","dow_break",
                  "momentum_4","momentum_16","range_position_96")


def _select(d, fields):
    return {k:deepcopy(d[k]) for k in fields if k in d} if isinstance(d,dict) else {}


def _excerpt(value, n=240):
    if isinstance(value,str):
        return value if len(value)<=n else value[:n]+"…"
    return None


def _outcome(d):
    if not isinstance(d,dict):return None
    # Never copy nested hypothetical paths as factual results. Preserve scalar stop-shadow summary.
    o=_select(d,OUTCOME_FIELDS)
    shadow=d.get("initial_stop_shadow")
    if isinstance(shadow,dict):
        o["initial_stop_shadow_scalar"]={k:v for k,v in shadow.items() if isinstance(v,(str,int,float,bool)) or v is None}
        o["initial_stop_shadow_scalar"]={k:_excerpt(v,160) if isinstance(v,str) else v for k,v in o["initial_stop_shadow_scalar"].items()}
    return o


def _memory(d,labels):
    o=_select(d,MEMORY_FIELDS);o["groups"]=labels
    o["context"]=_select(d.get("context"),CONTEXT_FIELDS)
    for key in ("market_read","reason"):
        if key in d:o[key]=_excerpt(d[key])
    if "outcome" in d:o["outcome"]=_outcome(d.get("outcome"))
    return o


def _decision(d):
    if not isinstance(d,dict):return d
    o=_select(d,("action","known_at","origin_mid","forecast","plan","protective_price","paper_action"))
    for k in ("market_read","reason","difference_from_expectation","learning_update","updated_expectation"):
        if k in d:o[k]=_excerpt(d[k])
    if "boss_review" in d:
        review=d["boss_review"]
        if isinstance(review,dict):
            o["boss_review"]={k:{"use":v.get("use"),"reason":_excerpt(v.get("reason"),160)} for k,v in review.items() if isinstance(v,dict)}
    return o


def compact_packet(packet):
    """Preserve raw current market, physics, account, stats; dedup only historical examples."""
    p=deepcopy(packet)
    bank=p.get("past_trader_experience")
    if isinstance(bank,dict):
        groups=("similar","winning_playbooks","loss_warnings")
        chosen={};members={}
        counts={}
        # Keep 4 nearest and 2 examples from each win/loss group; independent aggregate stats remain unchanged.
        for group,limit in zip(groups,(4,2,2)):
            rows=bank.pop(group,[])
            rows=rows if isinstance(rows,list) else []
            counts[group]=len(rows)
            for i,d in enumerate(rows[:limit]):
                if not isinstance(d,dict):continue
                key=d.get("memory_id") or f"{group}:{i}"
                chosen.setdefault(key,d);members.setdefault(key,[]).append(group)
        bank["unique_examples"]=[_memory(d,members[k]) for k,d in chosen.items()]
        bank["original_group_counts"]=counts
        bank["example_note"]="Deduplicated selected examples; aggregate statistics below still use their original populations. Omitted text is not negative evidence."
        ev=bank.get("outcome_evidence")
        if isinstance(ev,dict) and isinstance(ev.get("nearest"),list):
            ev["nearest"]=[{**_select(d,("memory_id","distance","action","outcome_label")),"outcome":_outcome(d.get("outcome"))} for d in ev["nearest"] if isinstance(d,dict)]
    for group in p.get("market_experience",[]):
        if not isinstance(group,dict):continue
        rows=group.get("similar_cases",[])
        if isinstance(rows,list):
            group["similar_cases"]=[{**_select(d,("at","known_at","return_pips","up_excursion_pips","down_excursion_pips","distance")),"context":_select(d.get("context"),CONTEXT_FIELDS)} for d in rows[:2] if isinstance(d,dict)]
    if isinstance(p.get("recent_thoughts"),list):p["recent_thoughts"]=[_decision(d) for d in p["recent_thoughts"][-4:]]
    pos=p.get("position")
    if isinstance(pos,dict):
        if isinstance(pos.get("reviews"),list):pos["reviews"]=[_decision(d) for d in pos["reviews"][-4:]]
        # Retain the immutable original plan and entry entirely, as management is important.
    return p


def encode(d):
    return json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def input_audit(prompt,before,after):
    def size(s):return {"chars":len(s),"utf8_bytes":len(s.encode("utf-8"))}
    def sections(p):return {k:size(encode(v)) for k,v in p.items()}
    a,b=sections(before),sections(after)
    fields={k:{"before":a[k],"after":b.get(k,{"chars":0,"utf8_bytes":0})} for k in a}
    return {"system_prompt":size(prompt),"packet_before":size(encode(before)),
            "packet_after":size(encode(after)),"fields":fields,
            "note":"UTF-8 bytes and characters, not per-field API tokens. API reports actual total prompt tokens separately."}


def physics_review(raw,physics):
    """Never override a valid trading action. Record missing/invalid review as such."""
    raw=raw if isinstance(raw,dict) else {}
    physics=physics or {}
    available=physics.get("activity_status")=="available"
    motion=physics.get("v1_motion_diagnostics") or {}
    evidence={
        "reach":{k:physics[k] for k in ("Reach","Clock") if available and k in physics},
        "activity":{k:physics[k] for k in ("Travel","Eff","ForecastTravel","ClockTravel","ActivityRatio") if k in physics},
        "v1_motion":{k:v for k,v in motion.items() if v is not None},
    }
    reference=physics.get("v1_reference") or {}
    if reference.get("status")=="partial_reference_no_entry_gate":
        evidence["v1_motion"]["reference"]=_select(reference,("candidate_direction","signal_motion_match","backward_weakening","forward_strengthening","pure","structure"))
    proxy=physics.get("long_history_bid_proxy") or {}
    if isinstance(proxy.get("motion"),dict):
        details={k:v for k,v in proxy["motion"].items() if v is not None}
        if details:evidence["v1_motion"]["bid_proxy"]=details
    out={}
    for key,values in evidence.items():
        row=raw.get(key);use=row.get("use") if isinstance(row,dict) else None;reason=row.get("reason") if isinstance(row,dict) else None
        if use not in ("used","ignored","unavailable") or not isinstance(reason,str) or not reason.strip() or len(reason)>400:
            out[key]={"use":"missing_or_invalid","reason":None,"observed":values}
        elif use=="used" and not values:
            out[key]={"use":"inconsistent_unavailable","reason":reason,"observed":values}
        else:
            out[key]={"use":use,"reason":reason,"observed":values}
    return out
