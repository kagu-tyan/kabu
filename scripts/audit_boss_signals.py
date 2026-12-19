"""Offline causal BOTH v1 entry-candidate audit + v2.03 reach overlay.

Based on the saved V58/SOURCE45 candidate rules; no LLM, orders, future
exit selection, portfolio simulation or claim of ledger parity.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from fxai.research.boss_physics import M, PIP, design, load_model, samples
from fxai.research.minute_monitor import load_cached_minutes
from fxai.research.partitions import load_partition_manifest, file_sha256


def clean_minutes(raw):
    """Apply SOURCE45's paired-M1 quality filter; timestamps are minute opens."""
    ok = np.ones(len(raw), dtype=bool)
    for side in ("bid", "ask"):
        o, h, l, c, v = [raw[f"{k}_{side}"].to_numpy(float)
                         for k in ("open", "high", "low", "close", "volume")]
        ok &= np.isfinite(np.column_stack([o, h, l, c, v])).all(1)
        ok &= (l > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & (v >= 0)
    ok &= (raw.open_ask >= raw.open_bid) & (raw.close_ask >= raw.close_bid)
    ok &= ~((raw.high_bid == raw.low_bid) & (raw.high_ask == raw.low_ask)
            & (raw.volume_bid == 0) & (raw.volume_ask == 0))
    z = raw.loc[ok].sort_values("timestamp")
    t = pd.to_datetime(z.timestamp, utc=True).to_numpy(dtype="datetime64[ms]").astype("int64") + M
    if np.any(t % M) or np.any(np.diff(t) <= 0):
        raise ValueError("M1 timestamps must be unique and minute-aligned")
    b = pd.DataFrame(dict(Time=t, High=(z.high_bid.to_numpy()+z.high_ask.to_numpy())/2,
                          Low=(z.low_bid.to_numpy()+z.low_ask.to_numpy())/2,
                          Close=(z.close_bid.to_numpy()+z.close_ask.to_numpy())/2,
                          Bid=z.close_bid.to_numpy(), Ask=z.close_ask.to_numpy()))
    return b, int((~ok).sum())


def bars(b, n):
    if n == 1:
        return b.copy()
    g = (b.Time-1)//(n*M)
    x = b.groupby(g).agg(High=("High","max"), Low=("Low","min"), Close=("Close","last"),
                           Count=("Time","size")).reset_index(drop=False)
    x["Time"] = (x.iloc[:,0]+1)*n*M
    return x[x.Count == n].reset_index(drop=True)


def feat(b, n):
    x = bars(b,n)
    w = (x.High-x.Low)/PIP
    v = ((x.High+x.Low)/2).diff()/PIP
    base = w.rolling(60).median().shift(1)
    ok = x.Time.diff().eq(n*M).rolling(60).sum().eq(60)
    return x.assign(BaseWidth=base, Speed=(v/base.replace(0,np.nan)).where(ok),
                    Expansion=(w.diff()/base.replace(0,np.nan)).where(ok),
                    Acceleration=v.diff().where(ok))


def scan(b, start, end):
    """Reconstruct entry-time conditions only, without requiring future exits."""
    x = feat(b,1)
    for n in (5,15):
        x = pd.merge_asof(x,feat(b,n)[["Time","Speed"]].rename(columns={"Speed":f"Speed{n}"}),
                          on="Time",tolerance=n*M,direction="backward")
    t = x.Time.to_numpy()
    c = x.Close.to_numpy()
    spread = ((x.Ask-x.Bid)/PIP).to_numpy()
    base, speed, expansion = [x[k].to_numpy() for k in ("BaseWidth","Speed","Expansion")]
    motion = np.isfinite(x[["Speed","Speed5","Speed15","Acceleration"]]).all(1).to_numpy()
    motion &= (base>0)&(expansion>=.25)&(expansion<.5)&(abs(speed)>=.75)&(abs(speed)<1.5)
    # SOURCE45 evaluates environmental families using the last completed 5m group <= entry - 1m.
    f = bars(b,5)
    r = (f.Close.diff()/PIP).where(f.Time.diff()==5*M)
    lag = r.shift(1)
    turn = (r*lag<0).astype(float).where(r.notna()&lag.notna()&r.ne(0)&lag.ne(0))
    ft = f.Time.to_numpy()
    env = {}
    for label,w,limit in (("1H",12,75),("4H",48,300),("5D",1440,12960)):
        ok = f.Time-f.Time.shift(w)<=limit*M
        minimum = max(8,int(w*.8))
        env["EFF_"+label] = (r.rolling(w,min_periods=minimum).sum().abs()/
                             r.abs().rolling(w,min_periods=minimum).sum().replace(0,np.nan)).where(ok).to_numpy()
        env["TURN_"+label] = turn.rolling(w,min_periods=max(5,int(w*.5))).mean().where(ok).to_numpy()
    align = [np.sign(x.Close.diff(w)).where(x.Time-x.Time.shift(w)<=limit*M).to_numpy()
             for w,limit in ((60,75),(240,300),(1440,4320),(7200,12960))]
    rows = []
    for q in np.flatnonzero(motion & (t+21*M>start) & (t+21*M<=end)):
        entry = int(t[q]+21*M)
        direction = -np.sign(speed[q])
        dt = pd.Timestamp(t[q],unit="ms",tz="UTC")
        row = dict(signal_ms=int(t[q]), entry_ms=entry, direction="BUY" if direction>0 else "SELL",
                   speed=float(speed[q]), expansion=float(expansion[q]), stage="motion")
        rows.append(row)
        # First close following signal is used by original V58 cost screen.
        if q+1>=len(t) or t[q+1]-t[q]!=M or spread[q+1]>2 or (spread[q+1]+.2)/base[q]>=.5:
            row["stage"]="signal_cost_or_gap"; continue
        if dt.weekday()>=5 or (dt.weekday()==4 and dt.hour>=12) or (dt.weekday()==0 and dt.hour<6):
            row["stage"]="session_excluded"; continue
        j = int(np.searchsorted(t,entry))
        if j<31 or j>=len(t) or t[j]!=entry or spread[j]>2 or t[j-1]-t[j-31]!=30*M:
            row["stage"]="entry_cost_or_gap"; continue
        fi = int(np.searchsorted(ft,t[j-1],side="right")-1)
        if fi<12 or ft[fi]-ft[fi-12]!=60*M or t[j-1]-ft[fi]>5*M:
            row["stage"]="environment_missing"; continue
        signed = direction*np.diff(c[j-31:j])/PIP/base[q]
        old,new = signed[:15],signed[15:]
        weak = float(np.maximum(-old,0).sum()-np.maximum(-new,0).sum())
        strong = float(np.maximum(new,0).sum()-np.maximum(old,0).sum())
        pure = weak>0 and strong<=0
        st = [a[q]*direction for a in align]==[-1,-1,1,1]
        e = {key:float(a[fi]) if np.isfinite(a[fi]) else None for key,a in env.items()}
        A = pure and e["EFF_4H"] is not None and e["EFF_4H"]>=.19683749212819948
        B = pure and e["TURN_5D"] is not None and e["TURN_5D"]<=.5035053513648055
        C = pure and e["EFF_1H"] is not None and e["EFF_1H"]>=.345169125214373
        families = int(A or C)+int(B)+int(st)
        row.update(weak=weak,strong=strong,pure=pure,structure=bool(st),A=bool(A),B=bool(B),C=bool(C),
                   family_votes=families, environment=e, stage="v1_candidate" if B and families>=2 else "family_not_met")
    return rows


def overlay(rows,b,model):
    d = samples(b)
    d = d[d.Anchor>=pd.Timestamp(model["cutoff"])]
    if len(d):
        d = d.assign(Reach=np.clip((design(d,True)@np.asarray(model["activity"]))[:,0],0,1))
        anchor = d.Anchor.to_numpy(dtype="datetime64[ms]").astype("int64")
        values = d.Reach.to_numpy()
    else:
        anchor,values = np.array([],dtype=np.int64),np.array([])
    for row in rows:
        if row["stage"]!="v1_candidate":
            continue
        j = np.searchsorted(anchor,row["entry_ms"]-M,side="right")-1
        reach = float(values[j]) if j>=0 and row["entry_ms"]-anchor[j]<=16*M else None
        row["reach"] = reach
        row["reach_anchor_ms"] = int(anchor[j]) if reach is not None else None
        row["stage"] = "v2_excluded" if reach is not None and reach<.4 else "v2_candidate"
    return rows


def attach_ai(rows,audit):
    a = sorted((pd.Timestamp(x["known_at"]).value//10**6,x) for x in audit)
    t = np.array([x[0] for x in a],dtype=np.int64)
    for row in rows:
        j = int(np.searchsorted(t,row["entry_ms"]))
        row["exact_ai_action"] = a[j][1]["action"] if j<len(a) and t[j]==row["entry_ms"] else None
        row["next_ai_delay_minutes"] = float((t[j]-row["entry_ms"])/M) if j<len(a) else None
        row["next_ai_action"] = a[j][1]["action"] if j<len(a) else None
    return rows


def iso(ms):
    return pd.Timestamp(ms,unit="ms",tz="UTC").isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    args=p.parse_args()
    replay=json.loads(args.replay.read_text(encoding="utf-8-sig"))
    paths=load_partition_manifest(args.split_manifest)
    if replay["selection_sha256"]!=file_sha256(paths["selection_candles"]) or replay["model_sha256"]!=file_sha256(args.model):
        p.error("Replay does not match selection data/model hash")
    from fxai.research.trader_replay import prepare_candles, STEP
    selected=prepare_candles(pd.read_parquet(paths["selection_candles"]))
    i,n=replay["start_index"],replay["config"]["bars"]
    if i<0 or n<1 or i+n>len(selected):
        p.error("Replay range outside selection")
    start,end=selected.iloc[i].timestamp,selected.iloc[i+n-1].timestamp+STEP
    model=load_model(args.model)
    if pd.Timestamp(model["cutoff"])>start:
        p.error("Model cutoff after test start")
    raw=load_cached_minutes(start-pd.Timedelta(days=10),end)
    b,removed=clean_minutes(raw)
    if b.empty:
        p.error("No valid minute data")
    rows=attach_ai(overlay(scan(b,start.value//10**6,end.value//10**6),b,model),replay["audit"])
    eligible=[r for r in rows if r["stage"]=="v2_candidate"]
    result=dict(protocol="source45_v58_causal_entry_audit_v1",range=[start.isoformat(),end.isoformat()],
                source="cached Dukascopy paired M1; original V58 2025 tick feed not reproduced",
                warmup_days=10,removed_invalid_or_zero_volume_flat_rows=removed,
                ai_calls=len(replay["audit"]),stages=dict(Counter(r["stage"] for r in rows)),
                v1_candidates=sum(r["stage"] in ("v2_candidate","v2_excluded") for r in rows),
                v2_candidates=len(eligible),v2_uncovered=sum(r["reach"] is None for r in eligible),
                v2_exact_ai_calls=sum(r["exact_ai_action"] is not None for r in eligible),
                v2_exact_same_direction=sum(r["exact_ai_action"]==r["direction"] for r in eligible),
                v2_next_call_within_15m=sum(r["next_ai_delay_minutes"] is not None and r["next_ai_delay_minutes"]<=15 for r in eligible),
                warning="Entry candidates only. No future completeness gate, portfolio overlap/margin, realized returns or claim of original tick-ledger parity. No API calls or orders.")
    for r in rows:
        r["signal_at"]=iso(r["signal_ms"]);r["entry_at"]=iso(r["entry_ms"])
    out=ROOT/"research"/"boss_signal_audits"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    (out/"audit.json").write_text(json.dumps({**result,"events":rows},indent=2,allow_nan=False),encoding="utf-8")
    print("AUDIT",json.dumps(result,ensure_ascii=False,allow_nan=False))
    for r in eligible:
        print("CANDIDATE",r["entry_at"],r["direction"],"Reach",r["reach"],"AI",r["exact_ai_action"],
              "NEXT",r["next_ai_delay_minutes"],r["next_ai_action"])
    print("SAVED",out)


if __name__=="__main__":
    main()
