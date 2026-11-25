"""Compare causal swing scales on research data only; no API or trading."""
from pathlib import Path
import argparse
import json
import sys
import html
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest,file_sha256
from fxai.research.market_structure import swing_structure
from fxai.research.market_context import build_market_context

def check():
    d=pd.DataFrame({"close_mid":[1,3,2,4,3,5,4,6,5]})
    d["high_mid"]=d.close_mid+.1
    d["low_mid"]=d.close_mid-.1
    s=swing_structure(d,1)
    assert s.iloc[1].pivot_event=="none"
    assert s.iloc[2].pivot_event=="high"
    assert s.iloc[2].pivot_index==1
    assert s.iloc[5].structure=="up"
    down=d.copy()
    down["high_mid"],down["low_mid"],down["close_mid"]=-d.low_mid,-d.high_mid,-d.close_mid
    assert swing_structure(down,1).iloc[5].structure=="down"
    for n in range(1,len(d)+1):
        pd.testing.assert_frame_equal(s.iloc[:n],swing_structure(d.iloc[:n],1))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",type=Path,required=True)
    a=p.parse_args()
    check()
    source=load_partition_manifest(a.split_manifest)["research_candles"]
    d=pd.read_parquet(source).sort_values("timestamp").reset_index(drop=True)
    base=build_market_context(d)
    scales=(4,16,48,96,192)
    results={}
    report={"data_role":"research","source_sha256":file_sha256(source),"bars":len(d),"scales":{},"checks":"passed"}
    for r in scales:
        s=swing_structure(d,r)
        for n in (1000,len(d)//2):
            pd.testing.assert_frame_equal(s.iloc[:n],swing_structure(d.iloc[:n],r))
        results[r]=s
        state=s.structure
        events=s.pivot_event
        report["scales"][str(r)]={"confirmation_delay_observed_bars":r,"counts":{str(k):int(v) for k,v in state.value_counts().items()},"changes":int(state.ne(state.shift()).iloc[1:].sum()),"high_pivots":int(events.isin(["high","both"]).sum()),"low_pivots":int(events.isin(["low","both"]).sum()),"up_state_low_break_bars":int((state.eq("up") & s.break_low).sum()),"down_state_high_break_bars":int((state.eq("down") & s.break_high).sum())}
    colors={"up":"#15803d","down":"#dc2626","mixed":"#d97706","range":"#64748b","unknown":"#cbd5e1","transition_candidate":"#9333ea"}
    pages=["<!doctype html><meta charset='utf-8'><title>Swing scale audit</title><style>body{font:15px Arial;margin:24px}svg{width:100%;max-width:1300px;border:1px solid #ddd}section{margin-bottom:24px}</style><h1>Swing scale comparison</h1><p>Research only. Green up, red down, orange mixed, gray range, pale unknown, purple transition. Pivot markers appear at confirmation time, at the confirmed price. Scales are observed M15 bars, not actual higher timeframe candles. No ground truth implied.</p>"]
    for k in range(12):
        start=480+(len(d)-960-480)*k//11
        end=start+960
        w=d.iloc[start:end]
        hi,lo=float(w.high_mid.max()),float(w.low_mid.min())
        span=max(hi-lo,1e-9)
        x=lambda j:130+1000*(j+.5)/len(w)
        y=lambda v:20+230*(hi-v)/span
        parts=['<svg viewBox="0 0 1150 440" xmlns="http://www.w3.org/2000/svg">']
        for j in range(5):
            yy=20+230*j/4
            parts.append(f'<path d="M130 {yy} H1130" stroke="#ddd"/><text x="5" y="{yy+4}" font-size="12">{hi-span*j/4:.3f}</text>')
        for j,row in enumerate(w.itertuples()):
            color=colors["up" if row.close_mid>=row.open_mid else "down"]
            parts.append(f'<path d="M{x(j):.2f} {y(row.high_mid):.2f} V{y(row.low_mid):.2f}" stroke="{color}" stroke-width=".8"/>')
        tracks=[("baseline",base.market_regime.iloc[start:end])]+[(f"radius {r}",results[r].structure.iloc[start:end]) for r in scales]
        for k2,(label,states) in enumerate(tracks):
            yy=275+25*k2
            parts.append(f'<text x="5" y="{yy+12}" font-size="12">{label}</text>')
            for j,v in enumerate(states):
                parts.append(f'<rect x="{130+1000*j/len(w):.3f}" y="{yy}" width="{1000/len(w):.3f}" height="18" fill="{colors.get(v,"#cbd5e1")}"><title>{html.escape(str(w.timestamp.iloc[j]))} {v}</title></rect>')
        parts.append("</svg>")
        pages.append(f"<section><h2>{html.escape(str(w.timestamp.iloc[0]))} — {html.escape(str(w.timestamp.iloc[-1]))}</h2>"+"".join(parts)+"</section>")
    out=ROOT/"research"/"market_recognition_audit"
    out.mkdir(parents=True,exist_ok=True)
    (out/"swing_scales.html").write_text("\n".join(pages).replace("Pivot markers appear at confirmation time, at the confirmed price. ",""),encoding="utf-8")
    (out/"swing_scales.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Saved:",out)

if __name__=="__main__":
    main()
