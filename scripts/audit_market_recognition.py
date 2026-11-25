"""Offline audit of existing market recognition; research partition only."""
from pathlib import Path
import argparse
import sys
import json
import html

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.market_context import build_market_context

COLORS = {"up":"#15803d","down":"#dc2626","range":"#64748b","mixed":"#d97706","transition_candidate":"#9333ea","unknown":"#cbd5e1"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--windows", type=int, default=12)
    p.add_argument("--bars", type=int, default=960)
    a = p.parse_args()
    if not 2 <= a.windows <= 24 or not 96 <= a.bars <= 2000:
        p.error("windows 2..24, bars 96..2000")
    source = load_partition_manifest(a.split_manifest)["research_candles"]
    data = pd.read_parquet(source).sort_values("timestamp").reset_index(drop=True)
    ctx = build_market_context(data)
    first = 480
    last = len(data)-a.bars
    if last-first < (a.windows-1)*a.bars:
        p.error("Not enough data for non-overlapping windows")
    starts = [first+(last-first)*j//(a.windows-1) for j in range(a.windows)]
    fields = ["regime_long","regime_medium","regime_short","market_regime","market_phase"]
    out = ROOT/"research"/"market_recognition_audit"
    out.mkdir(parents=True, exist_ok=True)
    report = {"source_sha256":file_sha256(source),"data_role":"research","bars":len(data),"windows":starts,"counts":{},"changes":{}}
    for f in fields:
        s = ctx[f]
        report["counts"][f] = {str(k):int(v) for k,v in s.value_counts().items()}
        report["changes"][f] = int(s.ne(s.shift()).iloc[1:].sum())
    pages = ["<!doctype html><meta charset='utf-8'><title>Market recognition audit</title><style>body{font:15px Arial;margin:24px;color:#172033}svg{width:100%;max-width:1300px;border:1px solid #ddd}section{margin-bottom:32px}small{color:#475569}</style><h1>AUD/JPY baseline recognition audit</h1><p>Research only. Equally spaced, non-overlapping windows; observed M15 bars, not calendar time. Colors are baseline labels, not ground truth. Each candle and label is available only at its close.</p>"]
    pages.append("<p>"+ " ".join(f"<span style='color:{v}'>{k}</span>" for k,v in COLORS.items())+"</p>")
    for start in starts:
        d = data.iloc[start:start+a.bars]
        c = ctx.iloc[start:start+a.bars]
        lo,hi = float(d.low_mid.min()),float(d.high_mid.max())
        span = max(hi-lo,1e-9)
        x = lambda j: 120+1000*(j+.5)/len(d)
        y = lambda price: 20+240*(hi-price)/span
        w = 1000/len(d)
        parts = ['<svg viewBox="0 0 1140 405" xmlns="http://www.w3.org/2000/svg">']
        for k in range(5):
            yy=20+60*k
            parts.append(f'<path d="M120 {yy} H1120" stroke="#ddd"/><text x="10" y="{yy+4}" font-size="12">{hi-span*k/4:.3f}</text>')
        for j,r in enumerate(d.itertuples()):
            color=COLORS["up" if r.close_mid>=r.open_mid else "down"]
            xx=x(j)
            parts.append(f'<path d="M{xx:.2f} {y(r.high_mid):.2f} V{y(r.low_mid):.2f}" stroke="{color}" stroke-width=".7"/><rect x="{xx-w*.35:.2f}" y="{min(y(r.open_mid),y(r.close_mid)):.2f}" width="{w*.7:.2f}" height="{max(.5,abs(y(r.open_mid)-y(r.close_mid))):.2f}" fill="{color}"/>')
        for k,f in enumerate(fields):
            yy=275+24*k
            parts.append(f'<text x="5" y="{yy+13}" font-size="12">{f}</text>')
            for j,v in enumerate(c[f]):
                color=COLORS.get(v,{"continuation":"#0891b2","countertrend":"#ea580c","weakening":"#eab308","resumption_candidate":"#2563eb","structure_break_candidate":"#9333ea"}.get(v,"#cbd5e1"))
                parts.append(f'<rect x="{120+w*j:.3f}" y="{yy}" width="{w:.3f}" height="17" fill="{color}"><title>{html.escape(str(d.timestamp.iloc[j]))} {html.escape(str(v))}</title></rect>')
        parts.append("</svg>")
        pages.append(f"<section><h2>Index {start}: {html.escape(str(d.timestamp.iloc[0]))} — {html.escape(str(d.timestamp.iloc[-1]))}</h2>"+ "".join(parts)+"</section>")
    pages.append("<p>Phase colors: cyan continuation; orange countertrend; yellow weakening; blue resumption; purple structure break / transition; gray uncertain or range.</p>")
    (out/"baseline.html").write_text("\n".join(pages),encoding="utf-8")
    (out/"baseline.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Saved:",out/"baseline.html")
    print("Saved:",out/"baseline.json")

if __name__ == "__main__":
    main()
