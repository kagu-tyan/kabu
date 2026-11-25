"""Research-only multiscale structure relationships; descriptive, not predictive."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest,file_sha256
from fxai.research.market_structure import swing_structure
from fxai.research.structure_state import structure_integrity

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",type=Path,required=True)
    a=p.parse_args()
    source=load_partition_manifest(a.split_manifest)["research_candles"]
    d=pd.read_parquet(source).sort_values("timestamp").reset_index(drop=True)
    states={r:structure_integrity(swing_structure(d,r)).integrity for r in (4,16,48,96,192)}
    report={"data_role":"research","source_sha256":file_sha256(source),"bars":len(d),"triples":{}}
    for short,medium,long in ((4,16,96),(4,48,192),(16,48,192)):
        frame=pd.DataFrame({"long":states[long],"medium":states[medium],"short":states[short]})
        known=frame.ne("unknown").all(axis=1)
        f=frame.loc[known]
        counts=f.value_counts()
        pattern=frame.agg("|".join,axis=1)
        prev=pattern.shift()
        transitions=pd.DataFrame({"from":prev,"to":pattern})
        transitions=transitions.loc[known & known.shift(fill_value=False) & pattern.ne(prev)]
        runs=pattern.ne(prev).cumsum()
        durations=pd.DataFrame({"pattern":pattern,"run":runs}).loc[known].groupby(["pattern","run"]).size()
        report["triples"][f"{short}/{medium}/{long}"]={
            "known_bars":int(known.sum()),
            "patterns":[{"long":l,"medium":m,"short":s,"bars":int(n),"median_observed_run_bars":float(durations.loc["|".join((l,m,s))].median())} for (l,m,s),n in counts.items()],
            "transitions":[{"from":x,"to":y,"count":int(n)} for (x,y),n in transitions.value_counts().items()]}
    out=ROOT/"research"/"market_recognition_audit"
    out.mkdir(parents=True,exist_ok=True)
    (out/"structure_relationships.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Saved:",out/"structure_relationships.json")
if __name__=="__main__":
    main()
