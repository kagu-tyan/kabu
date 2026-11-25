"""Offline structural integrity audit."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
from fxai.research.partitions import load_partition_manifest,file_sha256
from fxai.research.market_structure import swing_structure
from fxai.research.structure_state import structure_integrity

def check():
    s=pd.DataFrame({"structure":["up"]*5+["down"],"last_high":[10,10,11,11,11,11],"last_low":[5,5,5,5,4,4],"break_low":[False,True,False,False,False,False],"break_high":[False]*6})
    out=structure_integrity(s)
    assert out.integrity.tolist()==["up_intact","up_broken","up_broken","up_broken","up_intact","down_intact"]
    assert out.new_break.tolist()==[False,True,False,False,False,False]
    for n in range(1,len(s)+1):
        pd.testing.assert_frame_equal(out.iloc[:n],structure_integrity(s.iloc[:n]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",type=Path,required=True)
    a=p.parse_args()
    check()
    source=load_partition_manifest(a.split_manifest)["research_candles"]
    d=pd.read_parquet(source).sort_values("timestamp").reset_index(drop=True)
    report={"data_role":"research","source_sha256":file_sha256(source),"bars":len(d),"scales":{},"checks":"passed"}
    for r in (4,16,48,96,192):
        s=swing_structure(d,r)
        t=structure_integrity(s)
        for n in (1000,len(d)//2):
            pd.testing.assert_frame_equal(t.iloc[:n],structure_integrity(swing_structure(d.iloc[:n],r)))
        broken=t.integrity.str.endswith("_broken")
        group=t.integrity.ne(t.integrity.shift()).cumsum()
        episodes=t.loc[broken].groupby(group[broken]).size()
        report["scales"][str(r)]={"counts":{str(k):int(v) for k,v in t.integrity.value_counts().items()},"new_breaks":int(t.new_break.sum()),"broken_run_count":len(episodes),"median_broken_run_bars":float(episodes.median()) if len(episodes) else None,"max_broken_run_bars":int(episodes.max()) if len(episodes) else None}
    out=ROOT/"research"/"market_recognition_audit"
    out.mkdir(parents=True,exist_ok=True)
    (out/"structure_integrity.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
