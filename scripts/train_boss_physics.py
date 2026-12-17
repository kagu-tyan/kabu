"""Train v2.03 model from local research files. No API calls or orders."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fxai.research.boss_history import load_year
from fxai.research.boss_physics import samples, train_model


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--through-year",type=int,required=True,help="Last complete training year")
    p.add_argument("--first-year",type=int,default=2016)
    p.add_argument("--output",type=Path,default=Path("research/boss_physics/model.json"))
    args=p.parse_args()
    current=pd.Timestamp.now(tz="Asia/Tokyo").year
    if not 2016<=args.first_year<=args.through_year-2 or not args.through_year<current:
        p.error("Use at least three prior complete calendar years, starting 2016 or later")
    cutoff=pd.Timestamp(f"{args.through_year+1}-01-01",tz="Asia/Tokyo")
    rows=[]
    for year in range(args.first_year,args.through_year+1):
        b,source=load_year(year)
        d=samples(b,labels=True)
        rows.append(d); print("YEAR",year,source,len(d),flush=True)
    m=train_model(pd.concat(rows,ignore_index=True),cutoff)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}; use a fresh --output")
    with args.output.open("x",encoding="utf-8") as f: json.dump(m,f,allow_nan=False)
    print("SAVED",args.output,"N",m["n"],"CUTOFF",m["cutoff"])

if __name__=="__main__": main()
