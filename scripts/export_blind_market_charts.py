"""Export raw historical charts without regime labels or future candles."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from fxai.research.partitions import load_partition_manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest",type=Path,required=True)
    a=p.parse_args()
    d=pd.read_parquet(load_partition_manifest(a.split_manifest)["research_candles"]).sort_values("timestamp").reset_index(drop=True)
    out=ROOT/"research"/"blind_market_charts"
    out.mkdir(parents=True,exist_ok=True)
    for k,idx in enumerate((12000,26000,42000),1):
        past=d.iloc[:idx+1].copy()
        # Drop the final M15 candle conservatively; higher frames also
        # exclude the last resampling bucket to avoid partial candles.
        past=past.iloc[:-1].set_index(pd.to_datetime(past.iloc[:-1].timestamp,utc=True))
        raw=past[["open_mid","high_mid","low_mid","close_mid"]]
        fig,axes=plt.subplots(2,2,figsize=(16,10))
        for ax,(freq,label,n) in zip(axes.flat,[("1D","Daily",90),("4h","4 hour",100),("1h","1 hour",120),("15min","15 minute",120)]):
            bars=raw.resample(freq).agg({"open_mid":"first","high_mid":"max","low_mid":"min","close_mid":"last"}).dropna().iloc[:-1].tail(n)
            for j,row in enumerate(bars.itertuples()):
                o,h,l,c=row.open_mid,row.high_mid,row.low_mid,row.close_mid
                color="#16835b" if c>=o else "#b33b42"
                ax.vlines(j,l,h,color=color,linewidth=1)
                ax.add_patch(Rectangle((j-.32,min(o,c)),.64,max(abs(c-o),.0001),color=color))
            ax.set_xlim(-1,len(bars))
            ax.autoscale_view(scalex=False)
            ax.set_title(label+" | completed bars")
            ax.set_xticks([])
            ax.grid(axis="y",alpha=.2)
        fig.suptitle(f"AUDJPY | Blind sample {k} | UTC aggregation")
        fig.tight_layout()
        fig.savefig(out/f"sample_{k}.png",dpi=140)
        plt.close(fig)
    print("Saved:",out)
if __name__=="__main__":
    main()
