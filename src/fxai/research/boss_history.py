"""Historical price loader derived from user-provided V61; reads local data only."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
ROOT=Path('data/tick_research'); OUT=ROOT/'physics_v61'; M=60000; PIP=.01
H=Path('data/histdata_holdout/AUDJPY/utc_ticks')
WINDOWS=(1,3,5,15,30,60); HORIZONS=(1,3,5,10,15,30,60)
MIN_COUNT=100; SHRINK=200
def load(year):
    frames=[]
    for month in range(1,13):
        if year<=2023:
            f=Path('data/long_history/AUDJPY')/f'AUDJPY_{year}{month:02d}_M1.parquet'
            d=pd.read_parquet(f); ok=np.ones(len(d),bool)
            for s in ['BID','ASK']:
                o,h,l,c=[d[f'{s}_{k}'].to_numpy() for k in ['Open','High','Low','Close']]; ok &= np.isfinite(np.column_stack([o,h,l,c])).all(1)&(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
            ok &= (d.ASK_Open>=d.BID_Open)&(d.ASK_Close>=d.BID_Close)&np.isfinite(d.BID_Volume)&np.isfinite(d.ASK_Volume)&(d.BID_Volume>=0)&(d.ASK_Volume>=0)
            ok &= ~((d.BID_High==d.BID_Low)&(d.ASK_High==d.ASK_Low)&(d.BID_Volume==0)&(d.ASK_Volume==0)); d=d[ok]
            frames.append(pd.DataFrame(dict(Time=pd.to_datetime(d.Time,utc=True).to_numpy(dtype='datetime64[ms]').astype('int64')+M,High=(d.BID_High+d.ASK_High)/2,Low=(d.BID_Low+d.ASK_Low)/2,Close=(d.BID_Close+d.ASK_Close)/2,Bid=d.BID_Close,Ask=d.ASK_Close)))
        else:
            folder=ROOT/('independent_october' if (year,month)==(2026,10) else 'validation' if (year,month)==(2026,11) else f'independent_{year}_{month:02d}')
            for f in sorted(folder.glob('AUDJPY_*.parquet')):
                d=pd.read_parquet(f,columns=['time_msc','bid','ask']).sort_values('time_msc',kind='stable'); d=d[(d.bid>0)&(d.ask>=d.bid)&np.isfinite(d.bid)&np.isfinite(d.ask)]
                if d.empty: continue
                t=d.time_msc.to_numpy(dtype=np.int64)//M; k=np.r_[0,np.flatnonzero(np.diff(t))+1]; e=np.r_[k[1:]-1,len(t)-1]; bid=d.bid.to_numpy(); ask=d.ask.to_numpy()
                frames.append(pd.DataFrame(dict(Time=(t[k]+1)*M,High=(np.maximum.reduceat(bid,k)+np.maximum.reduceat(ask,k))/2,Low=(np.minimum.reduceat(bid,k)+np.minimum.reduceat(ask,k))/2,Close=(bid[e]+ask[e])/2,Bid=bid[e],Ask=ask[e])))
        print('load',year,month,flush=True)
    if not frames: raise ValueError('No bars')
    return pd.concat(frames).sort_values('Time').drop_duplicates('Time').reset_index(drop=True)

def files(y):
    return [p for m in range(1,13) for p in sorted((ROOT/('independent_october' if (y,m)==(2026,10) else 'validation' if (y,m)==(2026,11) else f'independent_{y}_{m:02d}')).glob('AUDJPY_*.parquet'))]

def read(p):
    a=pd.read_parquet(p,columns=['time_msc','bid','ask']);a=a[(a.bid>0)&(a.ask>=a.bid)&np.isfinite(a.bid)&np.isfinite(a.ask)].sort_values('time_msc',kind='stable');return a.time_msc.to_numpy(np.int64),a.bid.to_numpy(float),a.ask.to_numpy(float)

def make_bars(fs):
    out=[]
    for p in fs:
        t,b,a=read(p)
        if not len(t):continue
        m=(a+b)/2; bucket=t//M; i=np.r_[0,np.flatnonzero(np.diff(bucket))+1]; j=np.r_[i[1:]-1,len(t)-1]
        out.append(pd.DataFrame(dict(Time=(bucket[i]+1)*M,High=np.maximum.reduceat(m,i),Low=np.minimum.reduceat(m,i),Close=m[j],Bid=b[j],Ask=a[j])))
    if not out:raise ValueError('No ticks')
    z=pd.concat(out,ignore_index=True).sort_values('Time',kind='stable');return z.groupby('Time',as_index=False).agg(High=('High','max'),Low=('Low','min'),Close=('Close','last'),Bid=('Bid','last'),Ask=('Ask','last'))

def load_year(y):
    if y<=2020:
        fs=[H/f'AUDJPY_{y}{m:02d}.parquet' for m in range(1,13)]
        if not all(p.is_file() for p in fs): raise FileNotFoundError([str(p) for p in fs if not p.is_file()])
        return make_bars(fs),'HISTDATA_TICK_M1'
    if y<=2023:return load(y),'DUKASCOPY_M1'
    fs=files(y)
    if not fs:raise FileNotFoundError(f'OANDA {y}')
    b=make_bars(fs)
    if y==2024:b=b[b.Time>=pd.Timestamp('2024-08-01',tz='UTC').value//10**6]
    return b.reset_index(drop=True),'OANDA_TICK_M1'

