"""Causal BOTH research observations. No signals are enforced and no orders are sent."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

PIP = .01
M = 60_000
MODEL_VERSION = "both-v2.03-fixed-ridge-v1"
PROMPT = """【相場物理学研究（参考知識・強制ルールではない）】
BOTH v1は価格の値幅膨張、正規化速度、逆方向の勢いの減衰、移動効率、反転頻度、複数期間の構造を用いた検証戦略。V58では幅の膨張が0.25以上0.5未満、速度絶対値0.75以上1.5未満の候補を検討し、候補方向は直前速度の逆。21分後のエントリー前に逆方向の勢いの減衰を判定し、B（Pureかつ5日反転頻度<=0.5035053513648055）と複数の独立した特徴ファミリーの一致を使った。固定終了はシグナルから90分（通常約69分保有）。あくまで過去戦略の説明であり、AIの取引時刻や方向の命令ではない。
BOTH v2.03は既存約定に対し、未来60分に基準価格から上下いずれか10pips離れる到達確率Reach<0.4のみを除外する研究だった。Reachは勝率・方向確率・利確確率ではない。
Travelは終値間の絶対変化の合計、Effは純変位の絶対値/Travel。ForecastTravelは対数回帰から逆変換した累積移動距離の推定であり純変位や実際の値幅ではない。ClockTravelは時刻等のみの比較モデル。ActivityRatio=(1+ForecastTravel)/(1+ClockTravel)。
活動性が高いことは方向を示さず、純変位と往復運動を区別せよ。活動性の低さだけから反転や損失を断定しない。
歴史的既存台帳ではv1 249件+71180円、v2.03 237件+72460円（1万通貨、0.1pip片道スリップ）。独立ホールドアウト・代替取引・実約定・含み損DDを検証していない。低活動除外は利益改善の大半が2020年に集中し未採用。V118ローソク足モデルも未採用。未来方向の安定した予測法則は未確立。
数値は観測時点で計算済みの参考資料であり、欠損は不明と扱う。BOTHの候補方向や閾値を命令として扱わず、独自の分析と合わせてエントリー・保有・決済・次回観察条件を判断せよ。矛盾を認識し、根拠が弱い場合も正直に述べよ。"""


def _bars(b):
    b = b.sort_values("Time").reset_index(drop=True)
    t = b.Time.to_numpy(np.int64)
    if np.any(t % M) or np.any(np.diff(t) <= 0):
        raise ValueError("M1 timestamps must be unique minute-end UTC milliseconds")
    p = b.Close.to_numpy(float)
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Invalid close")
    return b


def samples(b, labels=False):
    """Exact v2.03 sampling, including conservative +1 minute availability."""
    b = _bars(b)
    t = b.Time.to_numpy(np.int64)
    c = b.Close.to_numpy(float)/PIP
    j = np.flatnonzero(t % (15*M) == 0)
    j = j[j >= 60]
    j = j[t[j]-t[j-60] == 60*M]
    chunks = []
    for k in range(0, len(j), 5000):
        i = j[k:k+5000]
        past = c[i[:,None]+np.arange(-60,1)]
        travel = abs(np.diff(past,axis=1)).sum(1)
        eff = np.divide(abs(past[:,-1]-past[:,0]),travel,out=np.zeros(len(i)),where=travel>1e-9)
        d = pd.DataFrame(dict(Anchor=pd.to_datetime(t[i],unit="ms",utc=True),Travel=travel,Eff=eff))
        if labels:
            valid = i+60 < len(t)
            ix = np.flatnonzero(valid)
            ix = ix[t[i[ix]+60]-t[i[ix]] == 60*M]
            hit = np.full(len(i),np.nan); future = hit.copy()
            p = c[i[ix,None]+np.arange(61)]
            hit[ix] = np.max(abs(p-p[:,0,None]),axis=1)>=10-1e-8
            future[ix] = abs(np.diff(p,axis=1)).sum(1)
            d["Hit"],d["FutureTravel"] = hit,future
        chunks.append(d)
    return pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=["Anchor","Travel","Eff"] + (["Hit","FutureTravel"] if labels else []))


def design(d, activity):
    t = d.Anchor.dt.tz_convert("Asia/Tokyo")
    slot = t.dt.hour*4+t.dt.minute//15
    x = np.column_stack([np.ones(len(d)),np.eye(96)[slot],np.eye(7)[t.dt.dayofweek],np.eye(12)[t.dt.month-1]])
    if activity:
        a = np.log1p(d.Travel.to_numpy()); e = d.Eff.to_numpy()
        x = np.column_stack([x,a,a*a,e,a*e])
    return x


def train_model(train, cutoff):
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("Timezone required")
    train = train.dropna(subset=["Hit","FutureTravel"])
    train = train[train.Anchor+pd.Timedelta(minutes=61)<cutoff]
    if len(train)<100 or train.Anchor.dt.tz_convert("Asia/Tokyo").dt.year.nunique()<3:
        raise ValueError("At least three years and 100 mature observations required")
    model = dict(version=MODEL_VERSION, cutoff=cutoff.isoformat(), n=len(train),
                 price_basis="mid", penalty=10, years=sorted(map(int,train.Anchor.dt.tz_convert("Asia/Tokyo").dt.year.unique())))
    y = np.column_stack([train.Hit,np.log1p(train.FutureTravel)])
    for activity,key in [(True,"activity"),(False,"clock")]:
        # Accumulate normal equations in bounded chunks, same ridge fit as v2.03.
        n = 120 if activity else 116
        xx=np.zeros((n,n)); xy=np.zeros((n,2))
        for start in range(0,len(train),10000):
            x=design(train.iloc[start:start+10000],activity)
            xx+=x.T@x; xy+=x.T@y[start:start+10000]
        reg=np.eye(n)*10; reg[0,0]=0
        model[key]=np.linalg.solve(xx+reg,xy).tolist()
    return model


def load_model(path):
    model=json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("version")!=MODEL_VERSION or model.get("price_basis")!="mid":
        raise ValueError("Wrong BOSS model version/price basis")
    cutoff=pd.Timestamp(model["cutoff"])
    if cutoff.tzinfo is None or not isinstance(model.get("n"),int) or model["n"]<100:
        raise ValueError("Invalid model metadata")
    for key,n in [("activity",120),("clock",116)]:
        a=np.asarray(model[key],float)
        if a.shape!=(n,2) or not np.isfinite(a).all():
            raise ValueError("Invalid coefficient matrix")
    return model


def _finite(x):
    return float(x) if np.isfinite(x) else None


def observation(b, now, model=None, price_basis="mid"):
    """Reports available features only. BID proxy cannot use a trained MID model."""
    now=pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("Timezone required")
    b=_bars(b)
    b=b[b.Time<=now.value//10**6].copy()
    out=dict(price_basis=price_basis, model_version=MODEL_VERSION, activity_status="unavailable")
    if b.empty:
        return out
    d=samples(b)
    # A prediction expires 15 minutes after it becomes available.
    d=d[(d.Anchor+pd.Timedelta(minutes=1)<=now)&(d.Anchor+pd.Timedelta(minutes=16)>=now)]
    if len(d):
        a=d.tail(1); r=a.iloc[0]
        out.update(anchor=r.Anchor.isoformat(),available_at=(r.Anchor+pd.Timedelta(minutes=1)).isoformat(),
                   Travel=float(r.Travel),Eff=float(r.Eff))
        if model is None:
            out["activity_status"]="model_not_trained"
        elif price_basis!="mid":
            out["activity_status"]="price_basis_mismatch"
        elif pd.Timestamp(model["cutoff"])>r.Anchor:
            out["activity_status"]="model_cutoff_after_anchor"
        else:
            p=(design(a,True)@np.asarray(model["activity"]))[0]
            q=(design(a,False)@np.asarray(model["clock"]))[0]
            if max(p[1],q[1])<700:
                forecast=max(0,float(np.expm1(p[1]))); clock=max(0,float(np.expm1(q[1])))
                out.update(activity_status="available",Reach=float(np.clip(p[0],0,1)),Clock=float(np.clip(q[0],0,1)),
                           ForecastTravel=forecast,ClockTravel=clock,ActivityRatio=(1+forecast)/(1+clock),
                           trained_before=model["cutoff"],training_samples=model["n"])
    # v1 descriptive motion on latest closed bar. Candidate gating is not reproduced.
    t=b.Time.to_numpy(np.int64); c=b.Close.to_numpy(float)
    motion={}
    if len(b)>=61 and t[-1]-t[-61]==60*M and {"High","Low"}<=set(b):
        w=(b.High.to_numpy(float)-b.Low.to_numpy(float))/PIP
        mid=(b.High.to_numpy(float)+b.Low.to_numpy(float))/2
        base=np.median(w[-61:-1])
        if base>0 and np.isfinite(base):
            motion.update(base_width_pips=float(base),width_pips=_finite(w[-1]),
                          speed=_finite((mid[-1]-mid[-2])/PIP/base),
                          expansion=_finite((w[-1]-w[-2])/base),
                          acceleration_pips=_finite((mid[-1]-2*mid[-2]+mid[-3])/PIP))
    for n,lim in [(60,75),(240,300),(1440,4320),(7200,12960)]:
        motion[f"net_move_{n}_bars_pips"]=_finite((c[-1]-c[-1-n])/PIP) if len(b)>n and t[-1]-t[-1-n]<=lim*M else None
    # 5-minute full groups, matching V45 close-to-close environment statistics.
    g=(b.Time-1)//(5*M)
    f=b.groupby(g).agg(Close=("Close","last"),Count=("Time","size"))
    f=f[f.Count==5].copy()
    f["Time"]=(f.index.to_numpy()+1)*5*M
    r=(f.Close.diff()/PIP).where(f.Time.diff()==5*M)
    turn=(r*r.shift(1)<0).astype(float).where(r.notna()&r.shift(1).notna()&r.ne(0)&r.shift(1).ne(0))
    for name,w,lim in [("1H",12,75),("4H",48,300),("5D",1440,12960)]:
        ok=len(f)>w and f.Time.iloc[-1]-f.Time.iloc[-1-w]<=lim*M and t[-1]-f.Time.iloc[-1]<=5*M
        n=max(8,int(w*.8)); rr=r.tail(w); den=rr.abs().sum()
        motion["EFF_"+name]=_finite(abs(rr.sum())/den) if ok and rr.count()>=n and den>0 else None
        tt=turn.tail(w)
        motion["TURN_"+name]=_finite(tt.mean()) if ok and tt.count()>=max(5,int(w*.5)) else None
    out["v1_motion_diagnostics"]=motion
    out["v1_reference"]=v1_reference(b)
    out["v1_status"]="descriptive_only_not_frozen_entry_rule"
    return out


def v1_reference(b):
    """V45 signal/weakening diagnostics at a hypothetical current-minute entry.
    No candidate acceptance, entry spread filter, cost gate or future exit.
    """
    t=b.Time.to_numpy(np.int64)
    out={"status":"insufficient_history"}
    # Hypothetical entry j; V45 candidate q=j-21 and pre-entry j-31:j.
    j=len(t)-1; q=j-21
    if q<60 or t[j]-t[q-60]!=81*M or not {"High","Low"}<=set(b):
        return out
    h=b.High.to_numpy(float); l=b.Low.to_numpy(float); c=b.Close.to_numpy(float)
    w=(h-l)/PIP; m=(h+l)/2; base=np.median(w[q-60:q])
    if not np.isfinite(base) or base<=0:return out
    speed=(m[q]-m[q-1])/PIP/base; expansion=(w[q]-w[q-1])/base
    if not np.isfinite(speed) or speed==0:return out
    direction=-np.sign(speed)
    z=direction*np.diff(c[j-31:j])/PIP/base
    old,new=z[:15],z[15:]
    weak=np.maximum(-old,0).sum()-np.maximum(-new,0).sum()
    strong=np.maximum(new,0).sum()-np.maximum(old,0).sum()
    pure=bool(weak>0 and strong<=0)
    aligns=[]
    for n,lim in [(60,75),(240,300),(1440,4320),(7200,12960)]:
        aligns.append(float(np.sign(c[q]-c[q-n])*direction) if q>=n and t[q]-t[q-n]<=lim*M else None)
    structure=None if None in aligns else aligns==[-1,-1,1,1]
    return dict(status="partial_reference_no_entry_gate",hypothetical_entry_at=pd.Timestamp(t[j],unit="ms",tz="UTC").isoformat(),
                signal_at=pd.Timestamp(t[q],unit="ms",tz="UTC").isoformat(),
                candidate_direction="BUY" if direction>0 else "SELL",
                signal_speed=float(speed),signal_expansion=float(expansion),
                signal_motion_match=bool(.25<=expansion<.5 and .75<=abs(speed)<1.5),
                backward_weakening=float(weak),forward_strengthening=float(strong),pure=pure,
                structure=structure)

def ticks_to_bars(t,bid,ask):
    t=np.asarray(t,np.int64); bid=np.asarray(bid,float); ask=np.asarray(ask,float)
    valid=np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)
    t,bid,ask=t[valid],bid[valid],ask[valid]
    if not len(t):
        return pd.DataFrame(columns=["Time","High","Low","Close"])
    order=np.argsort(t,kind="stable"); t,bid,ask=t[order],bid[order],ask[order]
    mid=(bid+ask)/2; bucket=t//M
    i=np.r_[0,np.flatnonzero(np.diff(bucket))+1]; j=np.r_[i[1:]-1,len(t)-1]
    return pd.DataFrame(dict(Time=(bucket[i]+1)*M,High=np.maximum.reduceat(mid,i),Low=np.minimum.reduceat(mid,i),Close=mid[j]))
