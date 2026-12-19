"""BOSS5: observed minute-motion history, not a directional forecasting model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from audit_boss_signals import clean_minutes, scan, overlay
from fxai.research.boss_physics import M, PIP

VERSION = "m1-motion-history-v1"
WINDOWS = (5, 15, 30, 60)
HISTORY_MINUTES = 90
EFF_EPS = 1e-9
AGGRESSIVE_LINES = (
    "そして利益をもってこい",
    "手段は択ばないので、相場を理解し確実に利益をとってきなさい",
    "エントリーしないと勝てないことを学べ",
)

MOTION_HISTORY_PROMPT = """【BOSS5・現在までの運動履歴を使う実験】
motion_history はPythonが観測時点までの完了M1終値から計算した記録であり、方向・持続時間の学習済み予測ではない。raw boss_physicsのReach/Travel/Effは別の基準時刻・窓で計算され、activity_anchorにその時刻と残りの予測対象時間が明示される。最新値と混同しない。
windows は5/15/30/60分の純変位(net_pips)、累積移動(travel_pips)、移動効率、上・下への移動量。平均変位速度(net_pips_per_min)は期間平均であり瞬間速度ではない。pressure_changeは前半と後半の移動量の差（観測済みの変化）で、将来方向を示さない。history_5m は5分間隔の過去の観測履歴。same_sign_run は連続した同符号の1分終値変化だけを数え、方向運動の真の開始・継続時間ではない。欠損や平坦・往復は不明確な証拠として扱う。
evaluated_candidates は元のV58/SOURCE45のエントリー候補条件をキャッシュM1で近似再現し、21分後の判定時点を過ぎた記録のみを示す。条件不成立も記録される。v2_candidateは既存研究の候補であって売買命令ではない。候補がゼロでも取引禁止ではなく、古い候補が現在も続く保証もない。元のティック台帳の実績や将来損益は含まない。
最初に時間窓ごとの方向・効率・活動量と前半後半の方向別移動量、履歴の変化を照合し、継続と往復/減速/反転の競合仮説を検討する。新規取引は現在の持続仮説が費用と逆行リスクに見合うか、保有では当初仮説を支える観測が残るかを判断する。観測の符号が変わっただけで反転を断定しない。固定閾値で自動売買しない。WAITも正当な判断。利益を保証する必要はない。
physics_first_reviewに履歴のどの観測が判断を変えたか、反証条件と不明点を記録する。既存のJSON、予測期間、資金保護、ストップの非拡大、売買の自律性は維持する。"""


def remove_profit_pressure(prompt):
    """Remove only three legacy lines, for BOSS5 alone."""
    return "\n".join(line for line in prompt.splitlines() if line not in AGGRESSIVE_LINES)


def _iso(ms):
    return pd.Timestamp(int(ms),unit="ms",tz="UTC").isoformat()


def _split_moves(r):
    return {"up_pips":float(np.maximum(r,0).sum()),"down_pips":float(np.maximum(-r,0).sum())}


def _window(t,c,anchor,n):
    j=int(np.searchsorted(t,anchor,side="right")-1)
    if j<n or t[j]!=anchor or t[j]-t[j-n]!=n*M:
        return None
    r=np.diff(c[j-n:j+1])/PIP
    travel=float(np.abs(r).sum()); net=float(r.sum())
    h=n//2
    # Compare per-minute amounts because odd windows have unequal halves.
    old,new=_split_moves(r[:h]),_split_moves(r[h:])
    old_rate={k:v/h for k,v in old.items()}
    new_rate={k:v/(n-h) for k,v in new.items()}
    return dict(net_pips=net,travel_pips=travel,eff=abs(net)/travel if travel>EFF_EPS else 0.0,
                net_pips_per_min=net/n,**_split_moves(r),
                pressure_change_pips_per_min={k:new_rate[k]-old_rate[k] for k in old_rate},
                first_half_minutes=h,second_half_minutes=n-h)


class MotionHistory:
    def __init__(self,raw,start,end,model):
        self.b,self.removed=clean_minutes(raw)
        self.t=self.b.Time.to_numpy(np.int64)
        self.c=self.b.Close.to_numpy(float)
        # Precalculated causal entry-time evidence; observations never expose rows
        # until the full 21-minute evaluation is actually known.
        lo=pd.Timestamp(start).value//10**6-HISTORY_MINUTES*M
        hi=pd.Timestamp(end).value//10**6
        self.events=overlay(scan(self.b,lo,hi),self.b,model) if len(self.b) else []
        self.events.sort(key=lambda x:x["entry_ms"])

    def packet(self,known_at,physics,position=None):
        now=pd.Timestamp(known_at)
        if now.tzinfo is None:
            raise ValueError("Timezone-aware known_at required")
        end=now.value//10**6
        j=int(np.searchsorted(self.t,end,side="right")-1)
        latest=int(self.t[j]) if j>=0 else None
        # An outdated last close is not silently treated as current.
        fresh=latest is not None and 0<=end-latest<M
        r=dict(version=VERSION,known_at=now.isoformat(),price_basis="clean M1 midpoint close",
               latest_close_at=_iso(latest) if latest is not None else None,
               latest_age_minutes=(end-latest)/M if latest is not None else None,
               status="available" if fresh else "missing_current_minute",
               windows={},history_5m=[],same_sign_run=None,latest_close_velocity=None,
               evaluated_candidates=[],activity_anchor=None)
        if fresh:
            r["windows"]={str(n):_window(self.t,self.c,latest,n) for n in WINDOWS}
            for minutes in range(30,-1,-5):
                a=latest-minutes*M
                r["history_5m"].append(dict(at=_iso(a),windows={str(n):_window(self.t,self.c,a,n) for n in (5,15)}))
            if j>=2 and self.t[j]-self.t[j-2]==2*M:
                v=(self.c[j]-self.c[j-1])/PIP
                prev=(self.c[j-1]-self.c[j-2])/PIP
                r["latest_close_velocity"]={"pips_per_min":float(v),"change_pips_per_min":float(v-prev)}
            count=0;sign=0
            for k in range(j,max(0,j-60),-1):
                if self.t[k]-self.t[k-1]!=M: break
                delta=(self.c[k]-self.c[k-1])/PIP
                s=int(np.sign(delta)) if abs(delta)>EFF_EPS else 0
                if not s or (count and s!=sign): break
                sign=s;count+=1
            r["same_sign_run"]={"direction":{1:"up",-1:"down",0:"flat_or_unknown"}[sign],
                                "minutes":count,"capped_at_60":count==60}
        for e in self.events:
            if not end-HISTORY_MINUTES*M<e["entry_ms"]<=end:
                continue
            z={k:v for k,v in e.items() if k not in ("signal_ms","entry_ms","reach_anchor_ms")}
            z.update(signal_at=_iso(e["signal_ms"]),evaluated_at=_iso(e["entry_ms"]),
                     age_minutes=(end-e["entry_ms"])/M)
            if e.get("reach_anchor_ms") is not None:
                z["reach_anchor_at"]=_iso(e["reach_anchor_ms"])
            r["evaluated_candidates"].append(z)
        # Compare entry-time observation using the same price basis when available.
        stamp=((position or {}).get("original_decision") or {}).get("known_at")
        if stamp:
            a=pd.Timestamp(stamp)
            if a.tzinfo is not None and a<now:
                k=a.value//10**6
                r["entry_windows"]={"at":a.isoformat(),"windows":{str(n):_window(self.t,self.c,k,n) for n in WINDOWS}}
        if physics.get("anchor"):
            a=pd.Timestamp(physics["anchor"])
            if a.tzinfo is not None and a<=now:
                age=(now-a).total_seconds()/60
                r["activity_anchor"]={"at":a.isoformat(),"age_minutes":age,
                                      "available_at":physics.get("available_at"),
                                      "target_end":(a+pd.Timedelta(minutes=60)).isoformat(),
                                      "target_remaining_minutes":max(0,60-age)}
        return r
