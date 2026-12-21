"""BOSS8: causal multi-hour structure and explicitly confirmed range candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from boss_motion_context import _iso, _window
from fxai.research.boss_physics import M, PIP

VERSION = "causal-regime-v1"
REGIME_PROMPT = """【BOSS8・上位方向とレンジの観測】
regime_context は観測済みM1終値だけから作った追加資料で、学習済み方向予測ではない。15/60分の局所運動と120/240/480分の方向・効率・高安範囲を比較する。previousは直前の重複しない同じ長さの窓。netの符号だけでトレンドと断定せず、長い窓に逆行する短期運動が押し目・戻り・本当の転換・往復のどれかを競合仮説として扱う。上位方向を固定の売買禁止条件にしない。
range_candidate は過去60分の終値高安を固定し、その後の上端帯・下端帯の交互到達6回（約3往復）を確認できた候補だけを記録する。幅10pips以上、両端20%、外側10%で候補を失効とする試験上の定義であり、最適化済みの法則ではない。未検出はレンジでない証拠ではない。confirmed_atより前をレンジ確定として扱わない。activeは観測範囲内でまだ失効していないこと、brokenは既に失効を観測したことだけを示す。現在値が戻っても過去の失効は取り消さない。
レンジ候補では上限・下限への到達を直ちにブレイク根拠とせず、従来の往復継続と今回の突破・定着の両仮説を比較する。経過時間、往復間隔、直前の方向運動、現在の接近・反発速度、上位構造と物理観測を合わせて読む。レンジ内反発も費用と反証条件に見合うなら自律的に検討する。確認までの3往復は将来の3往復を保証せず、残り継続時間や突破確率は未検証。数値を捏造しない。候補が無い場合も従来の判断を続ける。physics_first_review.scenarioとdecision_impactに上位と短期の整合・競合、レンジ継続対突破の根拠を簡潔に残す。既存の資金保護・起床条件・出力形式・約定規則は維持する。"""


def _describe(t, c, at, n):
    w = _window(t, c, at, n)
    if w is None:
        return None
    j = int(np.searchsorted(t, at))
    path = c[j-n:j+1]
    lo, hi = float(path.min()), float(path.max())
    return {k:w[k] for k in ("net_pips","travel_pips","eff","net_pips_per_min")} | {
        "low_close":lo, "high_close":hi,
        "position":float((path[-1]-lo)/(hi-lo)) if hi>lo else None,
    }


def _candidate(t, c, i, j):
    # Freeze the reference BEFORE observing any subsequent traversal.
    lo, hi = float(c[i-60:i+1].min()), float(c[i-60:i+1].max())
    width = hi-lo
    if width/PIP < 10-1e-9:
        return None
    last = None
    visits = []
    broken = None
    for k in range(i+1,j+1):
        value = c[k]
        if value < lo-.1*width or value > hi+.1*width:
            broken = (k, "up" if value>hi else "down")
            break
        band = "lower" if value<=lo+.2*width else "upper" if value>=hi-.2*width else None
        if band is not None and band!=last:
            visits.append((k,band))
            last = band
    if len(visits)<7:
        return None
    confirm = visits[6][0]
    k, side = visits[-1]
    end = broken[0] if broken else j
    return {
        "status":"broken" if broken else "active",
        "reference_end":_iso(t[i]), "reference_minutes":60,
        "confirmed_at":_iso(t[confirm]), "lower_close":lo, "upper_close":hi,
        "width_pips":width/PIP, "traversals":len(visits)-1,
        "complete_round_trips":(len(visits)-1)//2,
        "minutes_since_confirmed":(t[j]-t[confirm])/M,
        "observed_minutes_before_break_or_now":(t[end]-t[confirm])/M,
        "last_band":side,"last_band_at":_iso(t[k]),
        "last_traversal_minutes":[(t[b[0]]-t[a[0]])/M for a,b in zip(visits[:-1],visits[1:])][-6:],
        "current_position_relative_to_reference":float((c[j]-lo)/width),
        "broken_at":_iso(t[broken[0]]) if broken else None,
        "break_direction":broken[1] if broken else None,
        "preceding_60m":_describe(t,c,int(t[i-60]),60),
        "preceding_240m":_describe(t,c,int(t[i-60]),240),
    }


def regime_context(t,c,known_at):
    now = pd.Timestamp(known_at)
    if now.tzinfo is None:
        raise ValueError("Timezone-aware known_at required")
    at=now.value//10**6
    t,c=np.asarray(t,dtype=np.int64),np.asarray(c,dtype=float)
    j=int(np.searchsorted(t,at,side="right")-1)
    result={"version":VERSION,"status":"missing_current_minute","price_basis":"clean M1 midpoint close",
            "windows":{},"range_candidate":None,"range_search_minutes":480}
    if j<0 or at-t[j]>=M:
        return result
    latest=int(t[j])
    result["status"]="available"
    result["latest_close_at"]=_iso(latest)
    result["windows"]={str(n):{"current":_describe(t,c,latest,n),
                              "previous":_describe(t,c,latest-n*M,n)}
                       for n in (15,60,120,240,480)}
    candidates=[]
    # Fixed UTC half-hour reference endpoints; no future-dependent boundaries.
    for i in range(max(60,j-420),j):
        if t[i]%(30*M) or t[j]-t[i-60]!=(j-i+60)*M:
            continue
        x=_candidate(t,c,i,j)
        if x is not None:
            candidates.append(x)
    if candidates:
        active=[x for x in candidates if x["status"]=="active"]
        # Prefer longest-confirmed still-active candidate, else latest observed break.
        result["range_candidate"]=min(active,key=lambda x:x["confirmed_at"]) if active else max(candidates,key=lambda x:x["broken_at"])
    return result
