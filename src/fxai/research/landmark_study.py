"""Research after an observed price milestone, not a trade or entry signal."""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
from fxai.research.market_context import build_market_context
from fxai.research.market_study import SPLIT
from fxai.research.market_path import EPS, _first, path_screen
from fxai.research.trader_replay import PIP, STEP, prepare_candles

POLICY = "landmark_study_v1"
HORIZONS = (4,8)
WAIT_BARS = 4
STRIDE = WAIT_BARS + max(HORIZONS) + 1
# Match current regime, volatility, direction and calendar month. Session and
# elapsed time are not matched, to preserve support; residual confounding.
MATCH = ["month","market_regime","regime_volatility","direction"]
SCOPES = ("all","aligned","range_mixed","opposed")
ATOMS = {
    "momentum_aligned": ("signed_momentum","ge",2.0),
    "acceleration_aligned": ("signed_acceleration","ge",.5),
    "acceleration_against": ("signed_acceleration","le",-.5),
    "momentum_weakened": ("momentum_delta","le",-.5),
    "rsi_aligned": ("signed_rsi_change","ge",5.0),
    "rsi_against": ("signed_rsi_change","le",-5.0),
    "bodies_aligned": ("signed_body_balance","ge",.6),
    "rejection_wicks": ("adverse_wick_ratio","ge",.35),
    "fast_arrival": ("elapsed_bars","le",2),
    "large_overshoot": ("arrival_pips","ge",15.0),
}
QUESTIONS = {
    "extend_before_origin": "First later close at least 10 pips beyond landmark before return to original anchor close.",
    "origin_before_extend": "First later close at or beyond original anchor against move before further 10 pips.",
    "giveback_10": "A completed-close peak from landmark onward loses at least 10 pips by horizon end.",
    "favorable_first_10": "Touch another 10 pips in observed move direction before 10 pips against landmark.",
    "adverse_first_10": "Touch 10 pips against landmark before another 10 pips in move direction.",
}
FREQUENCIES = tuple(QUESTIONS)+("unresolved_close","same_bar_both_10","neither_10")
MEANS = ("terminal_pips","favorable_excursion","adverse_excursion")
METRICS = FREQUENCIES+MEANS


def first_landmarks(close):
    """First completed close +/-10 pips within four bars; no later choice."""
    close = np.asarray(close,dtype=float)
    if len(close) <= WAIT_BARS:
        return np.array([],dtype=int),np.array([],dtype=int),np.array([],dtype=int)
    anchors = np.arange(len(close)-WAIT_BARS)
    offsets = (close[anchors[:,None]+np.arange(1,WAIT_BARS+1)]-close[anchors,None])/PIP
    elapsed = _first(np.abs(offsets)>=10-EPS)
    valid = elapsed<=WAIT_BARS
    anchors,elapsed = anchors[valid],elapsed[valid]
    landmarks = anchors+elapsed
    sign = np.where(close[landmarks]>close[anchors],1,-1)
    return anchors,landmarks,sign


def outcome_labels(high,low,close,arrival):
    """Future signed pips relative to landmark; arrival is distance from anchor."""
    high,low,close,arrival = (np.asarray(x,dtype=float) for x in (high,low,close,arrival))
    h = close.shape[1]
    f,a = _first(high>=10-EPS),_first(low<=-10+EPS)
    e,r = _first(close>=10-EPS),_first(close<=-arrival[:,None]+EPS)
    return pd.DataFrame({
        "extend_before_origin":(e<r)&(e<=h),
        "origin_before_extend":(r<e)&(r<=h),
        "unresolved_close":(e>h)&(r>h),
        "giveback_10":np.maximum(0,close.max(axis=1))-close[:,-1]>=10-EPS,
        "favorable_first_10":(f<a)&(f<=h),
        "adverse_first_10":(a<f)&(a<=h),
        "same_bar_both_10":(f==a)&(f<=h),
        "neither_10":(f>h)&(a>h),
        "terminal_pips":close[:,-1],
        "favorable_excursion":np.maximum(0,high.max(axis=1)),
        "adverse_excursion":np.maximum(0,-low.min(axis=1)),
    })


def frames(candles):
    data = prepare_candles(candles)
    ctx = build_market_context(data)
    c = data["close_mid"].to_numpy()
    t = data["timestamp"]
    anchors,landmarks,sign = first_landmarks(c)
    # Check past continuity and readiness at both points, and every intervening bar.
    continuous = t.diff().eq(STEP).to_numpy()
    past = t.diff().eq(STEP).rolling(95).sum().eq(95).to_numpy()
    ready = ctx["context_ready"].to_numpy(dtype=bool)
    steps = anchors[:,None]+np.arange(1,WAIT_BARS+1)
    valid = (past[anchors]&ready[anchors]&ready[landmarks]
             & (continuous[steps] | (steps>landmarks[:,None])).all(axis=1))
    anchors,landmarks,sign = anchors[valid],landmarks[valid],sign[valid]
    current = ctx.iloc[landmarks].reset_index(drop=True)
    old = ctx.iloc[anchors].reset_index(drop=True)
    known = (t.iloc[landmarks]+STEP).reset_index(drop=True)
    origin_known = (t.iloc[anchors]+STEP).reset_index(drop=True)
    regime = current["market_regime"]
    direction = np.where(sign>0,"up","down")
    alignment = np.where(regime.eq(direction),"aligned",np.where(regime.isin(["range","mixed"]),"range_mixed",np.where(regime.isin(["up","down"]),"opposed","transition")))
    features = pd.DataFrame({
        "anchor_index":anchors,"landmark_index":landmarks,"known_at":known,
        "month":known.dt.strftime("%Y-%m"),"period":np.where(known<SPLIT,"earlier","later"),
        "market_regime":regime,"regime_volatility":current["regime_volatility"],
        "direction":direction,"alignment":alignment,
        "elapsed_bars":landmarks-anchors,"arrival_pips":sign*(c[landmarks]-c[anchors])/PIP,
        "signed_momentum":sign*current["momentum_4"],
        "signed_acceleration":sign*current["momentum_change_4"],
        "momentum_delta":sign*(current["momentum_4"]-old["momentum_4"]),
        "signed_rsi_change":sign*current["rsi_change"],
        "signed_body_balance":sign*current["body_balance"],
        "adverse_wick_ratio":np.where(sign>0,current["upper_wick_ratio"],current["lower_wick_ratio"]),
        "primary":anchors%STRIDE==0,
    })
    result = {}
    for h in HORIZONS:
        # Complete future path is a retrospective inclusion criterion, not a feature.
        valid = ((landmarks+h<len(data)) & ((origin_known<SPLIT)==(known<SPLIT))
                 & features["regime_volatility"].isin(["low","normal","high"])
                 & regime.isin(["range","mixed","up","down","transition_candidate"]))
        f = features.loc[valid].copy()
        idx = f["landmark_index"].to_numpy(dtype=int)
        future = idx[:,None]+np.arange(1,h+1)
        mature = (t.iloc[idx+h]+STEP).reset_index(drop=True)
        valid2 = continuous[future].all(axis=1)&((f["known_at"].reset_index(drop=True)<SPLIT)==(mature<SPLIT)).to_numpy()
        f = f.iloc[np.flatnonzero(valid2)].reset_index(drop=True)
        idx = f["landmark_index"].to_numpy(dtype=int)
        future = idx[:,None]+np.arange(1,h+1)
        s = np.where(f["direction"].eq("up"),1,-1)[:,None]
        base = c[idx,None]
        high = (data["high_mid"].to_numpy()[future]-base)/PIP
        low = (data["low_mid"].to_numpy()[future]-base)/PIP
        labels = outcome_labels(np.where(s>0,high,-low),np.where(s>0,low,-high),
                                s*(c[future]-base)/PIP,f["arrival_pips"].to_numpy())
        f["outcome_known_at"] = (t.iloc[idx+h]+STEP).reset_index(drop=True)
        result[h] = (f,labels)
    return result


def fingerprint(h):
    return hashlib.sha256(json.dumps({k:h[k] for k in ("scope","condition","horizon_bars")},sort_keys=True).encode()).hexdigest()


def pool_for(features,h):
    pool = features if h["scope"]=="all" else features.loc[features["alignment"].eq(h["scope"])]
    key,op,threshold = ATOMS[h["condition"]]
    pool = pool.loc[np.isfinite(pool[key])].copy()
    pool["_event"] = pool[key].ge(threshold) if op=="ge" else pool[key].le(threshold)
    return pool


def matched_groups(pool):
    for key,g in pool.groupby(MATCH,sort=True):
        a,b = g.loc[g["_event"]],g.loc[~g["_event"]]
        if not a.empty and not b.empty:
            yield key[0],a,b


def counts(pool):
    groups = list(matched_groups(pool))
    return {"events":int(pool["_event"].sum()),"controls":int((~pool["_event"]).sum()),
            "matched_events":sum(len(a) for _,a,b in groups),"matched_controls":sum(len(b) for _,a,b in groups),
            "months":len({m for m,a,b in groups})}


def support(c):
    return c["matched_events"]>=20 and c["matched_controls"]>=20 and c["months"]>=4 and c["matched_events"]>=.5*c["events"]


def subsets(pool):
    return {label:{p:frame.loc[frame["period"].eq(p)] for p in ("earlier","later")}
            for label,frame in (("primary",pool.loc[pool["primary"]]),("overlapping_sensitivity",pool))}


def catalog(frames_by_horizon):
    result = []
    for horizon,(features,_) in frames_by_horizon.items():
        for scope in SCOPES:
            for condition in ATOMS:
                h = {"scope":scope,"condition":condition,"horizon_bars":horizon}
                periods = {label:{p:counts(f) for p,f in ps.items()} for label,ps in subsets(pool_for(features,h)).items()}
                if all(support(c) for ps in periods.values() for c in ps.values()):
                    result.append({**h,"fingerprint":fingerprint(h),"support":periods})
    return result


def shortlist(candidates,excluded,limit=24):
    buckets = {}
    for c in candidates:
        if c["fingerprint"] not in excluded:
            buckets.setdefault((c["horizon_bars"],c["scope"]),[]).append(c)
    for values in buckets.values():
        values.sort(key=lambda c:(-min(min(p["matched_events"],p["matched_controls"]) for p in c["support"]["primary"].values()),c["condition"]))
    result = []
    while buckets and len(result)<limit:
        for key in sorted(buckets):
            result.append(buckets[key].pop(0))
            if not buckets[key]:
                del buckets[key]
            if len(result)==limit:
                break
    return result


def validate(raw,offered,question,previous):
    if not isinstance(raw,dict) or set(raw)!={"hypothesis","review"}:
        raise ValueError("Invalid response")
    h = raw["hypothesis"]
    if not isinstance(h,dict) or set(h)!={"scope","condition","horizon_bars","expected_difference","rationale"}:
        raise ValueError("Invalid hypothesis")
    if (not isinstance(h["scope"],str) or h["scope"] not in SCOPES
        or not isinstance(h["condition"],str) or h["condition"] not in ATOMS
        or type(h["horizon_bars"]) is not int or h["horizon_bars"] not in HORIZONS
        or h["expected_difference"] not in ("higher","lower")
        or not isinstance(h["rationale"],str) or not 1<=len(h["rationale"].strip())<=600
        or fingerprint(h) not in {c["fingerprint"] for c in offered} or question not in QUESTIONS):
        raise ValueError("Invalid or unoffered hypothesis")
    review = raw["review"]
    if previous is None:
        if review is not None:
            raise ValueError("No previous result")
    else:
        if not isinstance(review,dict) or set(review)!={"finding","possible_explanation","uncertainty","next_question"} or any(not isinstance(v,str) or not 1<=len(v.strip())<=400 for v in review.values()):
            raise ValueError("Invalid review")
        review = {**review,"reviewed_fingerprint":previous["fingerprint"],"status":"unverified_interpretation"}
    return h,review


def compare(pool,labels,question):
    groups = []
    for month,a,b in matched_groups(pool):
        aa,bb = labels.loc[a.index,list(METRICS)],labels.loc[b.index,list(METRICS)]
        groups.append((month,len(a),len(b),aa.mean().to_numpy(dtype=float),bb.mean().to_numpy(dtype=float),aa,bb))
    if not groups:
        return {"matched":None,"matched_event_n":0,"matched_control_n":0,"monthly":[]}
    def weighted(gs):
        w = [g[1] for g in gs]
        a,b = (np.average([g[i] for g in gs],axis=0,weights=w) for i in (3,4))
        return {"event":dict(zip(METRICS,map(float,a))),"control":dict(zip(METRICS,map(float,b))),"difference":dict(zip(METRICS,map(float,a-b)))}
    monthly = [{"month":m,"difference":weighted([g for g in groups if g[0]==m])["difference"][question]}
               for m in sorted({g[0] for g in groups})]
    return {"matched":weighted(groups),"matched_event_n":sum(g[1] for g in groups),
            "matched_control_n":sum(g[2] for g in groups),"monthly":monthly,
            "raw_event_adverse_p90":float(pd.concat([g[5] for g in groups])["adverse_excursion"].quantile(.9)),
            "raw_control_adverse_p90":float(pd.concat([g[6] for g in groups])["adverse_excursion"].quantile(.9))}


def evaluate(frames_by_horizon,h,question):
    features,labels = frames_by_horizon[h["horizon_bars"]]
    parts = subsets(pool_for(features,h))
    results = {label:{p:compare(f,labels,question) for p,f in ps.items()} for label,ps in parts.items()}
    support_proxy = {label:{p:{"event":{"n":int(f["_event"].sum())}} for p,f in ps.items()} for label,ps in parts.items()}
    evidence = path_screen(results["primary"],results["overlapping_sensitivity"],question,h["expected_difference"],support_proxy)
    return {"hypothesis":h,"fingerprint":fingerprint(h),"question":question,**results,"evidence":evidence}


PROMPT = """AUDJPYの相場研究者として、起点から4本以内に初めて終値で上下10pipsに達した時点の情報で、その後の動きを研究する。directionは実際に観測された動きであり、予測が当たったことや実際の保有を意味しない。条件は到達時点までの情報のみ。今回のquestionは指定済みで変更不可。candidate_catalogから1件を選び、条件ありの頻度が条件なしよりhigher/lowerのどちらになるか事前に仮説を立てる。比較は同月・同方向・同regime・同volatility、sessionと到達時間は未調整。重複標本は独立ではない。+10追加と起点回帰は終値で判定し、未到達は未解決。同一足で上下10に触れた順序は不明。前回の結果があれば数値と限界を考察する。以前の研究は参考にするが、独立検証ではない。原因・利益・安全な出口を断定しない。
JSONのみ: {"hypothesis":{"scope":...,"condition":...,"horizon_bars":4または8,"expected_difference":"higherまたはlower","rationale":"日本語600文字以内"},"review":nullまたは{"finding":"観測結果","possible_explanation":"仮説としての説明","uncertainty":"限界","next_question":"次の疑問"}}。previous_resultがnullならreviewもnull、それ以外は各400文字以内。新しい閾値、コード、売買指示は禁止。"""
