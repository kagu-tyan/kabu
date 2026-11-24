"""Descriptive future path labels, never features or executable fills."""
from __future__ import annotations

import numpy as np
import pandas as pd
from fxai.research.market_study import MATCH
from fxai.research.trader_replay import PIP, STEP, prepare_candles

PATH_POLICY = "midpoint_path_v1"
QUESTIONS = {
    "favorable_first_10": "Probability of touching +10 pips before -10, unambiguous bar order.",
    "adverse_first_10": "Probability of touching -10 pips before +10, unambiguous bar order.",
    "favorable_touch_20": "Probability of reaching +20 pips at any time in the horizon.",
    "close10_then_close20": "Probability of a completed close >=+10 followed on a later bar by a close >=+20 before a close <=0.",
    "close10_then_origin": "Probability of a completed close >=+10 followed on a later bar by a close <=0 before a close >=+20.",
    "close_giveback_10": "Probability of a completed-close peak >=+10 and giving back >=10 pips by horizon end.",
}
FREQUENCIES = tuple(QUESTIONS) + ("same_bar_both_10", "neither_10", "favorable_touch_10",
                                  "close10", "close10_unresolved")
MEANS = ("favorable_excursion", "adverse_excursion", "signed_terminal", "close_giveback")
EPS = 1e-8


def _first(mask):
    """One-based bar of first hit; horizon+1 if absent."""
    return np.where(mask.any(axis=1), mask.argmax(axis=1)+1, mask.shape[1]+1)


def path_labels(high, low, close, direction):
    """Matrices of future midpoint offsets in pips from the origin close."""
    high, low, close = (np.asarray(x, dtype=float) for x in (high, low, close))
    if high.ndim != 2 or high.shape != low.shape or high.shape != close.shape or high.shape[1] < 1:
        raise ValueError("Invalid path matrix")
    if direction not in ("up", "down") or not all(np.isfinite(x).all() for x in (high,low,close)):
        raise ValueError("Invalid path values")
    h = high.shape[1]
    favorable, adverse, signed = (high, -low, close) if direction == "up" else (-low, high, -close)
    f = _first(favorable >= 10-EPS)
    a = _first(adverse >= 10-EPS)
    milestone = _first(signed >= 10-EPS)
    later = np.arange(1,h+1)[None,:] > milestone[:,None]
    extension = _first(later & (signed >= 20-EPS))
    reversal = _first(later & (signed <= EPS))
    peak = np.maximum(0, signed.max(axis=1))
    giveback = peak-signed[:,-1]
    return pd.DataFrame({
        "favorable_first_10": (f < a) & (f <= h),
        "adverse_first_10": (a < f) & (a <= h),
        "same_bar_both_10": (f == a) & (f <= h),
        "neither_10": (f > h) & (a > h),
        "favorable_touch_10": f <= h,
        "favorable_touch_20": (favorable >= 20-EPS).any(axis=1),
        "close10": milestone <= h,
        "close10_then_close20": (extension < reversal) & (extension <= h),
        "close10_then_origin": (reversal < extension) & (reversal <= h),
        "close10_unresolved": (milestone <= h) & (extension > h) & (reversal > h),
        "close_giveback_10": (peak >= 10-EPS) & (giveback >= 10-EPS),
        "favorable_excursion": np.maximum(0,favorable.max(axis=1)),
        "adverse_excursion": np.maximum(0,adverse.max(axis=1)),
        "signed_terminal": signed[:,-1],
        "close_giveback": giveback,
        "first_favorable_bar": np.where(f <= h, f, np.nan),
        "first_adverse_bar": np.where(a <= h, a, np.nan),
        "first_close10_bar": np.where(milestone <= h, milestone, np.nan),
    })


def attach_paths(candles, frame, horizon):
    data = prepare_candles(candles)
    idx = frame["origin_index"].to_numpy(dtype=int)
    steps = idx[:,None] + np.arange(1,horizon+1)[None,:]
    if (idx < 0).any() or (steps >= len(data)).any():
        raise ValueError("Path outside candles")
    # Check each timestamp increment, not just endpoints.
    # Use timedelta comparison rather than assume pandas timestamp resolution.
    contiguous = data["timestamp"].diff().eq(STEP).to_numpy()
    if not contiguous[steps].all():
        raise ValueError("Non-contiguous path")
    origin = data["close_mid"].to_numpy()[idx,None]
    high, low, close = [(data[k].to_numpy()[steps]-origin)/PIP for k in ("high_mid","low_mid","close_mid")]
    out = frame.copy()
    for direction in ("up","down"):
        labels = path_labels(high,low,close,direction)
        labels.index = out.index
        out = pd.concat([out, labels.add_prefix("path_"+direction+"_")],axis=1)
    return out


def _raw_details(frame, prefix):
    def quantiles(k):
        values = frame[prefix+k].dropna()
        return {"n": len(values), "p50": float(values.quantile(.5)) if len(values) else None,
                "p90": float(values.quantile(.9)) if len(values) else None}
    n = int(frame[prefix+"close10"].sum())
    return {"n":len(frame), "timing_bars":{k:quantiles(k) for k in ("first_favorable_bar","first_adverse_bar","first_close10_bar")},
            "excursions_pips":{k:quantiles(k) for k in MEANS},
            "close10_n":n,
            "after_close10":{k:{"n":int(frame[prefix+k].sum()),
                               "fraction":float(frame[prefix+k].sum()/n) if n else None}
                             for k in ("close10_then_close20","close10_then_origin","close10_unresolved")}}


def compare_paths(pool, direction, question=None):
    """Same disjoint matched strata and event-count weights as endpoint study."""
    prefix = "path_"+direction+"_"
    metrics = FREQUENCIES+MEANS
    cols = [prefix+k for k in metrics]
    groups, events, controls = [], [], []
    for key, group in pool.groupby(MATCH,sort=True):
        a,b = group.loc[group["_event"]],group.loc[~group["_event"]]
        if a.empty or b.empty:
            continue
        events.append(a)
        controls.append(b)
        groups.append((key[0],len(a),a[cols].mean().to_numpy(dtype=float),b[cols].mean().to_numpy(dtype=float)))
    if not groups:
        return {"matched":None,"matched_event_n":0,"matched_control_n":0,"monthly":[]}
    def weighted(gs):
        weights = [g[1] for g in gs]
        a = np.average([g[2] for g in gs],axis=0,weights=weights)
        b = np.average([g[3] for g in gs],axis=0,weights=weights)
        return {"event":dict(zip(metrics,map(float,a))),"control":dict(zip(metrics,map(float,b))),
                "difference":dict(zip(metrics,map(float,a-b)))}
    a,b = pd.concat(events),pd.concat(controls)
    monthly = []
    if question:
        for month in sorted({g[0] for g in groups}):
            gs = [g for g in groups if g[0]==month]
            monthly.append({"month":month,"event_n":sum(g[1] for g in gs),
                            "difference":weighted(gs)["difference"][question]})
    return {"matched":weighted(groups),"matched_event_n":len(a),"matched_control_n":len(b),
            "raw_matched_event":_raw_details(a,prefix),"raw_matched_control":_raw_details(b,prefix),
            "monthly":monthly}


def path_screen(primary, sensitivity, question, expected, endpoint_periods):
    """Exploratory sign screen; no significance or trading-rule promotion."""
    sign = 1 if expected == "higher" else -1
    reasons = []
    for label, periods in (("primary",primary),("overlapping_sensitivity",sensitivity)):
        for name,p in periods.items():
            tag = label+":"+name
            endpoint = endpoint_periods[label][name]
            if (p["matched_event_n"] < 20 or p["matched_control_n"] < 20 or len(p["monthly"]) < 4
                    or p["matched_event_n"] < .5*endpoint["event"]["n"]):
                reasons.append(tag+":insufficient_support")
            elif sign*p["matched"]["difference"][question] <= 0:
                reasons.append(tag+":direction_not_replicated")
            elif sum(sign * m["difference"] > 0 for m in p["monthly"]) <= len(p["monthly"])/2:
                reasons.append(tag+":monthly_inconsistency")
    return {"status":"exploratory_consistent_sign" if not reasons else "inconclusive" if any("insufficient_support" in r for r in reasons) else "not_replicated",
            "reasons":reasons}
