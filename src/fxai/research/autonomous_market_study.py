"""Bounded hypothesis generation and descriptive testing. No orders or eval()."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
import numpy as np
import pandas as pd
from fxai.research.market_study import HORIZONS, MATCH, observations, compare, evidence_status
from fxai.research.market_path import PATH_POLICY, QUESTIONS, attach_paths, compare_paths, path_screen

POLICY = "autonomous_market_study_v1"
WORKFLOW = "path_research_v3"
# Fixed vocabulary and thresholds; models cannot supply code or tune numbers.
ATOMS = {
    "break_low": ("break_low", "eq", True),
    "break_high": ("break_high", "eq", True),
    "strong_down": ("momentum_4", "le", -2.0),
    "strong_up": ("momentum_4", "ge", 2.0),
    "accelerating_down": ("momentum_change_4", "le", -0.5),
    "accelerating_up": ("momentum_change_4", "ge", 0.5),
    "rsi_falling": ("rsi_change", "le", -5.0),
    "rsi_rising": ("rsi_change", "ge", 5.0),
    "bearish_bodies": ("body_balance", "le", -0.6),
    "bullish_bodies": ("body_balance", "ge", 0.6),
    "lower_wicks": ("lower_wick_ratio", "ge", 0.35),
    "upper_wicks": ("upper_wick_ratio", "ge", 0.35),
    "near_low": ("rebound_atr", "le", 0.5),
    "near_high": ("pullback_atr", "le", 0.5),
}
SCOPES = {"range_mixed": ["range", "mixed"], "uptrend": ["up"], "downtrend": ["down"],
          "transition": ["transition_candidate"]}
BASES = ("any", "break_low", "break_high")
TEMPLATES = [
    {"scope": "range_mixed", "base": "break_low", "conditions": ["lower_wicks"], "direction": "up", "horizon_bars": 4,
     "rationale": "Test whether lower wicks after a low break indicate rejection."},
    {"scope": "downtrend", "base": "any", "conditions": ["accelerating_down", "bearish_bodies"], "direction": "down", "horizon_bars": 8,
     "rationale": "Test continuation during aligned acceleration."},
    {"scope": "uptrend", "base": "any", "conditions": ["rsi_rising", "bullish_bodies"], "direction": "up", "horizon_bars": 8,
     "rationale": "Test aligned momentum in an uptrend."},
]
PROMPT = """あなたはAUDJPYの相場研究者。取引ではなく、反証可能な研究仮説を1つ提案する。
過去の失敗・保留・暫定的な再現結果を参考にし、同じ条件を繰り返さない。
固定の特徴量辞書から選び、結果が出るまで閾値を調整しない。
仮説は探索的であり、過去データの反復使用は独立検証ではない。
JSONのみ: scope, base, conditions (1〜2個の異なる辞書キー), direction (up/down), horizon_bars (4/8/16), rationale (日本語、600文字以内)。
baseは比較対象の母集団を定義し、conditionsを満たす事例と満たさない事例を比較する。
任意のコード、数値閾値、未来の特徴量、売買指示は出さない。"""


def validate(raw):
    if not isinstance(raw, dict) or set(raw) != {"scope", "base", "conditions", "direction", "horizon_bars", "rationale"}:
        raise ValueError("Invalid hypothesis fields")
    scope, base, conditions = raw["scope"], raw["base"], raw["conditions"]
    if not isinstance(scope, str) or scope not in SCOPES or not isinstance(base, str) or base not in BASES:
        raise ValueError("Invalid scope or base")
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= 2 or any(not isinstance(c, str) or c not in ATOMS for c in conditions):
        raise ValueError("Invalid conditions")
    if len(set(conditions)) != len(conditions) or base in conditions:
        raise ValueError("Redundant conditions")
    if raw["direction"] not in ("up", "down") or type(raw["horizon_bars"]) is not int or raw["horizon_bars"] not in HORIZONS:
        raise ValueError("Invalid direction or horizon")
    if not isinstance(raw["rationale"], str) or not 1 <= len(raw["rationale"].strip()) <= 600:
        raise ValueError("Invalid rationale")
    return {**raw, "conditions": sorted(conditions), "rationale": raw["rationale"].strip()}


def fingerprint(h):
    # Same comparison with opposite expected sign is not a fresh experiment.
    key = {k: h[k] for k in ("scope", "base", "conditions", "horizon_bars")}
    key["conditions"] = sorted(key["conditions"])
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def atom(frame, name):
    key, op, value = ATOMS[name]
    series = frame[key]
    if op == "eq":
        return series.notna(), series.eq(value)
    valid = np.isfinite(series)
    return valid, series.le(value) if op == "le" else series.ge(value)


def evaluate(frame, hypothesis, path_question=None):
    h = validate(hypothesis)
    pool = frame.loc[frame["market_regime"].isin(SCOPES[h["scope"]])].copy()
    if h["base"] != "any":
        valid, hit = atom(pool, h["base"])
        pool = pool.loc[valid & hit].copy()
    for condition in h["conditions"]:
        valid, _ = atom(pool, condition)
        pool = pool.loc[valid].copy()
    pool["_parent"] = True
    pool["_event"] = True
    for condition in h["conditions"]:
        _, hit = atom(pool, condition)
        pool["_event"] &= hit
    primary = pool.loc[pool["origin_index"] % (h["horizon_bars"]+1) == 0]
    def periods(data):
        return {p: compare(data.loc[data["period"].eq(p)], "_parent", "_event") for p in ("earlier", "later")}
    a, b = periods(primary), periods(pool)
    evidence = evidence_status(a, b, h["direction"])
    reasons = evidence["reasons"]
    status = evidence["status"] if not reasons else ("inconclusive" if any("insufficient_support" in r for r in reasons) else "not_replicated")
    def compact(periods):
        return {p: {k: v for k,v in r.items() if k != "strata"} for p,r in periods.items()}
    result = {"hypothesis": h, "fingerprint": fingerprint(h), "status": status, "reasons": reasons,
              "primary": compact(a), "overlapping_sensitivity": compact(b)}
    if path_question is not None:
        question = validate_path_question(path_question)
        metric = question["metric"]
        def paths(data):
            return {p: compare_paths(data.loc[data["period"].eq(p)], h["direction"], metric) for p in ("earlier","later")}
        pa,pb = paths(primary),paths(pool)
        result["path_study"] = {"policy":PATH_POLICY,"question":question,
            "direction":h["direction"],"primary":pa,"overlapping_sensitivity":pb,
            "evidence":path_screen(pa,pb,metric,question["expected_difference"],
                                   {"primary":a,"overlapping_sensitivity":b}),
            "warning":"Midpoint paths, not executable trades. Same-bar order unknown. Conditional close10 statistics are raw matched samples, not weighted causal effects."}
    return result


def brief(record):
    def compact(periods):
        return {name: {"events": p["event"]["n"], "matched_events": p["matched_event_n"],
                       "matched_controls": p["matched_control_n"], "months": len(p["monthly"]),
                       "difference": p["matched"]["difference"] if p["matched"] else None}
                for name,p in periods.items()}
    result = {"hypothesis": record["hypothesis"], "fingerprint": record["fingerprint"],
              "status": record["status"], "reasons": record["reasons"],
              "primary": compact(record["primary"]), "overlapping_sensitivity": compact(record["overlapping_sensitivity"])}
    if "path_study" in record:
        path = record["path_study"]
        metric = path["question"]["metric"]
        result["path_study"] = {k:path[k] for k in ("policy","question","direction","evidence","warning")}
        for label in ("primary","overlapping_sensitivity"):
            result["path_study"][label] = {}
            for period,p in path[label].items():
                m = p["matched"]
                result["path_study"][label][period] = {
                    "matched_events":p["matched_event_n"],"matched_controls":p["matched_control_n"],
                    "question_values":{side:m[side][metric] for side in ("event","control","difference")} if m else None,
                    "difference":m["difference"] if m else None,
                    "event_details":p.get("raw_matched_event"),
                    "control_close10":p.get("raw_matched_control",{}).get("after_close10")}
    return result


class Research:
    def __init__(self, candles):
        self.candles = candles
        self.frames = {}
        self.path_frames = {}

    def frame(self, horizon):
        if horizon not in self.frames:
            self.frames[horizon] = observations(self.candles, horizon, all_anchors=True, all_regimes=True)
        return self.frames[horizon]

    def evaluate(self, raw, path_question=None):
        h = validate(raw)
        horizon = h["horizon_bars"]
        frame = self.frame(horizon)
        if path_question is not None:
            if horizon not in self.path_frames:
                self.path_frames[horizon] = attach_paths(self.candles, frame, horizon)
            frame = self.path_frames[horizon]
        return evaluate(frame, h, path_question)

    def observe(self):
        return observe({h: self.frame(h) for h in HORIZONS})


OBSERVATION_PROMPT = """あなたはAUDJPYの相場研究者。売買ではなく研究を行う。
まずobservationを読み、相場の構成と候補の発生頻度を観察する。candidate_catalogは未来の値動きの結果を使わず、比較可能な事例数だけで選ばれた候補である。
候補から1件を選び、上昇または下落のどちらが比較対象より増えると予想するか、反証可能な理由を考える。候補のscope/base/conditions/horizon_barsを変更してはいけない。
previous_resultがある場合、実測された差・標本数・抽出方法による違いを確認し、前回の仮説を考察する。原因を断定しない。不採用は逆方向の優位性を意味しない。事例不足は不明と扱う。
JSONのみ: {"hypothesis":{"scope":...,"base":...,"conditions":[...],"direction":"upまたはdown","horizon_bars":4または8または16,"rationale":"日本語600文字以内"},"review":nullまたは{"finding":"観測結果","possible_explanation":"仮説としての説明","uncertainty":"限界","next_question":"次の疑問"}}
previous_resultがnullならreviewもnull。それ以外は4項目を各400文字以内で記述する。
同じ研究データの反復は独立検証ではない。候補は発生頻度で選ばれただけで、有効性を保証しない。コード・売買指示・新しい閾値は禁止。"""


def _counts(group_ids, months, valid, hit):
    """Exact matching support without reading any outcome column."""
    n_groups = len(months)
    a = np.bincount(group_ids[valid & hit], minlength=n_groups)
    b = np.bincount(group_ids[valid & ~hit], minlength=n_groups)
    matched = (a > 0) & (b > 0)
    return {"events": int(a.sum()), "controls": int(b.sum()),
            "matched_events": int(a[matched].sum()), "matched_controls": int(b[matched].sum()),
            "months": len(set(months[matched]))}


def _support_ok(counts):
    return (counts["matched_events"] >= 20 and counts["matched_controls"] >= 20
            and counts["months"] >= 4 and counts["matched_events"] >= 0.5*counts["events"])


def observe(frames):
    """Enumerate support-feasible comparisons. No future returns used for ranking.

    Frames already restrict to mature, contiguous paths; availability of a
    complete path is a sample inclusion criterion, not a direction label.
    """
    candidates = []
    overview = []
    for horizon, frame in frames.items():
        # Only causal features, time and group metadata enter the catalog.
        cols = set(MATCH + ["period", "origin_index"] + [v[0] for v in ATOMS.values()])
        frame = frame[sorted(cols)]
        for scope, regimes in SCOPES.items():
            subset = frame.loc[frame["market_regime"].isin(regimes)]
            for base in BASES:
                pool = subset
                if base != "any":
                    valid, hit = atom(pool, base)
                    pool = pool.loc[valid & hit]
                counts_by_period = {}
                prepared = {}
                for period in ("earlier", "later"):
                    part = pool.loc[pool["period"].eq(period)]
                    grid = part["origin_index"].to_numpy() % (horizon+1) == 0
                    if part.empty:
                        # Older pandas cannot factorize an empty MultiIndex.
                        ids = np.empty(0, dtype=np.intp)
                        months = np.empty(0, dtype=object)
                    else:
                        ids, keys = pd.factorize(pd.MultiIndex.from_frame(part[MATCH]), sort=False)
                        months = np.array([k[0] for k in keys], dtype=object)
                    atoms = {name: tuple(np.asarray(x, dtype=bool) for x in atom(part, name))
                             for name in ATOMS if name != base}
                    prepared[period] = (grid, ids, months, atoms)
                    counts_by_period[period] = {"all_anchors": len(part), "primary": int(grid.sum()),
                        "atom_primary_counts": {name: int((grid & v & hit).sum()) for name,(v,hit) in atoms.items()}}
                overview.append({"scope": scope, "base": base, "horizon_bars": horizon, "periods": counts_by_period})
                names = sorted(name for name in ATOMS if name != base)
                for conditions in [(n,) for n in names] + list(combinations(names, 2)):
                    primary, sensitivity = {}, {}
                    for period, (grid, ids, months, atoms) in prepared.items():
                        valid = np.ones(len(grid), dtype=bool)
                        hit = np.ones(len(grid), dtype=bool)
                        for name in conditions:
                            v, h = atoms[name]
                            valid &= v
                            hit &= h
                        primary[period] = _counts(ids, months, valid & grid, hit)
                        if not _support_ok(primary[period]):
                            break
                        sensitivity[period] = _counts(ids, months, valid, hit)
                        if not _support_ok(sensitivity[period]):
                            break
                    else:
                        key = {"scope": scope, "base": base, "conditions": list(conditions), "horizon_bars": horizon}
                        candidates.append({**key, "fingerprint": fingerprint(key),
                                           "primary": primary, "overlapping_sensitivity": sensitivity})
    return {"overview": overview, "candidates": candidates,
            "warning": "Counts only; overlapping anchors are dependent. Support does not imply predictive value."}


def shortlist(observation, excluded, limit=24):
    """Round-robin scope/horizon/base buckets, then support, not outcome."""
    buckets = {}
    for c in observation["candidates"]:
        if c["fingerprint"] not in excluded:
            buckets.setdefault((c["scope"], c["horizon_bars"], c["base"]), []).append(c)
    for values in buckets.values():
        values.sort(key=lambda c: (len(c["conditions"]),
                    -min(min(p["matched_events"], p["matched_controls"]) for p in c["primary"].values()),
                    c["fingerprint"]))
    # Interleave scopes/horizons before taking another candidate from a bucket.
    keys = sorted(buckets, key=lambda k: (k[2] != "any", k[1], k[0], k[2]))
    result = []
    while keys and len(result) < limit:
        remaining = []
        for key in keys:
            result.append(buckets[key].pop(0))
            if buckets[key]:
                remaining.append(key)
            if len(result) == limit:
                break
        keys = remaining
    return result


def validate_observed_response(raw, previous, catalog):
    if not isinstance(raw, dict) or set(raw) != {"hypothesis", "review"}:
        raise ValueError("Expected hypothesis and review")
    h = validate(raw["hypothesis"])
    if fingerprint(h) not in {c["fingerprint"] for c in catalog}:
        raise ValueError("Hypothesis outside offered catalog")
    review = raw["review"]
    if previous is None:
        if review is not None:
            raise ValueError("No previous result to review")
        return h, None
    fields = {"finding", "possible_explanation", "uncertainty", "next_question"}
    if not isinstance(review, dict) or set(review) != fields:
        raise ValueError("Invalid review fields")
    if any(not isinstance(v, str) or not 1 <= len(v.strip()) <= 400 for v in review.values()):
        raise ValueError("Invalid review text")
    return h, {"reviewed_fingerprint": previous["fingerprint"], "status": "unverified_interpretation",
               **{k: v.strip() for k,v in review.items()}}


def validate_path_question(raw):
    if not isinstance(raw,dict) or set(raw) != {"metric","expected_difference","rationale"}:
        raise ValueError("Invalid path question fields")
    if not isinstance(raw["metric"],str) or raw["metric"] not in QUESTIONS or raw["expected_difference"] not in ("higher","lower"):
        raise ValueError("Invalid path question")
    if not isinstance(raw["rationale"],str) or not 1 <= len(raw["rationale"].strip()) <= 600:
        raise ValueError("Invalid path rationale")
    return {**raw,"rationale":raw["rationale"].strip()}


PATH_PROMPT = OBSERVATION_PROMPT + """
追加課題：終点の方向だけでなく、そこに至る値動きの過程を研究する。
JSONの最上位に path_question を必ず追加する。形式は {"metric":"path_questions辞書のキー1つ","expected_difference":"higherまたはlower","rationale":"日本語600文字以内"}。
hypothesis.direction を基準に予想方向をプラス、逆方向をマイナスとする。path_questionは同じ母集団で事前に予想する比較差。終点の予想と過程の予想は別々に検証される。
10/20pipsは研究用の固定閾値であり、注文価格や損切り幅ではない。同じ15分足で上下10pipsに触れた場合は順序不明。close10_then_close20とclose10_then_originは10pips以上の終値を確認した後、別の足の終値でどちらが先に起きたか。全事例を分母とする。最初の終値が20pips以上でも後続足を必要とする。未解決は未解決のまま扱う。
previous_resultにpath_studyがある場合、reviewでは選んだ過程の指標を必ず考察し、終点結果との違い、逆方向への動き、順序不明、条件付き標本数など関連する限界を確認する。古い記録に過程の結果がなければ推測で補わない。
過程の一貫した符号は探索的な記述であり、取引利益や安全な出口の証明ではない。未来の値動きは検証ラベルのみ。"""


def validate_path_response(raw, previous, catalog):
    if not isinstance(raw,dict) or set(raw) != {"hypothesis","review","path_question"}:
        raise ValueError("Expected hypothesis, review and path question")
    h,review = validate_observed_response({k:raw[k] for k in ("hypothesis","review")},previous,catalog)
    return h,review,validate_path_question(raw["path_question"])
