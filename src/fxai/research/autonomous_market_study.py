"""Bounded hypothesis generation and descriptive testing. No orders or eval()."""
from __future__ import annotations

import hashlib
import json
import numpy as np
from fxai.research.market_study import HORIZONS, observations, compare, evidence_status

POLICY = "autonomous_market_study_v1"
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


def evaluate(frame, hypothesis):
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
    return {"hypothesis": h, "fingerprint": fingerprint(h), "status": status, "reasons": reasons,
            "primary": compact(a), "overlapping_sensitivity": compact(b)}


def brief(record):
    def compact(periods):
        return {name: {"events": p["event"]["n"], "matched_events": p["matched_event_n"],
                       "matched_controls": p["matched_control_n"], "months": len(p["monthly"]),
                       "difference": p["matched"]["difference"] if p["matched"] else None}
                for name,p in periods.items()}
    return {"hypothesis": record["hypothesis"], "fingerprint": record["fingerprint"],
            "status": record["status"], "reasons": record["reasons"],
            "primary": compact(record["primary"]), "overlapping_sensitivity": compact(record["overlapping_sensitivity"])}


class Research:
    def __init__(self, candles):
        self.candles = candles
        self.frames = {}

    def evaluate(self, raw):
        h = validate(raw)
        horizon = h["horizon_bars"]
        if horizon not in self.frames:
            self.frames[horizon] = observations(self.candles, horizon, all_anchors=True, all_regimes=True)
        return evaluate(self.frames[horizon], h)
