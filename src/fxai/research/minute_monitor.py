"""Offline M1 market observation and model-owned wake plans; no order API."""
from __future__ import annotations

from datetime import timedelta
import math
import pandas as pd

MONITOR_PROMPT = """完成したM15足の相場構造と、今見えているM1足・形成中M15足を使って判断せよ。
horizon_barsは引き続き15分足の本数（8なら120分）。
全ての判断（BUY/SELL/WAIT/HOLD/EXIT）で次の監視計画watch_planを必ず返す。
watch_plan={"above_price":現在価格より上の注目価格,"above_reason":"その理由",
"below_price":現在価格より下の注目価格,"below_reason":"その理由",
"move_pips":最後の判断から何pips動けば再確認するか（正の数）,
"max_wait_minutes":何も起きなくても再確認するまでの分数（2〜60の整数）,
"reason":"何を待ち、次の判断で何を見たいか"}。
注目価格はあなた自身が相場から選ぶ。監視は2分おきに行い、価格への到達、値幅または期限で再びあなたを呼ぶ。
条件到達は売買注文ではない。その時点の相場を読み直して自分で判断する。
前回の監視計画と呼び出し理由から、待ち方やエントリーの改善も学べ。"""


def load_cached_minutes(start, end):
    """Only read existing local BID/ASK files. Never download or invent prices."""
    from fxai.config import AUDJPY
    from fxai.data.dukascopy import raw_m1_path, read_m1_candles, iter_dates
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    for day in iter_dates(start.date(), (end - pd.Timedelta(minutes=1)).date() + timedelta(days=1)):
        if day.weekday() >= 5:
            continue
        sides = []
        for side in ("BID", "ASK"):
            path = raw_m1_path(AUDJPY, day, side)
            if not path.is_file():
                raise FileNotFoundError(f"Cached M1 data missing: {path}")
            sides.append(read_m1_candles(path, AUDJPY, day, side))
        if sides[0].empty and sides[1].empty:
            continue
        merged = pd.merge(*sides, on="timestamp", how="inner", validate="one_to_one")
        if merged.empty:
            raise ValueError(f"No aligned M1 quotes: {day}")
        frames.append(merged)
    if not frames:
        raise ValueError("No cached M1 quotes in replay window")
    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data[(data["timestamp"] >= start) & (data["timestamp"] < end)].copy()
    for field in ("open", "high", "low", "close"):
        data[field+"_mid"] = (data[field+"_bid"] + data[field+"_ask"]) / 2
    return data


def validate_watch_plan(raw, current_mid):
    """Require useful explicit price levels, movement and a time limit."""
    if not isinstance(raw, dict):
        raise ValueError("watch_plan required")
    result = {}
    for key in ("above_price", "below_price", "move_pips"):
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid watch_plan " + key)
        result[key] = float(value)
    if not result["below_price"] < current_mid < result["above_price"]:
        raise ValueError("Watch levels must bracket current midpoint")
    delay = raw.get("max_wait_minutes")
    if type(delay) is not int or not 2 <= delay <= 60:
        raise ValueError("Invalid watch_plan max_wait_minutes")
    result["max_wait_minutes"] = delay
    for key in ("above_reason", "below_reason", "reason"):
        value = raw.get(key)
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= 600:
            raise ValueError("Invalid watch_plan " + key)
        result[key] = value.strip()
    return result


def wake_reasons(plan, path, anchor_mid, elapsed_minutes):
    """Read only completed M1 candles since the previous check."""
    if plan is None:
        return ["missing_plan"]
    if plan.get("fallback"):
        return ["invalid_plan_recheck"]
    high, low = float(path["high_mid"].max()), float(path["low_mid"].min())
    # M1 midpoint highs/lows are quote-extrema approximations, not tick fills.
    reasons = []
    if high >= plan["above_price"]:
        reasons.append("above_price")
    if low <= plan["below_price"]:
        reasons.append("below_price")
    if max(abs(high-anchor_mid), abs(low-anchor_mid)) / .01 >= plan["move_pips"]:
        reasons.append("move_pips")
    if elapsed_minutes >= plan["max_wait_minutes"]:
        reasons.append("deadline")
    return reasons


def partial_m15(data, index):
    """Aggregate only minutes closed as of index; never use final M15 OHLC."""
    row = data.iloc[index]
    known = row["timestamp"] + pd.Timedelta(minutes=1)
    opening = known.floor("15min")
    if opening == known:
        return None
    path = data.iloc[:index+1]
    path = path[path["timestamp"] >= opening]
    if path.empty:
        return None
    return {"bar": opening.isoformat(), "known_at": known.isoformat(),
            "minutes_observed": len(path), "minutes_elapsed": int((known-opening).total_seconds()/60),
            "open_mid": float(path.iloc[0]["open_mid"]), "high_mid": float(path["high_mid"].max()),
            "low_mid": float(path["low_mid"].min()), "close_mid": float(path.iloc[-1]["close_mid"])}
