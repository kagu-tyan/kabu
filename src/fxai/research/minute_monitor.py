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
 "reason":"何を待ち、次の判断で何を見たいか"}。
上下の価格は自分で選ぶ。片側だけ待つ場合は不要な側の価格と理由をnullにしてよい。少なくとも片側は指定する。
ポジションなしでは買い・売りを検討したい価格まで眠る。途中の値動きや時間経過では起きない。
保有中は利益側・逆行側の再判断価格を相場に応じて選ぶ。緊急保護ストップは別に維持する。
Pythonは1分おきに監視し、指定価格への到達時だけあなたを呼ぶ（保護ストップ等で決済された場合も通知する）。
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
    """Require at least one explicit price trigger; no timer or movement trigger."""
    if not isinstance(raw, dict):
        raise ValueError("watch_plan required")
    result = {}
    for key, reason_key, above in (("above_price", "above_reason", True), ("below_price", "below_reason", False)):
        value = raw.get(key)
        if value is None:
            result[key] = result[reason_key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid watch_plan " + key)
        if (above and value <= current_mid) or (not above and value >= current_mid):
            raise ValueError("Watch price must be on correct side of midpoint")
        result[key] = float(value)
        reason = raw.get(reason_key)
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
            raise ValueError("Invalid watch_plan " + reason_key)
        result[reason_key] = reason.strip()
    if result["above_price"] is None and result["below_price"] is None:
        raise ValueError("At least one watch price required")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid watch_plan reason")
    result["reason"] = reason.strip()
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
    if plan.get("above_price") is not None and high >= plan["above_price"]:
        reasons.append("above_price")
    if plan.get("below_price") is not None and low <= plan["below_price"]:
        reasons.append("below_price")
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
