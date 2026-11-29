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
各監視価格に対して watch_plan 内に above_intent / below_intent を追加する。価格がnullならintentもnull。
intent={"action":"BUY|SELL|WAIT|HOLD|EXIT","condition":"到達時に予定行動を実行する具体的な条件","invalidate":"予定を取り消す具体的な相場変化"}。
単なる再確認ではなく、到達時に何をする予定かを今決める。WAITを予定する場合も何が不足しているか具体化する。
起床時は minute_monitor.previous_plan の到達側intentを起点に判断する。条件が成立し取消条件がなければ予定行動を遂行する。
新情報で計画を変える自由はあるが、同じ確認を先送りするだけではなく、新しい事実と変更理由を明示する。
前回の価格到達があれば通常の判断JSONに plan_review={"status":"followed|revised|not_ready|not_applicable","reason":"前回の条件の成立状況、取消条件、新しく得た事実と今回の行動の理由"} を追加する。
上下両方到達した場合は順序不明として両方を評価する。決済通知のみならnot_applicableでもよい。
前回の監視計画と呼び出し理由から、計画遂行・変更の結果、待ち方やエントリーの改善も学べ。"""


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
        # Intent validation must not change price-trigger behavior.
        intent_key = "above_intent" if above else "below_intent"
        intent = raw.get(intent_key)
        if (isinstance(intent, dict)
                and intent.get("action") in ("BUY", "SELL", "WAIT", "HOLD", "EXIT")
                and all(isinstance(intent.get(k), str) and intent[k].strip()
                        for k in ("condition", "invalidate"))):
            result[intent_key] = {"action": intent["action"],
                                  "condition": intent["condition"].strip()[:600],
                                  "invalidate": intent["invalidate"].strip()[:600]}
        else:
            result[intent_key] = None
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


class MarketMonitor:
    """Market wake events only. Range state is held in memory, never persisted."""

    def __init__(self):
        self.bounds = None
        self.range_reset_index = -1
        self.edge_touched = {"upper": False, "lower": False}

    def check(self, data, index):
        row = data.iloc[index]
        events = []
        if index > 0:
            previous = data.iloc[index-1]
            if row["timestamp"] - previous["timestamp"] != pd.Timedelta(minutes=1):
                self.bounds = None
                self.edge_touched = {"upper": False, "lower": False}
                self.range_reset_index = index
                return events
        if float(row["high_mid"] - row["low_mid"]) >= 0.08 - 1e-9:
            events.append({"event": "minute_move", "range_pips": round(float(row["high_mid"]-row["low_mid"])/0.01, 2)})
        if self.bounds is not None:
            low, high = self.bounds
            close = float(row["close_mid"])
            if close >= high + 0.02 - 1e-9 or close <= low - 0.02 + 1e-9:
                events.append({"event": "range_breakout", "lower": low, "upper": high,
                               "direction": "up" if close > high else "down"})
                self.bounds = None
                self.edge_touched = {"upper": False, "lower": False}
                self.range_reset_index = index
            else:
                # Notify once per visit; rearm after a 2-pip retreat.
                for side, level, touched, retreated in (
                    ("upper", high, float(row["high_mid"]) >= high - 1e-9, float(row["high_mid"]) <= high - 0.02 + 1e-9),
                    ("lower", low, float(row["low_mid"]) <= low + 1e-9, float(row["low_mid"]) >= low + 0.02 - 1e-9),
                ):
                    if retreated:
                        self.edge_touched[side] = False
                    if touched and not self.edge_touched[side]:
                        events.append({"event": "range_edge_reached", "side": side, "level": level, "lower": low, "upper": high})
                        self.edge_touched[side] = True
            return events
        # Initial heuristic: 30 completed minutes, 5–20 pip band,
        # repeated alternating visits to both outer quarters of the band.
        start = index - 29
        if start < 0 or start <= self.range_reset_index:
            return events
        window = data.iloc[start:index+1]
        if not window["timestamp"].diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
            return events
        low, high = float(window["low_mid"].min()), float(window["high_mid"].max())
        width = high - low
        if not 0.05 - 1e-9 <= width <= 0.20 + 1e-9:
            return events
        visits = []
        for close in window["close_mid"]:
            side = -1 if close <= low + width*0.25 else 1 if close >= high-width*0.25 else 0
            if side and (not visits or visits[-1] != side):
                visits.append(side)
        if len(visits) >= 4:
            self.bounds = (low, high)
            self.edge_touched = {"upper": float(row["high_mid"]) >= high - 1e-9,
                                 "lower": float(row["low_mid"]) <= low + 1e-9}
            events.append({"event": "range_formed", "lower": low, "upper": high})
        return events
