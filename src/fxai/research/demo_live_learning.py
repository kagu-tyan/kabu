"""Matured, separately labelled live-demo experience. No orders or model calls."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pandas as pd

from fxai.research.trader_experience_bank import classify_outcome, retrieve_experience
from fxai.research.wait_review import review_wait

PIP = 0.01
MINUTE = timedelta(minutes=1)


def stamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Timezone-aware observation required")
    return dt.astimezone(timezone.utc)


def ceil_minute(dt):
    base = dt.replace(second=0, microsecond=0)
    return base if base == dt else base + MINUTE


def deal_time(deal, offset):
    seconds = deal.get("time_msc", 0)/1000 or deal["time"]
    return datetime.fromtimestamp(seconds-offset, timezone.utc)


def bar_mid(bar):
    return float(bar["close_bid"]) + float(bar["recorded_spread_pips"])*PIP/2


def memory(decision, outcome, *, key, known_at):
    origin = decision["known_at"]
    return {"memory_id": key, "known_at": known_at, "decision_at": origin,
            "month_of_year": origin[5:7], "action": decision["action"],
            "context": decision["observed_context"], "market_read": decision.get("market_read"),
            "reason": decision.get("reason"), "opportunity_review": decision.get("opportunity_review"),
            "forecast": decision["forecast"], "outcome": outcome,
            "outcome_label": classify_outcome(outcome)}


class LiveLearning:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS decisions (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        self.db.commit()

    def close(self):
        self.db.close()

    def remember(self, decisions):
        with self.db:
            for decision in decisions:
                if not all(k in decision for k in ("known_at","observed_context","forecast","origin_mid","action")):
                    continue
                stamp(decision["known_at"])
                self.db.execute("INSERT OR IGNORE INTO decisions VALUES (?,?)",
                                (decision["known_at"], json.dumps(decision, ensure_ascii=False, allow_nan=False)))

    def _put(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?)",
                            (key, json.dumps(value, ensure_ascii=False, allow_nan=False)))

    def _reviews(self):
        return {key: json.loads(body) for key, body in self.db.execute("SELECT id,body FROM reviews")}

    def mature(self, state, bars, *, now, offset, config):
        """Use only completed minutes visible at now. Gaps never fabricate fills."""
        self.remember(state.data["recent"])
        self.remember([p["original_decision"] for p in state.data["closed"]])
        if state.data["position"]:
            self.remember([state.data["position"]["original_decision"]])
        reviews = self._reviews()
        visible = sorted((b for b in bars if b["complete"] and stamp(b["end"]) <= now),
                         key=lambda b: stamp(b["start"]))
        ends = {stamp(b["end"]): b for b in visible}
        if not visible:
            return
        # MT5 M1 OHLC is BID; ASK is an explicitly approximate bar-spread shadow.
        rows = []
        for b in visible:
            row = {"timestamp": stamp(b["start"])}
            spread = float(b["recorded_spread_pips"])*PIP
            for field in ("open","high","low","close"):
                bid = float(b[field+"_bid"])
                row.update({field+"_bid":bid, field+"_ask":bid+spread, field+"_mid":bid+spread/2})
            rows.append(row)
        frame = pd.DataFrame(rows)
        starts = {row["timestamp"]: i for i,row in enumerate(rows)}
        now_text = now.isoformat()

        def add(key, body):
            self._put(key, body)
            reviews[key] = body

        for (body,) in self.db.execute("SELECT body FROM decisions").fetchall():
            d = json.loads(body)
            key = "forecast:"+d["known_at"]
            origin = stamp(d["known_at"])
            h = int(d["forecast"]["horizon_bars"])
            target = ceil_minute(origin + timedelta(minutes=15*h))
            if target > now or origin > now:
                continue
            if key not in reviews and target in ends:
                actual = (bar_mid(ends[target])-float(d["origin_mid"]))/PIP
                predicted = float(d["forecast"]["expected_move_pips"])
                add(key, {"kind":"forecast","known_at":now_text,"origin":d["known_at"],
                          "observed_at":target.isoformat(),"horizon_bars":h,"predicted_pips":predicted,
                          "actual_pips":round(actual,6),"actual_minus_predicted_pips":round(actual-predicted,6),
                          "source":"completed_m1_bid_plus_recorded_half_spread_estimate"})
            key = "wait:"+d["known_at"]
            if d["action"] != "WAIT" or key in reviews:
                continue
            i = starts.get(ceil_minute(origin)-MINUTE)
            j = starts.get(target-MINUTE)
            if i is None or j is None or j-i != 15*h:
                # A missing minute (including a weekend) is not a completed shadow.
                continue
            segment = frame.iloc[i:j+1].copy().reset_index(drop=True)
            segment.loc[0,"close_mid"] = float(d["origin_mid"])
            review = review_wait(segment, {**d,"origin_index":0}, config, len(segment)-1, scale=15)
            if not review:
                continue
            review.update(kind="wait", known_at=now_text, observed_at=target.isoformat(),
                          source="hypothetical_wait_shadow_using_estimated_ask_bars", actual_pnl_yen=0)
            if review["status"] == "completed":
                outcome = {"type":"wait_shadow","source":review["source"],
                           "classification":review["classification"],
                           "actual_midpoint_pips":review["actual_midpoint_pips"],
                           "buy_pnl_pips":review["buy"]["pnl_pips"],
                           "sell_pnl_pips":review["sell"]["pnl_pips"]}
                review["memory"] = memory(d,outcome,key=key,known_at=now_text)
            add(key,review)

        for p in state.data["closed"]:
            d = p["original_decision"]
            if not all(k in d for k in ("observed_context","forecast","known_at")):
                continue
            entry = p.get("entry_evidence",{}).get("deal")
            closure = p["closure_evidence"]
            exits = closure.get("deals") or ([closure["deal"]] if closure.get("deal") else [])
            if not entry or not exits:
                continue
            if any(int(e["position_id"]) != p["identifier"] for e in [entry]+exits):
                raise RuntimeError("Live learning deal identity mismatch")
            total = sum(float(e["volume"]) for e in exits)
            if total <= 0 or abs(total-float(entry["volume"]))>1e-8:
                raise RuntimeError("Live learning requires complete closure")
            exit_time = max(deal_time(e,offset) for e in exits)
            if exit_time > now:
                continue
            key = "trade:"+str(p["identifier"])
            exit_price = sum(float(e["price"])*float(e["volume"]) for e in exits)/total
            side = p["side"]
            pnl_pips = side*(exit_price-float(entry["price"]))/PIP
            net = sum(float(e.get(k,0)) for e in [entry]+exits for k in ("profit","commission","swap","fee"))
            forecast = reviews.get("forecast:"+d["known_at"])
            target = ceil_minute(exit_time+timedelta(minutes=15*int(d["forecast"]["horizon_bars"])))
            post = ends.get(target) if target<=now else None
            prev = reviews.get(key)
            if prev and (prev.get("original_forecast") is not None or forecast is None) and (prev.get("post_exit") is not None or post is None):
                continue
            outcome = {"type":"executed_trade","source":"confirmed_mt5_demo_deals",
                       "side":"BUY" if side==1 else "SELL","pnl_yen":round(net,6),
                       "pnl_pips":round(pnl_pips,6),"actual_exit_pips":round(pnl_pips,6),
                       "exit_reason":"broker_confirmed","exit_reason_codes":[e.get("reason") for e in exits],
                       "original_horizon_signed_direction_pips":round(side*forecast["actual_pips"],6) if forecast else None}
            body = {"kind":"trade","known_at":now_text,"origin":d["known_at"],
                    "entry_at":deal_time(entry,offset).isoformat(),"exit_at":exit_time.isoformat(),
                    "entry_price":entry["price"],"exit_price":exit_price,"outcome":outcome,
                    "original_decision":d,"position_reviews":p["reviews"][-6:],
                    "original_forecast":forecast or (prev or {}).get("original_forecast"),
                    "post_exit":({"observed_at":target.isoformat(),"signed_move_pips":round(side*(bar_mid(post)-exit_price)/PIP,6),
                                  "source":"completed_m1_mid_estimate_not_executable_pnl"} if post else (prev or {}).get("post_exit"))}
            if body["original_forecast"] and outcome["original_horizon_signed_direction_pips"] is None:
                outcome["original_horizon_signed_direction_pips"]=round(side*body["original_forecast"]["actual_pips"],6)
            body["memory"]=memory(d,outcome,key=key,known_at=now_text)
            add(key,body)

    def packet(self, context, now, previous_known_at=None):
        rows = [r for r in self._reviews().values() if stamp(r["known_at"])<=now]
        rows.sort(key=lambda r: stamp(r["known_at"]))
        previous = stamp(previous_known_at) if previous_known_at else None
        def recent(kind, n):
            return [{k:v for k,v in row.items() if k!="memory"} for row in rows if row["kind"]==kind][-n:]
        forecasts = recent("forecast",6)
        new = [r for r in forecasts if previous is None or stamp(r["known_at"])>previous]
        waits = recent("wait",3)
        memories = [r["memory"] for r in rows if "memory" in r]
        return {"forecast_feedback":{"newly_resolved":new,"latest_resolved":forecasts,
                                     "required_review":new[-1] if new else None,
                                     "warning":"Estimated M1 midpoint at first full minute after horizon; overlapping forecasts are not independent."},
                "wait_learning":{"newly_available_count":sum(previous is None or stamp(r["known_at"])>previous for r in rows if r["kind"]=="wait"),
                                 "newly_available":[r for r in waits if previous is None or stamp(r["known_at"])>previous],
                                 "related":[],"warning":"WAIT actual PnL is zero. Independent fixed-risk shadows use estimated ASK bars; not actual broker trades."},
                "live_trade_reviews":recent("trade",3),
                "live_trader_experience":retrieve_experience(memories,context,limit=15,known_at=now.isoformat()),
                "live_learning_note":"Use feedback to explain learning_update. Distinguish confirmed demo fills, estimated price feedback and hypothetical WAIT comparisons. No fixed trade rule is imposed."}
