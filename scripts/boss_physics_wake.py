"""Experimental attention policy on completed M1 only; not a trading rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

from boss_motion_context import _window
from fxai.research.boss_physics import M

VERSION = "physics-wake-v1"
WAKE_PROMPT = """【BOSS6・物理変化による起床】
market_notification は完了M1と現在までに使用可能なBOTH物理観測からPythonが生成した注意通知であり、方向・売買命令ではない。前回の判断から何が変わったかを再評価する。forming_m15は未完成足、recent_m1は完成足。予測horizon_barsは従来通り15分単位。保有中の通知は一時的逆行だけを理由とする決済を促すものではない。ストップや資金保護、売買の自主判断を維持する。通知の閾値は未検証の観察間隔の仮説で、相場法則ではない。"""


class PhysicsWake:
    def __init__(self, history, physics_at):
        self.t, self.c = history.t, history.c
        self.physics_at = physics_at
        self.cache = {}

    def _activity(self, ms):
        # The anchor becomes available one minute after each 15m boundary.
        key = ((ms-M)//(15*M))*(15*M)+M
        if key not in self.cache:
            self.cache[key] = self.physics_at(pd.Timestamp(key, unit="ms", tz="UTC"))
        p = self.cache[key]
        if p.get("activity_status") != "available":
            return None
        if not p.get("available_at") or pd.Timestamp(p["available_at"]).value//10**6 != key:
            return None
        return {k: float(p[k]) for k in ("Reach", "ActivityRatio")}

    def _motion(self, ms, old, holding):
        w = _window(self.t, self.c, ms, 5)
        long = _window(self.t, self.c, ms, 15)
        if w is None or long is None or old is None:
            return {}
        a, b = old["net_pips"], w["net_pips"]
        out = {}
        # Changes compared to the last actual AI review, not an arbitrary price.
        if not holding and w["travel_pips"] >= max(4, 1.8*old["travel_pips"]):
            out["activity_surge"] = w["travel_pips"]
        if abs(b-a) >= 3 and abs(b) >= 3 and w["eff"] >= .6 and not holding:
            out["directional_acceleration"] = b-a
        if a*b < 0 and abs(a) >= 2 and abs(b) >= (4 if holding else 3) and w["eff"] >= .6:
            out["direction_change"] = b
        if abs(a) >= 4 and abs(b) <= .35*abs(a) and w["travel_pips"] <= .65*old["travel_pips"]:
            out["deceleration"] = b
        if holding and abs(b-a) >= 5 and abs(b) >= 5 and w["eff"] >= .7:
            out["strong_motion_change"] = b-a
        return out

    def __call__(self, data, index, previous_index, holding):
        if previous_index is None:
            return [{"event": "initial_start"}]
        now = data.iloc[index].timestamp + pd.Timedelta(minutes=1)
        before = data.iloc[previous_index].timestamp + pd.Timedelta(minutes=1)
        elapsed = (now-before).total_seconds()/60
        if elapsed >= (15 if holding else 60):
            return [{"event": "scheduled_review", "elapsed_minutes": elapsed}]
        # Conservative cooldown; holding uses a stricter persistence requirement.
        if elapsed < (10 if holding else 5):
            return []
        ms, prev = now.value//10**6, before.value//10**6
        j = int(np.searchsorted(self.t, ms))
        k = int(np.searchsorted(self.t, prev))
        if j >= len(self.t) or self.t[j] != ms or self.t[k] != prev or j-k != elapsed:
            return []
        old = _window(self.t, self.c, prev, 5)
        results = [self._motion(ms-i*M, old, holding) for i in range(3 if holding else 2)]
        flags = set(results[0]).intersection(*(set(r) for r in results[1:]))
        # A change must persist in the same direction where a sign matters.
        flags = {f for f in flags if all(np.sign(r[f]) == np.sign(results[0][f]) for r in results)}
        events = [{"event": "physics_"+f, "observed": results[0][f],
                   "elapsed_minutes": elapsed, "persistence_minutes": len(results)}
                  for f in sorted(flags)]
        if not holding:
            a, b = self._activity(prev), self._activity(ms)
            if a and b:
                if abs(b["Reach"]-a["Reach"]) >= .15:
                    events.append({"event": "physics_reach_change", "before": a["Reach"], "now": b["Reach"]})
                x, y = a["ActivityRatio"], b["ActivityRatio"]
                if min(x,y) > 0 and max(x,y)/min(x,y) >= 1.5 and abs(x-y) >= .25:
                    events.append({"event": "physics_activity_ratio_change", "before": x, "now": y})
        return events
