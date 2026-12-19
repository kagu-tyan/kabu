"""BOSS7 experimental attention: sustained M15/M30 structure, observed each M1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from boss_motion_context import _window
from boss_physics_wake import PhysicsWake
from fxai.research.boss_physics import M, PIP

VERSION = "physics-structure-wake-v1"


class StructureWake(PhysicsWake):
    """Same execution and prompt as BOSS6; change only when AI is called.

    Thresholds are experimental attention settings, not trading signals.
    Overlapping windows are corroboration, not independent samples.
    """

    def _windows(self, ms):
        return {n: _window(self.t, self.c, ms, n) for n in (15, 30)}

    def _structure(self, ms, old, holding):
        current = self._windows(ms)
        first = _window(self.t, self.c, ms-8*M, 7)
        second = _window(self.t, self.c, ms, 8)
        if any(w is None for w in (*current.values(), *old.values(), first, second)):
            return {}
        a, b = old[15], current[15]
        c, d = old[30], current[30]
        n15, n30 = b["net_pips"], d["net_pips"]
        delta15 = n15-a["net_pips"]
        delta30 = n30-c["net_pips"]
        direction = np.sign(n15)
        j = int(np.searchsorted(self.t, ms))
        # Continuity already proved by _window(..., 15).
        moves = np.diff(self.c[j-15:j+1])/PIP
        halves = (moves[:7], moves[7:])
        directional_breadth = all(np.count_nonzero(direction*h >= .15) >= 3 for h in halves)
        activity_breadth = all(np.count_nonzero(np.abs(h) >= .15) >= 3 for h in halves)
        # Require more than one short impulse: the current 15 minutes
        # have two disjoint halves, both supporting the new direction.
        sustained = (direction != 0 and directional_breadth and
                     direction*first["net_pips"] >= 1.5 and
                     direction*second["net_pips"] >= 1.5 and
                     direction*delta15 >= (7 if holding else 5) and
                     direction*delta30 >= (9 if holding else 6) and
                     abs(n15) >= (7 if holding else 5) and
                     b["eff"] >= (.55 if holding else .45))
        events = {}
        if sustained:
            name = "structure_direction_change" if a["net_pips"]*n15 < 0 and abs(a["net_pips"])>=3 else "structure_directional_change"
            events[name] = float(direction)
        if not holding:
            # Elevated travel on both horizons AND both halves of M15.
            floor = max(.55, 1.25*c["travel_pips"]/30)
            if (activity_breadth and b["travel_pips"] >= max(12, 1.5*a["travel_pips"]) and
                    d["travel_pips"] >= max(20, 1.25*c["travel_pips"]) and
                    first["travel_pips"]/7 >= floor and second["travel_pips"]/8 >= floor):
                events["structure_activity_surge"] = 1.0
        # Sustained quietening compared to the last decision, not one slow minute.
        if (abs(a["net_pips"]) >= 6 and abs(c["net_pips"]) >= 9 and
                abs(n15) <= .5*abs(a["net_pips"]) and
                abs(n30) <= .65*abs(c["net_pips"]) and
                b["travel_pips"] <= .7*a["travel_pips"] and
                d["travel_pips"] <= .8*c["travel_pips"]):
            events["structure_deceleration"] = 0.0
        return events

    def __call__(self, data, index, previous_index, holding):
        if previous_index is None:
            return [{"event": "initial_start"}]
        now = data.iloc[index].timestamp + pd.Timedelta(minutes=1)
        before = data.iloc[previous_index].timestamp + pd.Timedelta(minutes=1)
        elapsed = (now-before).total_seconds()/60
        if elapsed >= (15 if holding else 60):
            return [{"event": "scheduled_review", "elapsed_minutes": elapsed}]
        if elapsed < (10 if holding else 15):
            return []
        ms, prev = now.value//10**6, before.value//10**6
        j, k = int(np.searchsorted(self.t, ms)), int(np.searchsorted(self.t, prev))
        if j >= len(self.t) or k >= len(self.t) or self.t[j] != ms or self.t[k] != prev or j-k != elapsed:
            return []
        old = self._windows(prev)
        results = [self._structure(ms-i*M, old, holding) for i in range(3)]
        flags = set(results[0]).intersection(*(set(r) for r in results[1:]))
        flags = {f for f in flags if all(r[f] == results[0][f] for r in results)}
        if not flags:
            return []
        current = self._windows(ms)
        evidence = {str(n): {phase: {k: w[k] for k in ("net_pips", "travel_pips", "eff")}
                            for phase, w in (("before", old[n]), ("now", current[n]))}
                    for n in (15, 30)}
        events = [{"event": f, "direction": results[0][f] if f in ("structure_direction_change", "structure_directional_change") else None, "elapsed_minutes": elapsed,
                   "persistence_minutes": 3, "windows": evidence} for f in sorted(flags)]
        # Reach is complementary, not a standalone early wake in BOSS7.
        a, b = self._activity(prev), self._activity(ms)
        if a and b:
            for event in events:
                event["activity_context"] = {"before": a, "now": b}
        return events
