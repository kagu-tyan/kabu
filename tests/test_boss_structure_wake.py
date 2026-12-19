import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from boss_structure_wake import StructureWake


def feed():
    ts = pd.date_range("2025-03-17", periods=200, freq="min", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "close_mid": 95-np.arange(len(ts))*.003})


def wake(d, activity=lambda at: {}):
    h = SimpleNamespace(t=d.timestamp.to_numpy(dtype="datetime64[ms]").astype("int64")+60000,
                        c=d.close_mid.to_numpy())
    return StructureWake(h, activity)


def reversal():
    d = feed()
    d.loc[101:, "close_mid"] = d.loc[100, "close_mid"]+np.arange(1,len(d)-100)*.009
    return d


class StructureTest(unittest.TestCase):
    def test_sustained_reversal_and_cooldown(self):
        d = reversal()
        w = wake(d)
        self.assertFalse(w(d,114,100,False))
        events = w(d,117,100,False)
        self.assertIn("structure_direction_change", [e["event"] for e in events])
        ev = next(e for e in events if e["event"]=="structure_direction_change")
        self.assertEqual(ev["direction"], 1)
        self.assertEqual(ev["persistence_minutes"], 3)
        self.assertEqual(set(ev["windows"]), {"15","30"})
        json.dumps(events, allow_nan=False)
        self.assertFalse(w(d,118,117,False))

    def test_isolated_impulse_no_early_wake(self):
        d = feed()
        d["close_mid"] = 95
        d.loc[106:110,"close_mid"] += np.arange(1,6)*.02
        d.loc[111:,"close_mid"] += .1
        w = wake(d)
        self.assertTrue(all(not w(d,i,100,False) for i in range(101,160)))
        self.assertEqual(w(d,160,100,False)[0]["event"], "scheduled_review")

    def test_reach_without_structure_does_not_wake(self):
        d = feed()
        w = wake(d, lambda at: {"activity_status":"available", "available_at":at.isoformat(),
                                "Reach":float(at.minute>=45),"ActivityRatio":1})
        self.assertFalse(w(d,120,100,False))
        self.assertEqual(w(d,115,100,True)[0]["event"],"scheduled_review")
        self.assertEqual(w(d,100,None,False)[0]["event"],"initial_start")

    def test_holding_still_supports_strong_change(self):
        d = reversal()
        d.loc[101:,"close_mid"] = d.loc[100,"close_mid"]+np.arange(1,len(d)-100)*.015
        self.assertFalse(wake(d)(d,109,100,True))
        self.assertIn("structure_direction_change", [e["event"] for e in wake(d)(d,114,100,True)])

    def test_activity_without_direction_and_deceleration(self):
        d = feed()
        d["close_mid"] = 95
        d.loc[101:,"close_mid"] += (np.arange(1,len(d)-100)%2)*.02
        events = wake(d)(d,117,100,False)
        activity = next(e for e in events if e["event"] == "structure_activity_surge")
        self.assertIsNone(activity["direction"])
        self.assertFalse(wake(d)(d,114,100,True))
        quiet = feed()
        quiet["close_mid"] = 95+np.arange(len(quiet))*.009
        quiet.loc[101:,"close_mid"] = quiet.loc[100,"close_mid"]
        self.assertIn("structure_deceleration", [e["event"] for e in wake(quiet)(quiet,120,100,False)])

    def test_no_future_or_gap(self):
        d = reversal()
        a = wake(d)(d,117,100,False)
        self.assertTrue(a)
        future = d.copy()
        future.loc[118:,"close_mid"] += 100
        self.assertEqual(a,wake(future)(future,117,100,False))
        self.assertEqual(a,wake(d.iloc[:118])(d,117,100,False))
        self.assertFalse(wake(d.drop(index=109))(d,117,100,False))
        self.assertFalse(wake(d.drop(index=85))(d,117,100,False))


if __name__ == "__main__":
    unittest.main()
