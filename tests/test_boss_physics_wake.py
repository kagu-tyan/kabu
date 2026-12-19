import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from boss_physics_wake import PhysicsWake
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision
from test_boss_unlimited_replay import candles


def sample(n=180):
    ts = pd.date_range("2025-03-17", periods=n, freq="min", tz="UTC")
    close = 95 + np.arange(n)*.001
    close[101:] += np.minimum(np.arange(n-101)+1, 12)*.009
    return pd.DataFrame({"timestamp":ts, "close_mid":close})


def monitor(data, activity=lambda at: {}):
    history = SimpleNamespace(t=data.timestamp.to_numpy(dtype="datetime64[ms]").astype("int64")+60000,
                              c=data.close_mid.to_numpy())
    return PhysicsWake(history, activity)


class WakeTest(unittest.TestCase):
    def test_flat_cooldown_and_persistent_motion(self):
        d = sample()
        w = monitor(d)
        self.assertFalse(w(d,104,100,False))
        events = w(d,106,100,False)
        self.assertTrue(any(e["event"] == "physics_directional_acceleration" for e in events))
        self.assertFalse(w(d,106,100,True))
        self.assertEqual(w(d,115,100,True)[0]["event"], "scheduled_review")
        self.assertEqual(w(d,160,100,False)[0]["event"], "scheduled_review")
        # Re-evaluating at the new decision timestamp prevents repeats.
        self.assertFalse(w(d,107,106,False))

    def test_future_data_and_gap(self):
        d = sample()
        a = monitor(d)(d,106,100,False)
        future = d.copy()
        future.loc[107:, "close_mid"] += 10
        self.assertEqual(a, monitor(future)(future,106,100,False))
        self.assertEqual(a, monitor(d.iloc[:107])(d,106,100,False))
        self.assertFalse(monitor(d.drop(index=104))(d,106,100,False))

    def test_reach_availability_and_holding(self):
        d = sample()
        d["close_mid"] = 95 + np.arange(len(d))*.001
        calls = []
        def activity(at):
            calls.append(at)
            return {"activity_status":"available", "available_at":at.isoformat(),
                    "Reach":.2 if at.minute < 45 else .5, "ActivityRatio":1}
        w = monitor(d, activity)
        # index 100 known at 01:41; 105 known at 01:46.
        events = w(d,105,100,False)
        self.assertEqual([e["event"] for e in events],["physics_reach_change"])
        self.assertTrue(all(t <= d.iloc[105].timestamp+pd.Timedelta(minutes=1) for t in calls))
        self.assertFalse(w(d,110,100,True))

    def test_real_minute_engine_callback(self):
        # Generate a paired synthetic feed and aggregate identical M15 candles.
        m = candles(690*15)
        m["timestamp"] = pd.date_range("2023-01-02",periods=len(m),freq="min",tz="UTC")
        m15 = m.groupby(m.timestamp.dt.floor("15min")).agg({
            f"{k}_{side}": fn for side in ("bid","ask","mid")
            for k,fn in (("open","first"),("high","max"),("low","min"),("close","last"))
        }).reset_index()
        observed = []
        def attention(data,i,prior,holding):
            return [{"event":"test_wake"}] if prior is None or i-prior>=7 else []
        def decide(p):
            observed.append(p)
            return {**smoke_decision(p),"action":"WAIT"}
        r = replay(m15,decide,ReplayConfig(start_index=550,bars=3,max_calls=None),
                   minute_candles=m.iloc[15:],minute_attention=attention)
        self.assertFalse(r["stopped"])
        self.assertEqual(r["calls"],5)
        self.assertEqual(r["execution_interval_minutes"],1)
        self.assertTrue(all(p["market_notification"]==[{"event":"test_wake"}] for p in observed))
        self.assertEqual((pd.Timestamp(observed[1]["known_at"])-pd.Timestamp(observed[0]["known_at"])).total_seconds(),420)
        self.assertTrue(all(pd.Timestamp(p["completed_m15_known_at"])<=pd.Timestamp(p["known_at"]) for p in observed))


if __name__ == "__main__":
    unittest.main()
