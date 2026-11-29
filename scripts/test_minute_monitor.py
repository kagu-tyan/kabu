"""No-network, no-API checks of causal minute monitoring and trade timing."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fxai.config import AUDJPY
from fxai.data.resample import m1_to_m15
from fxai.research.minute_monitor import partial_m15, validate_watch_plan, wake_reasons
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision


def plan(mid, *, above=.5):
    return {"above_price": mid+above, "below_price": mid-.5,
            "above_reason": "above", "below_reason": "below", "reason": "observe"}


def fixture():
    n = 640*15
    times = pd.date_range("2024-01-02", periods=n, freq="1min", tz="UTC")
    i = np.arange(n)
    price = 96.0 + .005*np.sin(i/13) + i*.00002 + .04*(i >= 601*15)
    data = pd.DataFrame({"timestamp": times})
    for side, offset in (("bid", -.001), ("ask", .001), ("mid", 0)):
        data["open_"+side] = price+offset
        data["high_"+side] = price+offset+.001
        data["low_"+side] = price+offset-.001
        data["close_"+side] = price+offset+.0002
    return data, m1_to_m15(data, AUDJPY, drop_weekends=False)


class MinuteMonitorTests(unittest.TestCase):
    def test_watch_plan_and_transient_touch(self):
        p = validate_watch_plan(plan(96, above=.025), 96)
        path = pd.DataFrame({"high_mid": [96.03, 96.01], "low_mid": [95.99, 96.0]})
        self.assertEqual(wake_reasons(p, path, 96, 2), ["above_price"])
        with self.assertRaises(ValueError):
            validate_watch_plan({}, 96)
        with self.assertRaises(ValueError):
            validate_watch_plan(plan(96, above=-.1), 96)
        self.assertEqual(wake_reasons(p, path.iloc[1:], 96, 600), [])
        one = validate_watch_plan({**plan(96), "above_price": None, "above_reason": None}, 96)
        self.assertEqual(wake_reasons(one, path, 96, 600), [])

    def test_partial_does_not_see_future(self):
        m1, _ = fixture()
        sample = m1.iloc[15:30].reset_index(drop=True)
        partial = partial_m15(sample, 1)
        self.assertEqual(partial["minutes_observed"], 2)
        self.assertEqual(partial["high_mid"], float(sample.iloc[:2]["high_mid"].max()))
        sample.loc[2:, "high_mid"] = 200
        self.assertEqual(partial, partial_m15(sample, 1))
        self.assertIsNone(partial_m15(sample, 14))

    def test_replay_wake_entry_and_horizon(self):
        m1, m15 = fixture()
        self.assertEqual(len(m15), 640)
        start = 600
        known = m15.iloc[start]["timestamp"]+pd.Timedelta(minutes=15)
        calls = []
        def decide(packet):
            calls.append(packet)
            raw = smoke_decision(packet)
            mid = packet["current_mid"]
            raw["action"] = "WAIT" if len(calls) == 1 or len(calls)>3 else "BUY" if len(calls)==2 else "EXIT"
            raw["watch_plan"] = plan(mid, above=.025 if len(calls)==1 else .0001 if len(calls)==2 else .5)
            return raw
        config = ReplayConfig(start_index=start, bars=24, max_calls=20,
                              forecast_horizon=4, wait_learning=True, post_exit_learning=True)
        result = replay(m15, decide, config, minute_candles=m1.iloc[580*15:].copy())
        self.assertFalse(result["stopped"], result["journal"][-1:] )
        self.assertGreater(len(calls), 0, result["decision_gate"])
        self.assertEqual(pd.Timestamp(calls[0]["known_at"]), known)
        self.assertEqual(pd.Timestamp(calls[1]["known_at"]), known+pd.Timedelta(minutes=1))
        self.assertIn("above_price", calls[1]["minute_monitor"]["reasons"])
        self.assertEqual(calls[1]["forming_m15"]["minutes_observed"], 1)
        self.assertEqual(pd.Timestamp(calls[1]["completed_m15_known_at"]), known)
        self.assertEqual(result["minute_monitor"]["invalid_plans"], 0)
        self.assertGreater(result["minute_monitor"]["checks"], result["calls"])
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(pd.Timestamp(result["trades"][0]["entry_bar"]), known+pd.Timedelta(minutes=1))
        self.assertEqual(pd.Timestamp(result["trades"][0]["exit_bar"]), known+pd.Timedelta(minutes=2))
        f = result["forecasts"][0]
        self.assertEqual(f["status"], "scored")
        self.assertEqual(pd.Timestamp(f["known_at"]), known+pd.Timedelta(hours=1))
        self.assertEqual(pd.Timestamp(result["wait_reviews"][0]["known_at"]), known+pd.Timedelta(hours=1))
        self.assertTrue(result["post_exit_reviews"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
