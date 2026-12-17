"""Tests for causal historical BOSS features."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_boss_ai_replay import minute_features, causal_observation
from fxai.research.boss_physics import MODEL_VERSION


class HistoricalPhysics(unittest.TestCase):
    def test_minute_end_and_future_invariance(self):
        t = pd.date_range("2025-02-03 00:00", periods=300, freq="min", tz="UTC")
        close = 100+np.sin(np.arange(len(t))/5)*.05
        bars = pd.DataFrame(dict(timestamp=t,high_mid=close+.01,
                                 low_mid=close-.01,close_mid=close))
        m1 = minute_features(bars)
        now = t[210]
        self.assertEqual(m1.Time.iloc[0],t[1].value//10**6)
        model = dict(version=MODEL_VERSION,cutoff="2025-01-01T00:00:00+09:00",
                     n=100,activity=np.zeros((120,2)),clock=np.zeros((116,2)))
        before = causal_observation(m1,now,model)
        self.assertEqual(before["activity_status"],"available")
        m1.loc[m1.Time>now.value//10**6,["Close","High","Low"]] += 10
        self.assertEqual(before,causal_observation(m1,now,model))


if __name__=="__main__":
    unittest.main()
