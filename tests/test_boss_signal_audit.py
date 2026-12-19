"""No API calls. Fixture candidate set cross-checked against saved SOURCE45."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_boss_signals import M, scan, overlay, attach_ai, clean_minutes


class SignalAudit(unittest.TestCase):
    def test_original_fixture_and_causal_prefix(self):
        rng=np.random.default_rng(8)
        t=pd.date_range("2025-03-03",periods=14*1440,freq="min",tz="UTC")
        t=t[t.dayofweek<5].to_numpy(dtype="datetime64[ms]").astype("int64")
        c=95+np.cumsum(rng.normal(0,.019,len(t)))
        w=rng.uniform(.018,.055,len(t))
        b=pd.DataFrame(dict(Time=t,High=c+w/2,Low=c-w/2,Close=c,Bid=c-.002,Ask=c+.002))
        start,end=t[0],t[-1]-90*M
        rows=scan(b,start,end)
        expected=[("11 12:19","BUY"),("11 21:44","BUY"),("11 23:34","SELL"),
                  ("12 01:29","BUY"),("12 01:32","SELL"),("12 02:49","BUY"),
                  ("12 07:30","SELL"),("12 12:01","SELL"),("12 16:53","SELL"),
                  ("12 16:57","SELL"),("12 20:17","BUY"),("12 20:20","SELL"),
                  ("13 04:18","BUY"),("13 04:21","SELL"),("14 01:01","SELL"),
                  ("14 02:19","SELL"),("14 07:03","BUY"),("14 07:34","SELL"),("14 09:56","SELL")]
        actual=[(pd.Timestamp(x["entry_ms"],unit="ms",tz="UTC").strftime("%d %H:%M"),x["direction"])
                for x in rows if x["stage"]=="v1_candidate"]
        self.assertEqual(actual,expected)
        self.assertEqual(rows,scan(b[b.Time<=end],start,end))
        m={"cutoff":"2024-01-01T00:00:00Z","activity":np.zeros((120,2)).tolist()}
        m["activity"][0][0]=.3
        eligible=[r for r in overlay(rows,b,m) if r["stage"] in ("v2_candidate","v2_excluded")]
        self.assertEqual(len(eligible),19)
        self.assertGreater(sum(r["stage"]=="v2_excluded" for r in eligible),0)
        for row in eligible:
            if row["reach"] is not None:
                self.assertEqual(row["stage"],"v2_excluded")
                self.assertTrue(M<=row["entry_ms"]-row["reach_anchor_ms"]<=16*M)

    def test_match_at_exact_time_vs_later_observation(self):
        t=pd.Timestamp("2025-03-17T06:15:00Z").value//10**6
        rows=[{"entry_ms":t},{"entry_ms":t-M},{"entry_ms":t+M}]
        r=attach_ai(rows,[{"known_at":"2025-03-17T06:15:00Z","action":"WAIT"}])
        self.assertEqual(r[0]["exact_ai_action"],"WAIT")
        self.assertIsNone(r[1]["exact_ai_action"])
        self.assertEqual(r[1]["next_ai_delay_minutes"],1)
        self.assertIsNone(r[2]["next_ai_delay_minutes"])

    def test_zero_volume_flat_filter(self):
        raw=pd.DataFrame({"timestamp":pd.date_range("2025-03-17",periods=3,freq="min",tz="UTC")})
        for side,price in (("bid",95.),("ask",95.004)):
            for k in ("open","high","low","close"):
                raw[f"{k}_{side}"]=price
            raw[f"volume_{side}"]=[1,0,1]
        b,removed=clean_minutes(raw)
        self.assertEqual(removed,1)
        self.assertEqual(len(b),2)
        self.assertEqual(b.Time.iloc[1]-b.Time.iloc[0],2*M)


if __name__=="__main__":
    unittest.main()
