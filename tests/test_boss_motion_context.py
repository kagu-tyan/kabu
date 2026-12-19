import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from boss_motion_context import MotionHistory, M, remove_profit_pressure, AGGRESSIVE_LINES


def raw_minutes(n=300):
    t=pd.date_range("2025-03-17T00:00:00Z",periods=n,freq="min")
    c=95+np.arange(n)*.001
    raw=pd.DataFrame(dict(timestamp=t))
    for side,offset in (("bid",-.002),("ask",.002)):
        for k,change in (("open",-.0005),("high",.001),("low",-.001),("close",0)):
            raw[f"{k}_{side}"]=c+offset+change
        raw[f"volume_{side}"]=1
    return raw


class MotionContextTest(unittest.TestCase):
    def test_windows_prefix_and_candidate_availability(self):
        raw=raw_minutes()
        now=pd.Timestamp("2025-03-17T02:00:00Z")
        t=now.value//10**6
        model={"cutoff":"2024-01-01T00:00:00Z","activity":np.zeros((120,2)).tolist()}
        events=[{"entry_ms":t-M,"signal_ms":t-22*M,"stage":"v2_candidate","direction":"BUY"},
                {"entry_ms":t+M,"signal_ms":t-20*M,"stage":"v2_candidate","direction":"SELL"}]
        with patch("boss_motion_context.scan",return_value=events),patch("boss_motion_context.overlay",side_effect=lambda rows,*a: rows):
            whole=MotionHistory(raw,now,now+pd.Timedelta(hours=2),model)
            part=MotionHistory(raw[raw.timestamp<now],now,now,model)
            physics={"anchor":(now-pd.Timedelta(minutes=15)).isoformat()}
            a=whole.packet(now,physics); b=part.packet(now,physics)
            self.assertEqual(a,b)
            self.assertAlmostEqual(a["windows"]["60"]["net_pips"],6)
            self.assertAlmostEqual(a["windows"]["60"]["eff"],1)
            self.assertEqual(a["same_sign_run"]["minutes"],60)
            self.assertEqual(len(a["evaluated_candidates"]),1)
            self.assertEqual(a["activity_anchor"]["target_remaining_minutes"],45)
            json.dumps(a,allow_nan=False)

    def test_missing_minute_not_bridged(self):
        raw=raw_minutes().drop(index=118)
        start=pd.Timestamp("2025-03-17T02:00Z")
        model={"cutoff":"2024-01-01T00:00:00Z","activity":np.zeros((120,2)).tolist()}
        h=MotionHistory(raw,start,start+pd.Timedelta(hours=1),model)
        a=h.packet(start,{})
        self.assertIsNone(a["windows"]["5"])
        self.assertEqual(a["same_sign_run"]["minutes"],0)
        self.assertEqual(h.packet(start-pd.Timedelta(minutes=1),{})["status"],"missing_current_minute")

    def test_profit_pressure_only_three_lines(self):
        p="before\n"+"\n".join(AGGRESSIVE_LINES)+"\nafter"
        self.assertEqual(remove_profit_pressure(p),"before\nafter")


if __name__=="__main__":
    unittest.main()
