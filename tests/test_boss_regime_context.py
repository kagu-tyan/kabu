import sys
from pathlib import Path
import unittest
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from boss_regime_context import regime_context
from fxai.research.boss_physics import M
from run_boss_ai_replay import parse_args


class RegimeTests(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(1001,dtype=np.int64)*M
        self.c=np.full(len(self.t),100.1)
        self.c[240:301]=np.linspace(100,100.2,61)
        # Six traversals following the first lower-band visit.
        for k in range(7):
            a=301+k*15
            self.c[a:a+15]=100 if k%2==0 else 100.2
        self.c[406:]=100.1

    def at(self,i,t=None,c=None):
        return regime_context(self.t if t is None else t,self.c if c is None else c,
                              pd.Timestamp(self.t[i],unit="ms",tz="UTC"))

    def test_confirmation_not_retroactive(self):
        self.assertIsNone(self.at(390)["range_candidate"])
        r=self.at(400)["range_candidate"]
        self.assertEqual(r["complete_round_trips"],3)
        self.assertEqual(r["status"],"active")
        self.assertEqual(r["confirmed_at"],pd.Timestamp(self.t[391],unit="ms",tz="UTC").isoformat())
        self.assertEqual(r["last_traversal_minutes"],[15]*6)

    def test_break_and_no_retroactive_repair(self):
        self.c[410]=100.3
        r=self.at(411)["range_candidate"]
        self.assertEqual(r["status"],"broken")
        self.assertEqual(r["break_direction"],"up")

    def test_future_prefix_and_json(self):
        a=self.at(400)
        b=self.at(400,self.t[:401],self.c[:401])
        self.assertEqual(a,b)
        json.dumps(a,allow_nan=False)

    def test_gap_invalidates_cross_gap_windows_and_range(self):
        keep=np.arange(len(self.t))!=350
        a=self.at(400,self.t[keep],self.c[keep])
        self.assertIsNone(a["windows"]["60"]["current"])
        self.assertIsNone(a["range_candidate"])
        keep=np.arange(len(self.t))!=400
        self.assertEqual(self.at(400,self.t[keep],self.c[keep])["status"],"missing_current_minute")

    def test_long_and_short_directions_can_disagree(self):
        self.c=100+np.arange(len(self.t))*.001
        self.c[485:501]=np.linspace(self.c[485],self.c[485]-.03,16)
        w=self.at(500)["windows"]
        self.assertLess(w["15"]["current"]["net_pips"],0)
        self.assertGreater(w["480"]["current"]["net_pips"],0)
        self.assertGreater(w["240"]["previous"]["net_pips"],0)
        self.assertIsNone(self.at(500)["range_candidate"])

    def test_floor_opt_in(self):
        a=parse_args(["--split-manifest","a","--model","b","--variant","boss8","--equity-floor-yen","80000","--max-calls","0"])
        self.assertEqual(a.equity_floor_yen,80000)
        self.assertEqual(a.max_calls,0)
