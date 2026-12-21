"""Offline fixed equity floor; legacy peak-relative rules are unchanged."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

import run_boss_ai_replay as cli
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision
from test_boss_unlimited_replay import candles


def hold(p):
    return {**smoke_decision(p), "action":"HOLD" if p["position"] else "BUY"}


class EquityFloorTests(unittest.TestCase):
    def test_peak_giveback_no_longer_stops_above_fixed_floor(self):
        data = candles()
        for side in ("bid","ask","mid"):
            for col in ("open","close","high","low"):
                data.loc[552,f"{col}_{side}"] += 1.5
        args=dict(start_index=550,bars=12,units=10000,max_drawdown_yen=10000,max_calls=None)
        legacy=replay(data,hold,ReplayConfig(**args))
        fixed=replay(data,hold,ReplayConfig(**args,equity_floor_yen=80000))
        self.assertTrue(legacy["stopped"])
        self.assertEqual(legacy["trades"][0]["exit_reason"],"drawdown_limit")
        self.assertFalse(fixed["stopped"])
        self.assertEqual(fixed["trades"][0]["exit_reason"],"replay_end")
        self.assertLess(fixed["metrics"]["max_close_drawdown_yen"],-10000)

    def test_planned_trade_cannot_cross_floor(self):
        r=replay(candles(),hold,ReplayConfig(start_index=550,bars=12,units=10000,
                                             max_calls=None,equity_floor_yen=99500))
        self.assertEqual(len(r["trades"]),0)
        reject=next(e for e in r["journal"] if e["event"]=="entry_rejected")
        self.assertEqual(reject["remaining_risk_yen"],500)
        self.assertEqual(reject["requested_risk_yen"],800)

    def test_gap_loss_can_breach_floor_but_stops(self):
        data=candles()
        for side in ("bid","ask","mid"):
            for col in ("open","close","high","low"):
                data.loc[552,f"{col}_{side}"] -= 2.2
        r=replay(data,hold,ReplayConfig(start_index=550,bars=12,units=10000,
                                        max_calls=None,equity_floor_yen=80000))
        self.assertTrue(r["stopped"])
        self.assertEqual(r["trades"][0]["exit_reason"],"hard_stop")
        self.assertLess(r["equity"][-1]["equity_yen"],80000)
        self.assertTrue(any(e["event"]=="equity_floor_reached" for e in r["journal"]))

    def test_cli_opt_in_and_validation(self):
        a=["--split-manifest","m.json","--model","b.json","--variant","boss7"]
        self.assertIsNone(cli.parse_args(a).equity_floor_yen)
        self.assertEqual(cli.parse_args(a+["--equity-floor-yen","80000"]).equity_floor_yen,80000)
        for bad in (0,100000,float("nan"),float("inf"),True):
            with self.assertRaises(ValueError):
                ReplayConfig(equity_floor_yen=bad).validate()
        with self.assertRaises(SystemExit):
            cli.parse_args(["--split-manifest","m.json","--model","b.json","--variant","boss6","--equity-floor-yen","80000"])


if __name__=="__main__":
    unittest.main()
