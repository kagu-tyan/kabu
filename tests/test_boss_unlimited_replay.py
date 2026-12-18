"""No paid calls: unlimited decision budget, legacy limits and CLI selection."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_boss_ai_replay as cli
from fxai.research.decision_timing import choose_timing, early_limit
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision


def candles(n=690):
    x = np.arange(n)
    close = 90 + .009*x + .02*np.sin(x/3)
    data = pd.DataFrame({"timestamp": pd.date_range("2023-01-02", periods=n, freq="15min", tz="UTC")})
    for side, delta in (("mid",0),("bid",-.002),("ask",.002)):
        data[f"open_{side}"] = close-.003+delta
        data[f"close_{side}"] = close+delta
        data[f"high_{side}"] = close+.007+delta
        data[f"low_{side}"] = close-.01+delta
    return data


class UnlimitedReplay(unittest.TestCase):
    def test_scheduler_unlimited_and_legacy(self):
        obs = {"context_ready": True, "bars_since_decision": 1, "flags": ["shock"]}
        def choose(cap, calls, early, holding=False):
            return choose_timing(obs, holding=holding, flat_interval=4,
                                 calls=calls, max_calls=cap, early_used=early)
        self.assertIsNone(early_limit(None))
        t = choose(None, 100, 100)
        self.assertEqual(t["reason"], "early_change")
        self.assertIsNone(t["calls_remaining_before_decision"])
        self.assertIsNone(t["early_remaining_before_decision"])
        self.assertEqual(choose(None, 100, 100, True)["reason"], "holding")
        self.assertEqual(choose(8, 8, 0, True)["reason"], "budget_exhausted")
        self.assertEqual(choose(8, 1, 2)["reason"], "early_quota")
        self.assertEqual(choose(8, 7, 0)["reason"], "early_budget")
        self.assertEqual(choose(8, 1, 0)["reason"], "early_change")

    def test_more_than_100_calls_and_end(self):
        def wait(p):
            return {**smoke_decision(p), "action": "WAIT"}
        args = dict(start_index=550, bars=130, flat_interval=1, dynamic_timing=True)
        r = replay(candles(), wait, ReplayConfig(**args, max_calls=None))
        self.assertEqual(r["calls"], 129)
        self.assertEqual(r["decision_gate"]["budget_skipped_bars"], 0)
        self.assertFalse(r["stopped"])
        self.assertIsNone(r["config"]["max_calls"])
        self.assertEqual(r["processed_through_bar"], candles().iloc[679].timestamp.isoformat())
        finite = replay(candles(), wait, ReplayConfig(**args, max_calls=100))
        self.assertEqual(finite["calls"], 100)
        self.assertEqual(finite["decision_gate"]["budget_skipped_bars"], 29)

    def test_budget_exit_only_finite_mode(self):
        def hold(p):
            return {**smoke_decision(p), "action": "HOLD" if p["position"] else
                    ("BUY" if not p["recent_thoughts"] else "WAIT")}
        args = dict(start_index=550,bars=12,dynamic_timing=True)
        finite = replay(candles(), hold, ReplayConfig(**args,max_calls=2))
        unlimited = replay(candles(), hold, ReplayConfig(**args,max_calls=None))
        self.assertEqual(finite["trades"][0]["exit_reason"], "decision_budget")
        self.assertEqual(unlimited["trades"][0]["exit_reason"], "replay_end")
        self.assertGreater(unlimited["calls"],2)
        # The stop remains enforced even without a call budget.
        data = candles()
        for side in ("mid","bid","ask"):
            data.loc[551,f"low_{side}"] -= .5
        stopped = replay(data, hold, ReplayConfig(**args,max_calls=None))
        self.assertEqual(stopped["trades"][0]["exit_reason"], "hard_stop")
        drawdown = replay(data, hold, ReplayConfig(**args,max_calls=None,max_drawdown_yen=80))
        self.assertTrue(drawdown["stopped"])

    def test_invalid_config_and_request_error(self):
        for cap in (0,-1,False,1.5):
            with self.assertRaises(ValueError):
                ReplayConfig(max_calls=cap).validate()
        def fail(_):
            raise RuntimeError("synthetic API error")
        r = replay(candles(), fail, ReplayConfig(start_index=550,bars=12,max_calls=None))
        self.assertTrue(r["stopped"])
        self.assertEqual(r["calls"],1)
        self.assertEqual(sum(e["event"]=="decision_error" for e in r["journal"]),1)

    def test_cli_boss_only_and_default(self):
        required = ["--split-manifest","manifest.json","--model","model.json"]
        original = cli.parse_args(required)
        self.assertEqual((original.variant,original.max_calls),("both",12))
        a = cli.parse_args(required+["--variant","boss","--max-calls","0"])
        self.assertEqual((a.variant,a.max_calls),("boss",0))
        with self.assertRaises(SystemExit):
            cli.parse_args(required+["--max-calls","-1"])
        with tempfile.TemporaryDirectory() as d:
            data = candles()
            paths = {"research_candles":"r","selection_candles":"s"}
            config_seen = []
            def fake_replay(data, decide, config, **kwargs):
                config_seen.append(config)
                return {"metrics":{}, "calls":1, "stopped":False, "processed_through_bar":"end",
                        "journal":[], "decision_gate":{"budget_skipped_bars":0}}
            argv = ["run_boss_ai_replay.py", *required, "--variant","boss","--max-calls","0",
                    "--start-index","1","--bars","5"]
            with patch.object(sys,"argv",argv), patch.object(cli,"ROOT",Path(d)), \
                 patch.object(cli,"load_model",return_value={"cutoff":"2022-01-01T00:00:00Z"}), \
                 patch.object(cli,"load_partition_manifest",return_value=paths), \
                 patch.object(cli.pd,"read_parquet",side_effect=[data.iloc[:550],data.iloc[550:]]), \
                 patch.object(cli,"load_cached_minutes"), patch.object(cli,"minute_features"), \
                 patch.object(cli,"file_sha256",return_value="hash"), patch.object(cli,"replay",side_effect=fake_replay):
                self.assertEqual(cli.main(),0)
            self.assertEqual(len(config_seen),1)
            self.assertIsNone(config_seen[0].max_calls)
            self.assertEqual(len(list(Path(d).rglob("boss.json"))),1)
            self.assertEqual(len(list(Path(d).rglob("baseline.json"))),0)


if __name__=="__main__":
    unittest.main()
