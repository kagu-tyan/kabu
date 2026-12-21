import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_boss_ai_replay as cli
from fxai.research.boss_physics_first import physics_first_packet, physics_first_review
from test_boss_unlimited_replay import candles


class PhysicsFirst(unittest.TestCase):
    def test_only_strictly_past_observations_in_comparison(self):
        t = ["2025-03-12T00:00:00Z","2025-03-12T00:15:00Z","2025-03-12T00:30:00Z"]
        audits = [{"known_at": key, "physics": {"Eff": i/10}} for i,key in enumerate(t)]
        packet = {"known_at":t[2],"position":{"original_decision":{"known_at":t[0]}},"boss_physics":{"Eff":.2}}
        result = physics_first_packet(packet, audits)
        self.assertEqual(list(result)[:2],["boss_physics","physics_comparison"])
        self.assertEqual(result["physics_comparison"]["previous_decision"]["Eff"],.1)
        self.assertEqual(result["physics_comparison"]["entry_decision"]["Eff"],0)
        self.assertNotIn("physics_comparison",packet)
        self.assertIsNone(physics_first_packet({**packet,"known_at":t[0]},audits)["physics_comparison"]["previous_decision"])

    def test_audit_does_not_require_model_fields(self):
        self.assertEqual(physics_first_review(None)["status"],"missing_or_invalid")
        complete = {"physical_state":"state","scenario":"scenario","alignment":"conflicting",
                    "decision_impact":"impact","position_comparison":"none"}
        self.assertEqual(physics_first_review(complete)["status"],"complete")
        self.assertIsNone(physics_first_review({**complete,"alignment":"bad"})["alignment"])

    def test_variant_dispatch_one_request_per_decision_and_legacy_unchanged(self):
        self.check_pair("physics-compare", ("boss", "boss3"))
        self.check_pair("duration-compare", ("boss3", "boss4"))
        self.check_pair("boss4", ("boss4",))
        self.check_pair("motion-compare", ("boss4", "boss5"))
        self.check_pair("boss5", ("boss5",))
        self.check_pair("boss6", ("boss6",))
        self.check_pair("boss7", ("boss7",))
        self.check_pair("boss8", ("boss8",))

    def check_pair(self, choice, variants):
        data = candles()
        requests = []
        configs = []
        def generate(prompt, packet, llm):
            requests.append((prompt,json.loads(packet)))
            return SimpleNamespace(payload={"action":"WAIT"},usage={"total_tokens":1})
        def fake_replay(data, decide, config, **kw):
            configs.append(config)
            if choice in ("boss6", "boss7", "boss8"):
                self.assertFalse(config.dynamic_timing)
                self.assertIsInstance(kw.get("minute_attention"), cli.StructureWake if choice in ("boss7", "boss8") else cli.PhysicsWake)
                self.assertIsNotNone(kw.get("minute_candles"))
            for t in ("2025-03-12T00:00:00Z","2025-03-12T00:15:00Z"):
                decide({"known_at":t,"position":None})
            return {"metrics":{},"calls":2,"stopped":False,"processed_through_bar":"end",
                    "journal":[],"decision_gate":{"budget_skipped_bars":0}}
        with tempfile.TemporaryDirectory() as d:
            argv=["replay","--split-manifest","manifest.json","--model","model.json","--variant",choice,
                  "--max-calls","0","--start-index","1","--bars","5","--use-llm"]
            with patch.object(sys,"argv",argv), patch.object(cli,"ROOT",Path(d)), \
                 patch.object(cli,"load_model",return_value={"cutoff":"2022-01-01T00:00:00Z"}), \
                 patch.object(cli,"load_partition_manifest",return_value={"research_candles":"r","selection_candles":"s"}), \
                 patch.object(cli.pd,"read_parquet",side_effect=[data.iloc[:550],data.iloc[550:]]), \
                 patch.object(cli,"load_cached_minutes"),patch.object(cli,"minute_features"), \
                 patch.object(cli,"MotionHistory",return_value=SimpleNamespace(t=[],c=[],packet=lambda at,physics,pos: {"known_at":at,"status":"available"})), \
                 patch.object(cli,"causal_observation",return_value={"activity_status":"available","Eff":.2}), \
                 patch.object(cli,"file_sha256",return_value="hash"),patch.object(cli,"replay",side_effect=fake_replay), \
                 patch.object(cli.LLMConfig,"from_env",return_value=cli.LLMConfig(api_key="fake", model="gpt-6-luna")), \
                 patch.object(cli,"generate_json_with_usage",side_effect=generate):
                self.assertEqual(cli.main(),0)
            self.assertEqual(len(requests),2*len(variants))
            self.assertTrue(all(c == configs[0] for c in configs))
            legacy_prompt = cli.SYSTEM_PROMPT+"\n"+cli.LEARNING_PROMPT+"\n"+cli.TIMING_PROMPT+"\n"+cli.BOSS_PROMPT+"\n"+cli.REVIEW_PROMPT
            for i, variant in enumerate(variants):
                prompt, packet = requests[2*i]
                expected = legacy_prompt
                if variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
                    expected = cli.PHYSICS_FIRST_PROMPT+"\n"+expected
                    self.assertIsNone(packet["physics_comparison"]["previous_decision"])
                    self.assertEqual(requests[2*i+1][1]["physics_comparison"]["previous_decision"]["Eff"],.2)
                else:
                    self.assertNotIn("physics_comparison",packet)
                if variant in ("boss4", "boss5", "boss6", "boss7", "boss8"):
                    expected += "\n"+cli.SUSTAINED_MOTION_PROMPT
                if variant in ("boss5", "boss6", "boss7", "boss8"):
                    expected = cli.remove_profit_pressure(expected)+"\n"+cli.MOTION_HISTORY_PROMPT
                    self.assertEqual(packet["motion_history"]["known_at"],packet["known_at"])
                else:
                    self.assertNotIn("motion_history",packet)
                if variant in ("boss6", "boss7", "boss8"):
                    expected += "\n"+cli.WAKE_PROMPT
                if variant == "boss8":
                    expected += "\n"+cli.REGIME_PROMPT
                    self.assertIn("regime_context",packet)
                else:
                    self.assertNotIn("regime_context",packet)
                self.assertEqual(prompt,expected)
                result=json.loads(next(Path(d).rglob(variant+".json")).read_text(encoding="utf-8"))
                self.assertEqual(len(result["audit"]),2)
                self.assertEqual("regime_context" in result["audit"][0],variant=="boss8")
                self.assertEqual("regime_context_version" in result,variant=="boss8")
                self.assertEqual("physics_first_review" in result["audit"][0],variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"))
                self.assertEqual("sustained_motion_version" in result, variant in ("boss4", "boss5", "boss6", "boss7", "boss8"))
                self.assertEqual("motion_history" in result["audit"][0],variant in ("boss5", "boss6", "boss7", "boss8"))
                self.assertEqual("motion_history_version" in result,variant in ("boss5", "boss6", "boss7", "boss8"))



if __name__=="__main__":
    unittest.main()
