"""Offline smoke test of the new learning circuit, no API or broker calls."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxai.research.trader_core_memory import CoreMemory, causal_bank, search_experience
import json


class CoreMemoryTests(unittest.TestCase):
    def test_learning_and_causal_restart(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            t0 = "2025-01-01T00:15:00+00:00"
            t1 = "2025-01-01T01:15:00+00:00"
            memory = {"memory_id": "sample:1", "known_at": "2024-12-01T00:15:00+00:00",
                      "action": "BUY", "outcome_label": "win_executed", "context": {},
                      "outcome": {"type": "executed_trade", "pnl_yen": 100}}
            def learner(prompt, payload):
                return {"updates": [{"task_id": "timing", "issue": "entry timing",
                    "hypothesis": "compare early and late entries", "test": "review completed trades",
                    "status": "testing", "lesson": "not yet established",
                    "evidence_ids": [v["evidence_id"] for v in payload["new_evidence"]]}],
                    "assessments": [{"evidence_id": v["evidence_id"], "task_ids": ["timing"],
                        "applied": "reviewed", "evaluation": "unconfirmed", "next_step": "compare"}
                        for v in payload["new_evidence"]],
                    "search": {"action": "BUY", "limit": 1}, "next_focus": "timing"}
            c = CoreMemory(directory, t0, [memory], learner, scope="test", max_calls=3)
            packet = c.prepare({"known_at": t0, "context": {}})
            self.assertEqual(packet["core_memory"]["tasks"][0]["task"]["task_id"], "timing")
            self.assertEqual(len(packet["core_memory"]["self_requested_experience"]), 1)
            c.record_decision(t0, {"action": "BUY", "core_application": {"task_ids": ["timing"], "method": "test"}})
            trade = {"entry_index": 1, "entry_bar": t0, "exit_bar": "2025-01-01T01:00:00+00:00",
                     "side": 1, "pnl_yen": -100, "original_decision": {"known_at": t0}}
            result = c.finish({"processed_through_bar": trade["exit_bar"], "trades": [trade],
                               "journal": [{"event": "decision", "known_at": t0, "action": "BUY"}]})
            self.assertEqual(result["learning_calls"], 2)
            self.assertEqual(result["unassessed_evidence"], [])
            self.assertEqual(result["tasks"][0]["assessment_count"], 1)
            self.assertEqual(result["learning_history"][-1]["evidence"][0]["entry_application"]["method"], "test")
            self.assertEqual(len(list(directory.glob("*.json"))), 2)
            past = CoreMemory(directory, t0, [], learner, scope="test", max_calls=1)
            self.assertEqual(past.initial_task_count, 0)
            equal = CoreMemory(directory, t1, [], learner, scope="test", max_calls=1)
            self.assertEqual(equal.initial_task_count, 1)
            self.assertEqual(equal._snapshot()[0]["assessment_count"], 0)
            later = CoreMemory(directory, "2025-01-01T02:00:00+00:00", [], learner, scope="test", max_calls=1)
            self.assertEqual(later._snapshot()[0]["assessment_count"], 1)
            other = CoreMemory(directory, "2025-01-01T02:00:00+00:00", [], learner, scope="other", max_calls=1)
            self.assertEqual(other.initial_task_count, 0)

    def test_bank_cutoff(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            for name, end in [("past", "2024-12-01T00:00:00+00:00"), ("future", "2025-02-01T00:00:00+00:00")]:
                (directory / (name + ".json")).write_text(json.dumps({
                    "processed_through_bar": end, "data_role": "research",
                    "research_candles_sha256": "digest"}), encoding="utf-8")
            memories = [{"memory_id": n + ":1", "known_at": "2024-12-01T00:00:00+00:00"}
                        for n in ("past", "future")]
            allowed = causal_bank(memories, directory, "2025-01-01T00:00:00+00:00", research_digest="digest")
            self.assertEqual([m["memory_id"] for m in allowed], ["past:1"])

    def test_learning_failure_does_not_block_decision(self):
        with tempfile.TemporaryDirectory() as d:
            def fail(prompt, payload):
                raise RuntimeError("mock failure")
            core = CoreMemory(d, "2025-01-01T00:00:00+00:00", [], fail, scope="test", max_calls=1)
            packet = core.prepare({"known_at": "2025-01-01T00:00:00+00:00", "context": {}})
            self.assertEqual(packet["core_memory"]["tasks"], [])
            self.assertEqual(core.errors[0]["stage"], "learning")


if __name__ == "__main__":
    unittest.main()
