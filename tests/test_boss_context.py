import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fxai.research.boss_context import compact_packet, input_audit, physics_review, encode


class ContextTests(unittest.TestCase):
    def fixture(self):
        sample=dict(memory_id="A",known_at="2020-01-01",action="SELL",reason="長い説明"*500,
                    opportunity_review={"sell_case":"重複"*2000},outcome={"type":"executed_trade","actual_exit_pips":-3,
                     "initial_stop_shadow":{"pnl_pips":4,"path":[100]*2000}})
        other={**sample,"memory_id":"B"}
        p=dict(boss_physics={"Reach":.92,"Travel":120},context={"x":1},position={"plan":{"risk_pips":10}},
               recent_bars=[{"close_mid":104}],risk_limits={"units":10000},
               market_experience=[{"horizon_bars":8,"exact_context":{"n":3},"similar_cases":[]}],
               past_trader_experience={"memory_count":100,"similar":[sample,other],"winning_playbooks":[sample],
                 "loss_warnings":[other],"outcome_evidence":{"n":15,"wait_shadow":{"n":13},"executed_trade":{"n":2},
                    "nearest":[sample]}})
        return p

    def test_compaction(self):
        p=self.fixture(); raw=copy.deepcopy(p);q=compact_packet(p)
        self.assertEqual(p,raw)
        for k in ("boss_physics","context","position","recent_bars","risk_limits"):self.assertEqual(q[k],p[k])
        self.assertEqual(q["market_experience"][0]["exact_context"],p["market_experience"][0]["exact_context"])
        bank=q["past_trader_experience"]
        self.assertEqual(len(bank["unique_examples"]),2)
        self.assertEqual(bank["unique_examples"][0]["groups"],["similar","winning_playbooks"])
        self.assertEqual(bank["outcome_evidence"]["n"],15)
        self.assertEqual(bank["outcome_evidence"]["wait_shadow"]["n"],13)
        self.assertEqual(bank["outcome_evidence"]["nearest"][0]["outcome"]["actual_exit_pips"],-3)
        self.assertNotIn("path",bank["outcome_evidence"]["nearest"][0]["outcome"]["initial_stop_shadow_scalar"])
        self.assertLess(len(encode(q)),len(encode(p))/4)
        a=input_audit("日本語",p,q)
        self.assertEqual(a["system_prompt"]["utf8_bytes"],9)
        self.assertLess(a["packet_after"]["utf8_bytes"],a["packet_before"]["utf8_bytes"])

    def test_review(self):
        r=physics_review({"reach":{"use":"used","reason":"方向ではなく活動性を評価"},
                          "activity":{"use":"ignored","reason":"方向は判断できない"},
                          "v1_motion":{"use":"used","reason":"反転条件の参考"}}, 
                         {"activity_status":"available","Reach":.92,"Clock":.55,"ActivityRatio":1.86})
        self.assertEqual(r["reach"]["observed"]["Reach"],.92)
        self.assertEqual(r["activity"]["use"],"ignored")
        self.assertEqual(r["v1_motion"]["use"],"inconsistent_unavailable")
        self.assertEqual(physics_review(None,{})["reach"]["use"],"missing_or_invalid")
        self.assertEqual(physics_review({"reach":{"use":"used","reason":"x"}},{"Reach":.99,"activity_status":"stale"})["reach"]["use"],"inconsistent_unavailable")


if __name__=="__main__":unittest.main()
