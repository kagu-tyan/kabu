"""Offline demo-trader tests. Fake MT5 only; no terminal, orders, or API calls."""
import json
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

# Replace the module before importing the broker. Never load the real terminal.
fake = types.ModuleType("MetaTrader5")
for name, value in {"TRADE_ACTION_DEAL":1,"TRADE_ACTION_SLTP":6,
                    "TRADE_RETCODE_DONE":10009,"DEAL_ENTRY_IN":0,"DEAL_ENTRY_OUT":1,
                    "ACCOUNT_TRADE_MODE_DEMO":0,"ACCOUNT_TRADE_MODE_REAL":2}.items():
    setattr(fake,name,value)
fake.order_send = Mock(side_effect=AssertionError("Offline test attempted an order"))
fake.account_info = Mock()
fake.terminal_info = Mock()
fake.history_deals_get = Mock()
sys.modules["MetaTrader5"] = fake

from fxai.data.mt5_demo_broker import DemoBroker
from fxai.data.demo_recovery import apply_execution
from fxai.data.demo_trader_state import TraderState
from fxai.data.demo_virtual_account import VirtualAccount
from fxai.data.demo_wake import WakeMonitor
from fxai.research.demo_live_learning import LiveLearning
from fxai.research.trader_replay import ReplayConfig


class Record(types.SimpleNamespace):
    def _asdict(self):
        return vars(self)


def decision(action="BUY"):
    return {"action":action,"known_at":"2026-12-01T00:00:00+00:00","origin_mid":105.005,
            "observed_context":{},"market_read":"test","reason":"test",
            "forecast":{"horizon_bars":8,"expected_move_pips":2,"up":0.4,"flat":0.3,"down":0.3}}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.state = TraderState(self.root/"state.json",400109406)
        self.broker = DemoBroker(400109406,2,str(self.root/"orders.sqlite"))
        self.addCleanup(self.broker.journal.close)
        self.broker.before_reconcile = lambda *args: apply_execution(self.state,*args)
        self.position = Record(ticket=701,identifier=501,type=0,price_open=105.01,volume=.1,sl=104.91)
        self.deal = Record(ticket=801,position_id=501,entry=0,volume=.1,type=0,symbol="AUDJPY",
                           magic=261201,price=105.01)
        self.request = {"action":1,"type":0,"volume":.1,"sl":104.91,"decision_context":decision()}
        self.broker.snapshot = Mock(return_value=(None,Record(digits=3),None,[self.position]))
        fake.history_deals_get.reset_mock()
        fake.history_deals_get.return_value = [self.deal]

    def pending_entry(self, retcode=10009):
        i=self.broker.journal.begin(self.request)
        self.broker.journal.record_result(i,{"retcode":retcode,"deal":801,"order":701})
        return i

    def test_preview_cannot_send(self):
        with self.assertRaises(RuntimeError):
            self.broker._send({})
        fake.order_send.assert_not_called()

    def test_real_account_blocked_before_send(self):
        b = DemoBroker(400109406,2,str(self.root/"real.sqlite"),execution_enabled=True)
        self.addCleanup(b.journal.close)
        fake.account_info.return_value=Record(login=400109406,server="OANDA-Japan MT5 Demo",trade_mode=2)
        fake.terminal_info.return_value=Record()
        with self.assertRaisesRegex(RuntimeError,"pinned OANDA demo"):
            b.snapshot()
        fake.order_send.assert_not_called()

    def test_unknown_and_partial_remain_pending(self):
        i=self.pending_entry(10010)
        with self.assertRaises(RuntimeError):
            self.broker.reconcile()
        self.assertEqual(self.broker.journal.pending()[0],i)
        fake.order_send.assert_not_called()

    def test_crash_after_thesis_save_before_ack(self):
        i=self.pending_entry()
        with patch.object(self.broker.journal,"reconcile",side_effect=OSError("simulated crash")):
            with self.assertRaises(OSError):
                self.broker.reconcile()
        self.assertEqual(self.broker.journal.pending()[0],i)
        self.state=TraderState(self.root/"state.json",400109406)
        self.assertEqual(self.state.data["position"]["identifier"],501)
        self.broker.reconcile()
        self.assertIsNone(self.broker.journal.pending())
        self.assertEqual(self.state.data["applied_intents"],[i])

    def test_missing_order_history_recovers_by_position(self):
        self.pending_entry()
        self.deal.order=701
        def history(*args, **kwargs):
            return [self.deal] if kwargs.get("position")==501 else ()
        with patch.object(fake,"history_deals_get",side_effect=history):
            self.broker.reconcile()
        self.assertEqual(self.state.data["position"]["identifier"],501)
        self.assertIsNone(self.broker.journal.pending())
        fake.order_send.assert_not_called()

    def test_history_delay_retries_reads_only(self):
        self.pending_entry()
        self.deal.order=701
        attempts=[]
        def history(*args, **kwargs):
            if "ticket" in kwargs:
                attempts.append(kwargs["ticket"])
                if len(attempts)==2:
                    return [self.deal]
            return ()
        with patch.object(fake,"history_deals_get",side_effect=history), patch("fxai.data.mt5_demo_broker.time.sleep"):
            self.broker.reconcile()
        self.assertEqual(attempts,[701,701])
        self.assertIsNone(self.broker.journal.pending())
        fake.order_send.assert_not_called()

    def test_unmatched_history_never_acknowledges_or_resends(self):
        intent=self.pending_entry()
        self.deal.order=999
        def history(*args, **kwargs):
            return () if "ticket" in kwargs else [self.deal]
        with patch.object(fake,"history_deals_get",side_effect=history), patch("fxai.data.mt5_demo_broker.time.sleep"):
            with self.assertRaisesRegex(RuntimeError,"Pending intent retained"):
                self.broker.reconcile()
        self.assertEqual(self.broker.journal.pending()[0],intent)
        self.assertIsNone(self.state.data["position"])
        fake.order_send.assert_not_called()

    def test_missing_order_and_position_history_recovers_by_range(self):
        self.pending_entry()
        self.deal.order=701
        def history(*args, **kwargs):
            return [self.deal] if args and kwargs.get("group")=="AUDJPY" else ()
        with patch.object(fake,"history_deals_get",side_effect=history):
            self.broker.reconcile()
        self.assertIsNone(self.broker.journal.pending())
        fake.order_send.assert_not_called()

    def test_entry_immediately_closed(self):
        self.pending_entry()
        self.broker.snapshot.return_value=(None,Record(digits=3),None,[])
        out=Record(ticket=802,position_id=501,entry=1,volume=.1,type=1,symbol="AUDJPY",magic=261201,price=104.91)
        fake.history_deals_get.side_effect=lambda **kw: [self.deal,out] if "position" in kw else [self.deal]
        try:
            self.broker.reconcile()
        finally:
            fake.history_deals_get.side_effect=None
        self.assertIsNone(self.state.data["position"])
        self.assertEqual(len(self.state.data["closed"]),1)
        self.assertEqual(self.state.data["closed"][0]["closure_evidence"]["deals"][0]["ticket"],802)

    def test_exit_identifier_distinct_from_ticket(self):
        self.pending_entry()
        self.broker.reconcile()
        request={"action":1,"type":1,"volume":.1,"position":701,"position_identifier":501,
                 "decision_context":decision("EXIT")}
        i=self.broker.journal.begin(request)
        self.broker.journal.record_result(i,{"retcode":10009,"deal":802,"order":702})
        self.broker.snapshot.return_value=(None,Record(digits=3),None,[])
        fake.history_deals_get.return_value=[Record(ticket=802,position_id=501,entry=1,volume=.1,type=1,
                                                    symbol="AUDJPY",magic=261201,price=105.02)]
        self.broker.reconcile()
        self.assertIsNone(self.state.data["position"])
        self.assertEqual(len(self.state.data["closed"]),1)


class FundsAndWakeTests(unittest.TestCase):
    def test_ledger_is_idempotent_and_peak_based(self):
        with tempfile.TemporaryDirectory() as folder:
            account=VirtualAccount(str(Path(folder)/"funds.sqlite"),400109406)
            try:
                win=Record(ticket=1,symbol="AUDJPY",magic=261201,profit=12000,commission=-10,swap=0,fee=0)
                account.ingest([win,win])
                self.assertEqual(account.snapshot([])["equity_yen"],111990)
                loss=Record(ticket=2,symbol="AUDJPY",magic=261201,profit=-10000,commission=0,swap=0,fee=0)
                account.ingest([loss])
                self.assertTrue(account.snapshot([])["entry_blocked"])
            finally:
                account.close()

    def test_rolling_minute_retained_across_call(self):
        wake=WakeMonitor()
        wake.observe(0,105,105.01)
        wake.called(30)
        events=wake.observe(60,105.08,105.09)
        self.assertTrue(any(e["event"]=="minute_price_change" for e in events))
        self.assertFalse(any(e["event"]=="minute_price_change" for e in wake.observe(61,105.08,105.09)))

    def test_profit_milestone_and_range(self):
        wake=WakeMonitor()
        p=Record(ticket=1,type=0,price_open=105)
        wake.observe(0,105,105.01,p,(104.9,105.1))
        wake.called(0)
        events=wake.observe(5,105.1,105.11,p,(104.9,105.1))
        self.assertTrue(any(e["event"]=="position_profit_milestone" for e in events))
        self.assertTrue(any(e["event"]=="range_boundary_crossed" for e in events))


class LearningTests(unittest.TestCase):
    def test_wait_cannot_mature_early_and_stays_hypothetical(self):
        with tempfile.TemporaryDirectory() as folder:
            state=TraderState(Path(folder)/"state.json",400109406)
            state.record(decision("WAIT"))
            bank=LiveLearning(str(Path(folder)/"learning.sqlite"))
            try:
                start=datetime(2026,12,1,tzinfo=timezone.utc)
                bars=[]
                for n in range(-1,121):
                    t=start+timedelta(minutes=n)
                    price=105+max(0,n)*.0001
                    bars.append({"start":t.isoformat(),"end":(t+timedelta(minutes=1)).isoformat(),
                                 "open_bid":price,"high_bid":price+.001,"low_bid":price-.001,
                                 "close_bid":price,"recorded_spread_pips":1,"complete":True})
                cfg=ReplayConfig(forecast_horizon=8,max_risk_pips=100)
                bank.mature(state,bars,now=start+timedelta(minutes=119),offset=0,config=cfg)
                self.assertEqual(bank._reviews(),{})
                bank.mature(state,bars,now=start+timedelta(minutes=120),offset=0,config=cfg)
                rows=bank._reviews()
                self.assertEqual(len(rows),2)
                wait=rows["wait:"+decision()["known_at"]]
                self.assertEqual(wait["actual_pnl_yen"],0)
                self.assertEqual(wait["memory"]["outcome"]["type"],"wait_shadow")
                self.assertEqual(wait["status"],"completed")
                bank.mature(state,bars,now=start+timedelta(minutes=120),offset=0,config=cfg)
                self.assertEqual(len(bank._reviews()),2)
            finally:
                bank.close()


if __name__=="__main__":
    unittest.main(verbosity=2)
