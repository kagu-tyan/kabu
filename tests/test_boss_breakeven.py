"""Opt-in breakeven: synthetic paired M1, both directions, no lookahead."""
import unittest
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_boss_ai_replay import parse_args
from fxai.research.trader_replay import ReplayConfig, replay, smoke_decision
from test_boss_unlimited_replay import candles


def run_case(side, threshold=5, both=False, gap=False, tight=False, below=False):
    m=candles(570*15)
    m["timestamp"]=pd.date_range("2023-01-02",periods=len(m),freq="min",tz="UTC")
    i=551*15
    base=float(m.loc[i-1,"close_mid"])
    # All future bars initially flat. A favorable extreme occurs in the
    # entry minute, followed by a return in a later minute.
    def put(index,o,h,l,c):
        for suffix, delta in (("mid",0),("bid",-.002),("ask",.002)):
            for field,value in zip(("open","high","low","close"),(o,h,l,c)):
                m.loc[index,f"{field}_{suffix}"]=value+delta
    end=i+45
    put(slice(i,end),base,base+.001,base-.001,base)
    high=base+(.042 if below else .07) if side==1 else base+(.12 if both else .001)
    low=base-(.042 if below else .07) if side==-1 else base-(.12 if both else .001)
    put(i,base,high,low,base+side*.06 if not below else base)
    if tight:
        put(i,base,base+.025 if side==1 else base+.001,base-.025 if side==-1 else base-.001,base+side*.02)
        put(i+1,base+side*.02,base+.07 if side==1 else base-.019,base-.07 if side==-1 else base+.019,base+side*.06)
        put(i+2,base,base+.001,base-.001,base)
    elif gap:
        b=base-side*.03
        put(i+1,b,b+.001,b-.001,b)
    else:
        put(i+1,base+side*.06 if not below else base,base+.065 if side==1 and not below else base+.001,base-.065 if side==-1 and not below else base-.001,base)
    m15=m.groupby(m.timestamp.dt.floor("15min")).agg({
        f"{k}_{s}":f for s in ("mid","bid","ask") for k,f in (("open","first"),("high","max"),("low","min"),("close","last"))}).reset_index()
    def attention(data,j,prior,holding):
        return [{"event":"test"}]
    called=0
    def decide(p):
        nonlocal called
        called+=1
        result={**smoke_decision(p),"action":("BUY" if side==1 else "SELL") if called==1 else "HOLD" if p["position"] else "WAIT"}
        if tight and called==2:
            result["protective_price"]=base+side*.01
        return result
    return replay(m15,decide,ReplayConfig(start_index=550,bars=3,max_calls=None,units=10000,breakeven_trigger_pips=threshold),
                  minute_candles=m.iloc[15:],minute_attention=attention),m.loc[i,"timestamp"]


class BreakevenTest(unittest.TestCase):
    def test_long_short_next_minute(self):
        for side in (1,-1):
            r,t=run_case(side)
            trade=r["trades"][0]
            move=trade["stop_history"][-1]
            self.assertEqual(move["source"],"breakeven_trigger")
            self.assertEqual(move["effective_at"],(t+pd.Timedelta(minutes=1)).isoformat())
            self.assertEqual(move["stop"],trade["entry_price"])
            self.assertEqual(trade["exit_bar"],move["effective_at"])
            self.assertAlmostEqual(trade["pnl_yen"],-20)
            self.assertEqual(sum(e["event"]=="breakeven_stop" for e in r["journal"]),1)
    def test_old_stop_wins_ambiguous_bar(self):
        for side in (1,-1):
            r,_=run_case(side,both=True)
            self.assertAlmostEqual(r["trades"][0]["pnl_yen"],-800)
            self.assertFalse(any(e["event"]=="breakeven_stop" for e in r["journal"]))
    def test_gap_through_breakeven(self):
        for side in (1,-1):
            r,_=run_case(side,gap=True)
            self.assertLess(r["trades"][0]["pnl_yen"],-20)
    def test_disabled_and_below_trigger(self):
        for r in (run_case(1,threshold=None)[0],run_case(-1,below=True)[0]):
            self.assertFalse(any(e["event"]=="breakeven_stop" for e in r["journal"]))
    def test_never_loosens_existing_stop(self):
        for side in (1,-1):
            r,_=run_case(side,tight=True)
            self.assertEqual(r["trades"][0]["stop_history"][-1]["source"],"model_tightening")
            self.assertFalse(any(e["event"]=="breakeven_stop" for e in r["journal"]))
    def test_cli_opt_in(self):
        args=["--split-manifest","a","--model","b","--variant","boss7"]
        self.assertIsNone(parse_args(args).breakeven_trigger_pips)
        self.assertEqual(parse_args(args+["--breakeven-trigger-pips","5"]).breakeven_trigger_pips,5)
        for bad in (0,-1,float("nan"),float("inf"),True):
            with self.assertRaises(ValueError):
                ReplayConfig(breakeven_trigger_pips=bad).validate()
