import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fxai.research.boss_physics import samples,design,train_model,load_model,observation,ticks_to_bars
from fxai.research.boss_paper import PaperAccount


def bars(start="2025-01-02T00:00Z",n=181):
    t=pd.date_range(start,periods=n,freq="min").asi8//10**6
    c=100+np.arange(n)*.002
    return pd.DataFrame(dict(Time=t,Close=c,High=c+.003,Low=c-.003))


class PhysicsTests(unittest.TestCase):
    def model(self):
        tr=pd.concat([samples(bars(f"{y}-01-02T00:00Z",700),True) for y in (2019,2020,2021)],ignore_index=True)
        model=train_model(tr,pd.Timestamp("2022-01-01T00:00Z"))
        for activity,key in [(True,"activity"),(False,"clock")]:
            x=design(tr.dropna(),activity); y=np.column_stack([tr.dropna().Hit,np.log1p(tr.dropna().FutureTravel)])
            reg=np.eye(x.shape[1])*10;reg[0,0]=0
            np.testing.assert_allclose(model[key],np.linalg.solve(x.T@x+reg,x.T@y),atol=1e-10)
        return model

    def test_features_and_availability(self):
        b=bars()
        d=samples(b,True);self.assertEqual(len(d),9);self.assertAlmostEqual(d.Travel.iloc[0],12);self.assertEqual(d.Hit.iloc[0],1)
        a=d.Anchor.iloc[0]
        self.assertNotIn("Travel",observation(b,a))
        r=observation(b,a+pd.Timedelta(minutes=1))
        self.assertAlmostEqual(r["Travel"],12)
        changed=b.copy();changed.loc[changed.Time>(a.value//10**6+60000),"Close"]+=500
        self.assertEqual(r,observation(changed,a+pd.Timedelta(minutes=1)))
        self.assertNotIn("Travel",observation(b.iloc[:61],a+pd.Timedelta(minutes=17)))
        self.assertEqual(len(samples(b.drop(index=30))),6)

    def test_model_basis_and_cutoff(self):
        m=self.model();b=bars();now=pd.Timestamp("2025-01-02T02:01Z")
        q=observation(b,now,m)
        self.assertEqual(q["activity_status"],"available")
        self.assertTrue(0<=q["Reach"]<=1)
        self.assertEqual(observation(b,now,m,"bid")["activity_status"],"price_basis_mismatch")
        self.assertNotIn("Reach",observation(b,now,m,"bid"))
        m["cutoff"]="2026-01-01T00:00Z"
        self.assertEqual(observation(b,now,m)["activity_status"],"model_cutoff_after_anchor")
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"m.json";path.write_text(json.dumps(m))
            self.assertEqual(load_model(path),m)

    def test_ticks(self):
        d=ticks_to_bars([1,10,60001],[100,100.1,100.2],[100.02,100.12,100.22])
        np.testing.assert_allclose(d.Close,[100.11,100.21])
        self.assertEqual(d.Time.tolist(),[60000,120000])

    def test_paper(self):
        a=PaperAccount()
        d={"action":"BUY","plan":{"risk_pips":10}}
        self.assertEqual(a.apply(d,100,100.01,"t0",100.005),"paper_entry")
        p=a.position.copy()
        a.apply({"action":"HOLD","protective_price":99},100,100.01,"t1",100.005)
        self.assertEqual(a.position["stop_price"],p["stop_price"])
        self.assertIsNotNone(a.observe(99.9,99.91,"t2"))
        self.assertIsNone(a.position)
        self.assertLess(a.cash,100000)
        self.assertEqual(a.apply(d,100,100.01,"t3",99),"paper_entry_blocked")


if __name__=="__main__":unittest.main()
