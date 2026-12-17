"""Isolated quote-sampled simulator. Cannot interact with a broker."""
from __future__ import annotations
from copy import deepcopy
import math

class PaperAccount:
    def __init__(self):
        self.cash=100000.; self.peak=self.cash; self.max_dd=0.; self.position=None
        self.trades=[]; self.slip=.002; self.units=10000

    def equity(self,bid,ask):
        p=self.position
        return self.cash if p is None else self.cash+(self.exit_price(bid,ask)-p["entry_price"])*p["side"]*self.units

    def exit_price(self,bid,ask):
        return bid-self.slip if self.position["side"]==1 else ask+self.slip

    def close(self,bid,ask,now,reason):
        p=self.position; price=self.exit_price(bid,ask)
        net=(price-p["entry_price"])*p["side"]*self.units
        self.cash+=net; self.position=None
        trade=dict(entry=p["entry_price"],exit=price,side=p["side"],entry_at=p["entry_at"],exit_at=now,net_yen=net,reason=reason,plan=p["plan"])
        self.trades.append(trade)
        return trade

    def observe(self,bid,ask,now):
        if not (math.isfinite(bid) and math.isfinite(ask) and 0<bid<=ask):
            raise ValueError("Invalid quote")
        eq=self.equity(bid,ask); self.peak=max(self.peak,eq); self.max_dd=max(self.max_dd,self.peak-eq)
        p=self.position
        if p:
            stop=bid<=p["stop_price"] if p["side"]==1 else ask>=p["stop_price"]
            if stop or self.max_dd>=10000:
                return self.close(bid,ask,now,"protective_stop" if stop else "paper_drawdown_limit")
        return None

    def packet(self,bid,ask):
        if not self.position:return None
        p=deepcopy(self.position)
        p["unrealized_pips"]=(self.exit_price(bid,ask)-p["entry_price"])*p["side"]/.01
        return p

    def apply(self,d,bid,ask,now,origin_mid):
        self.observe(bid,ask,now)
        action=d["action"]; p=self.position
        if action in ("BUY","SELL") and not p:
            if self.max_dd>=10000 or (ask-bid)/.01>3 or abs((bid+ask)/2-origin_mid)/.01>5:
                return "paper_entry_blocked"
            risk=max(10.,float(d["plan"]["risk_pips"]))
            side=1 if action=="BUY" else -1
            price=ask+self.slip if side==1 else bid-self.slip
            if price*400>self.cash or risk*100+((ask-bid)+2*self.slip)*self.units>10000-self.max_dd:
                return "paper_margin_or_risk_budget"
            self.position=dict(side=side,entry_price=price,entry_at=now,stop_price=price-side*risk*.01,
                               plan=deepcopy(d["plan"]),original_decision=deepcopy(d),reviews=[])
            return "paper_entry"
        if action=="EXIT" and p:
            self.close(bid,ask,now,"ai_exit"); return "paper_exit"
        if action=="HOLD" and p:
            new=d.get("protective_price")
            if new is not None:
                if p["side"]==1 and p["stop_price"]<new<=bid-.1: p["stop_price"]=new
                elif p["side"]==-1 and p["stop_price"]>new>=ask+.1: p["stop_price"]=new
            p["reviews"].append(deepcopy(d)); p["reviews"]=p["reviews"][-6:]
        return "no_paper_fill"
