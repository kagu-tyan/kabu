"""Atomic local state for live demo decisions; separate from replay memories."""
import json
import os
from pathlib import Path

class TraderState:
    def __init__(self, path, login):
        self.path = Path(path)
        self.login = int(login)
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"login":self.login,"position":None,"recent":[],"closed":[]}
        if self.data["login"] != self.login:
            raise RuntimeError("State belongs to another account")

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8") as f:
            json.dump(self.data,f,ensure_ascii=False,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,self.path)

    def record(self, decision):
        self.data["recent"] = (self.data["recent"]+[decision])[-12:]
        self.save()

    def opened(self, position, decision):
        if self.data["position"] is not None:
            raise RuntimeError("Existing thesis must be reconciled")
        self.data["position"] = {"ticket":int(position.ticket),"identifier":int(position.identifier),
            "side":1 if position.type==0 else -1,"entry_price":float(position.price_open),
            "original_decision":decision,"reviews":[],"notified_profit_tier":0}
        self.save()

    def observed_position(self, position, now):
        p = self.data["position"]
        if p is None or p["identifier"] != position.identifier:
            raise RuntimeError("Broker position has no matching original thesis")
        return {**p,"stop_price":float(position.sl),"unrealized_pips":float(position.price_current-position.price_open)*p["side"]/0.01,
                "reviews":p["reviews"][-6:],"known_at":now}

    def reviewed(self, decision):
        p = self.data["position"]
        if p is None:
            raise RuntimeError("No position thesis")
        p["reviews"] = (p["reviews"]+[decision])[-12:]
        self.save()

    def closed(self, evidence):
        p = self.data["position"]
        if p is None or not evidence:
            raise RuntimeError("Missing closure evidence")
        self.data["closed"].append({**p,"closure_evidence":evidence})
        self.data["position"] = None
        self.save()
