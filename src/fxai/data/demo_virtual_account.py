"""Virtual JPY account based on confirmed broker deals, not demo balance."""
import math
import sqlite3

class VirtualAccount:
    def __init__(self, path, login):
        self.db = sqlite3.connect(path, timeout=10)
        self.login = int(login)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS virtual_account (login INTEGER PRIMARY KEY)")
            self.db.execute("INSERT OR IGNORE INTO virtual_account VALUES (?)", (self.login,))
            self.db.execute("CREATE TABLE IF NOT EXISTS virtual_deals (login INTEGER, ticket INTEGER, net REAL NOT NULL, PRIMARY KEY(login,ticket))")
            self.db.execute("CREATE TABLE IF NOT EXISTS virtual_peak (login INTEGER PRIMARY KEY, equity REAL NOT NULL)")
            self.db.execute("INSERT OR IGNORE INTO virtual_peak VALUES (?,100000)", (self.login,))

    def ingest(self, deals):
        if deals is None:
            raise RuntimeError("Broker deal history unavailable")
        with self.db:
            for d in deals:
                if d.symbol != "AUDJPY" or d.magic != 261201:
                    continue
                net = sum(float(getattr(d,k)) for k in ("profit","commission","swap","fee"))
                if not math.isfinite(net):
                    raise ValueError("Invalid broker profit")
                self.db.execute("INSERT OR IGNORE INTO virtual_deals VALUES (?,?,?)", (self.login,int(d.ticket),net))

    def snapshot(self, positions):
        if positions is None:
            raise RuntimeError("Position snapshot unavailable")
        if any(p.symbol!="AUDJPY" or p.magic!=261201 for p in positions):
            raise RuntimeError("Unexpected position")
        cash = 100000 + self.db.execute("SELECT COALESCE(SUM(net),0) FROM virtual_deals WHERE login=?", (self.login,)).fetchone()[0]
        equity = cash + sum(float(p.profit)+float(p.swap) for p in positions)
        if not math.isfinite(equity):
            raise ValueError("Invalid equity")
        with self.db:
            self.db.execute("UPDATE virtual_peak SET equity=MAX(equity,?) WHERE login=?", (equity,self.login))
        peak = self.db.execute("SELECT equity FROM virtual_peak WHERE login=?", (self.login,)).fetchone()[0]
        return {"cash_yen":cash,"equity_yen":equity,"peak_yen":peak,"drawdown_yen":peak-equity,"entry_blocked":equity<=90000 or peak-equity>=10000}

    def close(self):
        self.db.close()
