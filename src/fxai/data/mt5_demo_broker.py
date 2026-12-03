"""Demo-only broker adapter. No orders are sent on import."""
import math
import time
import MetaTrader5 as mt5
from .demo_order_journal import DemoOrderJournal

class DemoOrderRejected(RuntimeError):
    """A locally rejected request; no order was sent."""


class DemoBroker:
    symbol = "AUDJPY"
    magic = 261201
    units = 10000
    fixed_exit_pips = None

    def __init__(self, login, offset_hours=2, journal_path=None, *, execution_enabled=False, fixed_exit_pips=None):
        self.login = int(login)
        self.fixed_exit_pips = fixed_exit_pips
        self.execution_enabled = execution_enabled is True
        self.offset = offset_hours * 3600
        if journal_path is None:
            raise ValueError('Persistent journal path required')
        self.journal = DemoOrderJournal(journal_path)
        self.blocked = self.journal.pending() is not None
        self.decision_context = None
        self.before_reconcile = None

    def snapshot(self):
        a, t = mt5.account_info(), mt5.terminal_info()
        if not a or not t or a.login != self.login or a.server != "OANDA-Japan MT5 Demo" or a.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("Expected pinned OANDA demo account")
        if a.currency != "JPY":
            raise RuntimeError("Virtual account requires JPY-denominated broker account")
        if not (t.connected and t.trade_allowed and not t.tradeapi_disabled and a.trade_allowed and a.trade_expert):
            raise RuntimeError("Trading unavailable")
        s, q = mt5.symbol_info(self.symbol), mt5.symbol_info_tick(self.symbol)
        positions, orders = mt5.positions_get(), mt5.orders_get()
        if any(x is None for x in (s,q,positions,orders)):
            raise RuntimeError("Incomplete broker snapshot")
        if orders or len(positions)>1 or any(p.magic!=self.magic or p.symbol!=self.symbol for p in positions):
            raise RuntimeError("Unexpected account exposure")
        age=time.time()-q.time_msc/1000+self.offset
        if not -2<=age<=60 or not 0<q.bid<=q.ask:
            raise RuntimeError("Stale or invalid quote")
        return a,s,q,positions

    def _send(self, request, position_identifier=None):
        if not self.execution_enabled or self.login != 400109406:
            raise RuntimeError("Demo order sending is not explicitly enabled for the authorized account")
        if self.blocked or self.journal.pending() is not None:
            raise RuntimeError("Reconciliation required; no automatic retry")
        check=mt5.order_check(request)
        if check is None or check.retcode!=0:
            raise DemoOrderRejected(f"Order check rejected: {check}")
        _, _, _, positions = self.snapshot()
        if "position" in request:
            if len(positions) != 1 or positions[0].ticket != request["position"]:
                raise RuntimeError("Position changed before send")
            if position_identifier is not None and positions[0].identifier != position_identifier:
                raise RuntimeError("Position identifier changed before send")
            if request["action"] == mt5.TRADE_ACTION_DEAL and abs(positions[0].volume-request["volume"]) > 1e-8:
                raise RuntimeError("Position volume changed before send")
        elif positions:
            raise RuntimeError("Unexpected position before entry")
        metadata = {"position_identifier": int(position_identifier)} if position_identifier is not None else {}
        if self.decision_context is not None:
            metadata["decision_context"] = self.decision_context
        intent_id = self.journal.begin({**request, **metadata})
        self.blocked=True
        self.snapshot()  # Recheck the pinned demo immediately before the send.
        result=mt5.order_send(request)
        self.journal.record_result(intent_id, None if result is None else {k: v for k, v in result._asdict().items() if k != 'request'})
        if result is None or result.retcode!=mt5.TRADE_RETCODE_DONE:
            raise RuntimeError(f"Order outcome requires reconciliation: {result}")
        # Keep blocked until caller explicitly reconciles broker state.
        return result

    def _find_execution_deal(self, intent_id, request, result, positions):
        """Retry reads only; require the exact returned deal ID and owned symbol/magic."""
        from datetime import datetime, timedelta, timezone

        deal_id = int(result.get("deal") or 0)
        order_id = int(result.get("order") or 0)
        if deal_id <= 0:
            raise RuntimeError("Completed response has no deal ticket; reconciliation required")
        created = self.journal.db.execute(
            "SELECT created FROM intents WHERE id=?", (intent_id,)).fetchone()[0]
        # Include both UTC and broker-server-labelled timestamps. Identity checks,
        # not time proximity, determine which deal can acknowledge this intent.
        start = datetime.fromisoformat(created) - timedelta(days=1)
        end = datetime.now(timezone.utc) + timedelta(days=1)
        identifiers = {int(p.identifier) for p in positions}
        if request.get("position_identifier"):
            identifiers.add(int(request["position_identifier"]))
        errors = []

        def query(label, *args, **kwargs):
            rows = mt5.history_deals_get(*args, **kwargs)
            if rows is None:
                errors.append((label, mt5.last_error()))
            return rows or ()

        def match(rows, *, check_order):
            matches = [d for d in rows if int(d.ticket) == deal_id
                       and d.symbol == self.symbol and d.magic == self.magic]
            if check_order and order_id:
                matches = [d for d in matches if int(d.order) == order_id]
            if len(matches) > 1:
                raise RuntimeError("Duplicate exact deal identity")
            return matches[0] if matches else None

        for attempt in range(8):
            # Recheck the demo account before every retry; never send here.
            self.snapshot()
            errors.clear()
            if order_id:
                deal = match(query("order", ticket=order_id), check_order=False)
                if deal is not None:
                    return deal
            for identifier in sorted(identifiers):
                deal = match(query("position", position=identifier), check_order=True)
                if deal is not None:
                    return deal
            deal = match(query("range", start, end, group=self.symbol), check_order=True)
            if deal is not None:
                return deal
            if attempt < 7:
                time.sleep(1)
        raise RuntimeError(
            f"Execution history unavailable after read-only retries; "
            f"intent={intent_id}, order={order_id}, deal={deal_id}, errors={errors}. "
            "Pending intent retained; do not resend.")

    def reconcile(self):
        """Confirm successful requests against broker state; ambiguity stays blocked."""
        import json
        pending = self.journal.pending()
        if pending is None:
            self.blocked = False
            return None
        intent_id, request_json, result_json = pending
        request = json.loads(request_json)
        result = json.loads(result_json) if result_json else None
        if not result or result.get("retcode") != mt5.TRADE_RETCODE_DONE:
            raise RuntimeError("Unknown or incomplete execution; manual reconciliation required")
        _, s, _, positions = self.snapshot()
        tolerance = 10 ** (-s.digits) / 2
        if request["action"] == mt5.TRADE_ACTION_SLTP:
            identifier = request.get("position_identifier")
            if positions:
                if len(positions) != 1 or (positions[0].identifier != identifier if identifier is not None else positions[0].ticket != request["position"]) or abs(positions[0].sl-request["sl"]) > tolerance:
                    raise RuntimeError("Stop modification not confirmed")
                evidence = {"position": positions[0]._asdict()}
            else:
                if identifier is None:
                    raise RuntimeError("Missing stop position identifier")
                related = mt5.history_deals_get(position=int(identifier))
                if not related:
                    raise RuntimeError("Stop closure history unavailable")
                entries = [d for d in related if d.entry == mt5.DEAL_ENTRY_IN]
                exits = [d for d in related if d.entry == mt5.DEAL_ENTRY_OUT]
                if not entries or not exits or any(d.symbol != self.symbol or d.magic != self.magic for d in entries+exits) or abs(sum(d.volume for d in entries)-sum(d.volume for d in exits))>1e-8:
                    raise RuntimeError("Stop closure not confirmed")
                evidence = {"closed_deals":[d._asdict() for d in exits]}
        else:
            deal = self._find_execution_deal(intent_id, request, result, positions)
            # The position may have changed while waiting for history.
            _, s, _, positions = self.snapshot()
            tolerance = 10 ** (-s.digits) / 2
            if abs(deal.volume-request["volume"]) > 1e-8 or deal.type != request["type"]:
                raise RuntimeError("Execution mismatch")
            if "position" in request:
                if positions or deal.entry != mt5.DEAL_ENTRY_OUT or deal.position_id != request.get("position_identifier", request["position"]):
                    raise RuntimeError("Exit not confirmed")
            else:
                if deal.entry != mt5.DEAL_ENTRY_IN:
                    raise RuntimeError("Entry not confirmed")
                if positions:
                    p = positions[0]
                    if p.identifier != deal.position_id or p.type != request["type"] or abs(p.volume-request["volume"]) > 1e-8 or abs(p.sl-request["sl"]) > tolerance or ("tp" in request and abs(p.tp-request["tp"]) > tolerance):
                        raise RuntimeError("Entry position mismatch")
            evidence = {"deal": deal._asdict(), "positions": [p._asdict() for p in positions]}
            if "position" not in request and not positions:
                related = mt5.history_deals_get(position=int(deal.position_id))
                if not related:
                    raise RuntimeError("Immediate closure history unavailable")
                entries = [d for d in related if d.entry == mt5.DEAL_ENTRY_IN]
                exits = [d for d in related if d.entry == mt5.DEAL_ENTRY_OUT]
                if len(entries) != 1 or entries[0].ticket != deal.ticket or not exits or any(d.symbol != self.symbol or d.magic != self.magic for d in entries+exits) or abs(sum(d.volume for d in exits)-deal.volume)>1e-8:
                    raise RuntimeError("Immediate closure not confirmed")
                evidence["closed_deals"] = [d._asdict() for d in exits]
        if "decision_context" in request:
            if self.before_reconcile is None:
                raise RuntimeError("Thesis persistence callback required")
            self.before_reconcile(intent_id, request, evidence)
        elif self.before_reconcile is not None:
            raise RuntimeError("Legacy order lacks durable decision context")
        self.journal.reconcile(intent_id, evidence)
        self.blocked = False
        return evidence

    def entry(self, action, risk_pips, virtual_equity):
        a,s,q,positions=self.snapshot()
        if self.fixed_exit_pips is not None:
            risk_pips = self.fixed_exit_pips
        if positions or action not in ("BUY","SELL"):
            raise RuntimeError("Invalid entry state")
        if not math.isfinite(risk_pips) or not 0<risk_pips<=100:
            raise RuntimeError("Invalid risk")
        if not math.isfinite(virtual_equity) or virtual_equity<=0 or (self.fixed_exit_pips is None and virtual_equity<=90000):
            raise DemoOrderRejected("Virtual drawdown limit")
        if q.ask-q.bid>0.03:
            raise DemoOrderRejected("Spread too wide")
        buy=action=="BUY"
        side=mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL
        price=q.ask if buy else q.bid
        volume=self.units/s.trade_contract_size
        if not s.volume_min<=volume<=s.volume_max or abs(volume/s.volume_step-round(volume/s.volume_step))>1e-7:
            raise RuntimeError("Invalid volume")
        margin=mt5.order_calc_margin(side,self.symbol,volume,price)
        if margin is None or not math.isfinite(margin) or margin<0 or margin>virtual_equity or (self.fixed_exit_pips is None and risk_pips*100>virtual_equity-90000):
            raise DemoOrderRejected("Virtual capital limit")
        stop=round(price+(-1 if buy else 1)*risk_pips*0.01,s.digits)
        request = dict(action=mt5.TRADE_ACTION_DEAL,symbol=self.symbol,volume=volume,type=side,price=price,sl=stop,deviation=10,type_filling=mt5.ORDER_FILLING_IOC,type_time=mt5.ORDER_TIME_GTC,magic=self.magic)
        if self.fixed_exit_pips is not None:
            request["tp"] = round(price+(1 if buy else -1)*risk_pips*0.01,s.digits)
        return self._send(request)

    def tighten(self, ticket, stop):
        _,s,q,positions=self.snapshot()
        if len(positions)!=1 or positions[0].ticket!=ticket:
            raise RuntimeError("Position mismatch")
        p=positions[0]
        stop=round(float(stop),s.digits)
        buy=p.type==mt5.POSITION_TYPE_BUY
        if not math.isfinite(stop) or stop<=0 or not p.sl or (buy and not p.sl<stop<q.bid) or (not buy and not q.ask<stop<p.sl):
            raise DemoOrderRejected("Stop must tighten")
        return self._send(dict(action=mt5.TRADE_ACTION_SLTP,symbol=self.symbol,position=ticket,sl=stop,tp=p.tp,magic=self.magic), position_identifier=p.identifier)

    def exit(self,ticket):
        _,s,q,positions=self.snapshot()
        if len(positions)!=1 or positions[0].ticket!=ticket:
            raise RuntimeError("Position mismatch")
        p=positions[0]
        buy=p.type==mt5.POSITION_TYPE_BUY
        return self._send(dict(action=mt5.TRADE_ACTION_DEAL,symbol=self.symbol,position=ticket,volume=p.volume,type=mt5.ORDER_TYPE_SELL if buy else mt5.ORDER_TYPE_BUY,price=q.bid if buy else q.ask,deviation=10,type_filling=mt5.ORDER_FILLING_IOC,type_time=mt5.ORDER_TIME_GTC,magic=self.magic), position_identifier=p.identifier)
