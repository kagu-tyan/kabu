"""Synchronize confirmed demo fills before subsequent AI decisions."""
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

def synchronize(broker, state, account, *, history_start):
    if history_start.tzinfo is None:
        raise ValueError("History start must be timezone aware")
    if broker.journal.pending() is not None:
        raise RuntimeError("Pending order must be reconciled first")
    _, _, _, positions = broker.snapshot()
    end = datetime.now(timezone.utc) + timedelta(seconds=max(0,broker.offset)+60)
    deals = mt5.history_deals_get(history_start,end)
    if deals is None:
        raise RuntimeError("Deal history unavailable")
    own = [d for d in deals if d.symbol==broker.symbol and d.magic==broker.magic]
    saved = state.data["position"]
    if saved and not positions:
        related = mt5.history_deals_get(position=int(saved["identifier"]))
        if related is None:
            raise RuntimeError("Position history unavailable")
        exits = [d for d in related if d.symbol==broker.symbol and d.entry==mt5.DEAL_ENTRY_OUT]
        entries = [d for d in related if d.symbol==broker.symbol and d.entry==mt5.DEAL_ENTRY_IN]
        if not entries or not exits or abs(sum(d.volume for d in entries)-sum(d.volume for d in exits))>1e-8:
            raise RuntimeError("Closure not confirmed")
        if any(d.magic!=broker.magic for d in entries+exits):
            raise RuntimeError("Unexpected external execution")
        own.extend(entries+exits)
        account.ingest(own)
        state.closed({"deals":[d._asdict() for d in exits],"source":"broker_history"})
    elif bool(saved)!=bool(positions) or (saved and saved["identifier"]!=positions[0].identifier):
        raise RuntimeError("Broker and saved thesis disagree")
    account.ingest(own)
    return account.snapshot(positions)
