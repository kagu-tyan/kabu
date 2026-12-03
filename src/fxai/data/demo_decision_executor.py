"""Execute validated decisions on the pinned demo broker only."""
from fxai.research.trader_replay import validate_decision

def execute_decision(broker, raw, config, virtual_equity, expected_ticket):
    if broker.journal.pending() is not None:
        raise RuntimeError("Unreconciled order")
    _, _, quote, positions = broker.snapshot()
    position = positions[0] if positions else None
    if (position.ticket if position else None) != expected_ticket:
        raise RuntimeError("Position changed during model decision")
    decision = validate_decision(raw, position, config)
    action = decision["action"]
    if position and getattr(broker, "fixed_exit_pips", None) is not None and position.tp:
        return {"decision": decision, "execution": None, "note": "Fixed take-profit and stop-loss active"}
    if action == "WAIT":
        return {"decision": decision, "execution": None}
    if action in ("BUY", "SELL"):
        broker.entry(action, decision["plan"]["risk_pips"], virtual_equity)
    elif action == "EXIT":
        broker.exit(position.ticket)
    elif action == "HOLD":
        stop = decision["protective_price"]
        if stop is None:
            return {"decision": decision, "execution": None}
        buy = position.type == 0
        if not (position.sl < stop < quote.bid if buy else quote.ask < stop < position.sl):
            return {"decision": decision, "execution": None, "note": "Protective stop unchanged"}
        broker.tighten(position.ticket, stop)
    return {"decision": decision, "execution": broker.reconcile()}
