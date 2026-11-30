"""One demo decision cycle. Caller owns monitoring and history synchronization."""
from fxai.data.demo_decision_executor import execute_decision
from fxai.research.trader_replay import validate_decision

def run_cycle(broker, state, account, raw, config, expected_ticket, packet):
    if broker.journal.pending() is not None:
        raise RuntimeError("Pending execution requires reconciliation")
    _, _, _, positions = broker.snapshot()
    position = positions[0] if positions else None
    if (position.ticket if position else None) != expected_ticket:
        raise RuntimeError("Position changed while AI was thinking")
    saved = state.data["position"]
    if bool(saved) != bool(position) or (position and saved["identifier"] != position.identifier):
        raise RuntimeError("Position thesis mismatch")
    funds = account.snapshot(positions)
    decision = validate_decision(raw, position, config)
    decision.update(known_at=packet["known_at"], origin_mid=packet["current_mid"],
                    learning_update=raw.get("learning_update",""))
    state.record(decision)
    if decision["action"] in ("BUY","SELL"):
        if funds["entry_blocked"] or decision["plan"]["risk_pips"]*100 > 10000-funds["drawdown_yen"]:
            return {"decision":decision,"execution":None,"note":"Virtual capital protection"}
    result = execute_decision(broker,raw,config,funds["equity_yen"],expected_ticket)
    evidence = result["execution"]
    action = decision["action"]
    if action in ("BUY","SELL") and evidence:
        _,_,_,after = broker.snapshot()
        if len(after)!=1:
            raise RuntimeError("Entry state changed before thesis persistence")
        state.opened(after[0],decision)
    elif action == "EXIT" and evidence:
        state.closed(evidence)
    elif action == "HOLD":
        state.reviewed(decision)
    return result
