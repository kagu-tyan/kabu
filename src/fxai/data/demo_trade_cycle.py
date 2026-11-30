"""One demo decision cycle; no unverified execution is retried."""
from functools import partial
from fxai.data.demo_decision_executor import execute_decision
from fxai.data.demo_recovery import apply_execution
from fxai.data.mt5_demo_broker import DemoOrderRejected
from fxai.research.trader_replay import validate_decision


def configure_recovery(broker, state):
    broker.before_reconcile = partial(apply_execution, state)


def run_cycle(broker, state, account, raw, config, expected_ticket, packet):
    if broker.journal.pending() is not None:
        raise RuntimeError("Pending execution requires reconciliation")
    _, _, quote, positions = broker.snapshot()
    position = positions[0] if positions else None
    if (position.ticket if position else None) != expected_ticket:
        return {"execution": None, "note": "Position changed while AI was thinking; fresh review required", "refresh_required": True}
    saved = state.data["position"]
    if bool(saved) != bool(position) or (position and saved["identifier"] != position.identifier):
        raise RuntimeError("Position thesis mismatch")
    funds = account.snapshot(positions)
    decision = validate_decision(raw, position, config)
    decision.update(known_at=packet["known_at"], origin_mid=packet["current_mid"],
                    origin_bid=packet.get("current_bid"), origin_ask=packet.get("current_ask"),
                    observed_context=packet["context"], learning_update=raw.get("learning_update",""))
    state.record(decision)
    if decision["action"] in ("BUY","SELL"):
        remaining = 10000-funds["drawdown_yen"]
        if funds["entry_blocked"] or decision["plan"]["risk_pips"]*100 > remaining:
            return {"decision":decision,"execution":None,"note":"Virtual capital protection"}
    configure_recovery(broker, state)
    broker.decision_context = decision
    try:
        result = execute_decision(broker,raw,config,funds["equity_yen"],expected_ticket)
    except DemoOrderRejected as exc:
        result = {"execution": None, "note": str(exc), "rejected_before_send": True}
    finally:
        broker.decision_context = None
    if decision["action"] == "HOLD" and not result["execution"]:
        state.reviewed(decision)
    result["decision"] = decision
    return result
