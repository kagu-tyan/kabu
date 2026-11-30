"""Idempotent application of verified execution evidence before journal acknowledgement."""
from copy import deepcopy


def apply_execution(state, intent_id, request, evidence):
    """Persist thesis and applied intent together; safe to repeat after a crash.

    Only the broker's verified evidence is accepted. Unknown/partial orders
    remain pending and are never retried automatically.
    """
    previous = state.data
    if intent_id in previous.get("applied_intents", []):
        return
    decision = request.get("decision_context")
    if not isinstance(decision, dict):
        raise RuntimeError("Missing durable decision context; manual reconciliation required")
    data = deepcopy(previous)
    action = decision["action"]
    saved = data["position"]
    deal = evidence.get("deal")
    if action in ("BUY", "SELL"):
        if saved or not deal:
            raise RuntimeError("Cannot restore entry thesis")
        positions = evidence.get("positions", [])
        identifier = int(deal["position_id"])
        if positions:
            if len(positions) != 1 or int(positions[0]["identifier"]) != identifier:
                raise RuntimeError("Entry identifier mismatch")
            p = positions[0]
            ticket, price = int(p["ticket"]), float(p["price_open"])
        elif evidence.get("closed_deals"):
            ticket, price = None, float(deal["price"])
        else:
            raise RuntimeError("No confirmed entry position or closure")
        thesis = {"ticket": ticket, "identifier": identifier,
                  "side": 1 if action == "BUY" else -1, "entry_price": price,
                  "original_decision": decision, "reviews": [],
                  "notified_profit_tier": 0, "entry_evidence": evidence}
        if positions:
            data["position"] = thesis
        else:
            data["closed"].append({**thesis, "closure_evidence": {
                "deals": evidence["closed_deals"], "source": "broker_history"}})
    elif action == "EXIT":
        if not saved or not deal or int(deal["position_id"]) != saved["identifier"]:
            raise RuntimeError("Cannot restore exit thesis")
        data["closed"].append({**saved, "closure_evidence": evidence})
        data["position"] = None
    elif action == "HOLD":
        if not saved:
            raise RuntimeError("Cannot restore stop review")
        p = evidence.get("position")
        if p and int(p["identifier"]) != saved["identifier"]:
            raise RuntimeError("Stop review identifier mismatch")
        saved["reviews"] = (saved["reviews"] + [decision])[-12:]
    else:
        raise RuntimeError("Unexpected action for execution evidence")
    data["applied_intents"] = (data.get("applied_intents", []) + [intent_id])[-256:]
    state.data = data
    try:
        state.save()
    except BaseException:
        state.data = previous
        raise
