"""Live context construction without simulated order execution."""
import pandas as pd
from fxai.research.trader_replay import (
    prepare_candles, build_market_context, _context, Experience,
    model_evidence_packet, forecast_feedback,
)
from fxai.research.trader_experience_bank import retrieve_experience

def build_live_packet(candles, *, now, bid, ask, position, account, memories,
                      recent_thoughts=(), notifications=(), recent_m1=()):
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("Timezone required")
    data = prepare_candles(candles)
    data = data.loc[data.timestamp + pd.Timedelta(minutes=15) <= now].reset_index(drop=True)
    if len(data) < 250 or not 0 < bid <= ask:
        raise ValueError("Insufficient live evidence")
    i = len(data)-1
    close_time = data.iloc[i].timestamp + pd.Timedelta(minutes=15)
    if now-close_time > pd.Timedelta(minutes=20):
        raise ValueError("Stale market context")
    context = build_market_context(data)
    if not bool(context.iloc[i]["context_ready"]):
        raise ValueError("Context not ready")
    current = _context(context.iloc[i])
    experience = Experience(data, context)
    experience.advance(i)
    known_at = now.isoformat()
    # Do not include memories whose recorded availability is in the future.
    packet = {
        "known_at": known_at, "completed_m15_known_at": close_time.isoformat(),
        "context": current, "context_ready": True,
        "current_mid": (bid+ask)/2, "spread_pips": (ask-bid)/0.01,
        "fixed_forecast_horizon": 8, "position": position,
        "recent_thoughts": list(recent_thoughts)[-12:],
        "recent_bars": [{"bar": r.timestamp.isoformat(), **{k: float(r[k]) for k in ("open_mid","high_mid","low_mid","close_mid")}} for _,r in data.tail(16).iterrows()],
        "recent_m1": list(recent_m1)[-30:],
        "market_notification": list(notifications),
        "market_experience": experience.retrieve(current),
        "past_trader_experience": retrieve_experience(memories, current, known_at=known_at),
        "cash_yen": account["cash_yen"], "equity_yen": account["equity_yen"],
        "risk_limits": {"max_risk_pips":100,"minimum_risk_pips":1,"max_spread_pips":3,"slippage_pips":0.2,"units":10000},
        "evidence_warning": "Completed observations only; live feedback and post-exit diagnostics not yet connected.",
    }
    return model_evidence_packet(packet)
