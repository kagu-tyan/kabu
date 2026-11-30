"""Continuous read-only shadow trader; never sends orders."""
import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from collections import deque
import MetaTrader5 as mt5

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fxai.data.mt5_live import load_mt5_m15_candles
from fxai.research.live_trader_context import build_live_packet
from fxai.research.trader_replay import SYSTEM_PROMPT, ACTIVE_OPPORTUNITY_PROMPT, ReplayConfig, validate_decision
from fxai.research.wait_review import LEARNING_PROMPT
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.trader_experience_bank import load_experience_bank

def quote(login, offset):
    if not mt5.initialize():
        raise RuntimeError("MT5 unavailable")
    try:
        a = mt5.account_info()
        if not a or a.login != login or a.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO or a.server != "OANDA-Japan MT5 Demo":
            raise RuntimeError("Pinned demo account required")
        q = mt5.symbol_info_tick("AUDJPY")
        if q is None or not 0 < q.bid <= q.ask or not -2 <= time.time()-q.time_msc/1000+offset*3600 <= 60:
            raise RuntimeError("Invalid or stale quote")
        return float(q.bid), float(q.ask)
    finally:
        mt5.shutdown()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--login", type=int, required=True)
    p.add_argument("--offset", type=int, default=2)
    p.add_argument("--max-calls", type=int, default=20)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    llm = LLMConfig.from_env()
    prompt = SYSTEM_PROMPT + "\n" + ACTIVE_OPPORTUNITY_PROMPT + "\n" + LEARNING_PROMPT
    memories = load_experience_bank(ROOT / "research" / "trader_replays")
    out = ROOT / "research" / "live_shadow"
    out.mkdir(parents=True, exist_ok=True)
    thoughts = deque(maxlen=12)
    last_mid = last_time = last_call = None
    calls = 0
    while calls < args.max_calls:
        bid, ask = quote(args.login,args.offset)
        now = datetime.now(timezone.utc)
        mid = (bid+ask)/2
        elapsed = None if last_time is None else (now-last_time).total_seconds()
        move = 0 if last_mid is None else (mid-last_mid)/0.01
        reasons = []
        if last_call is None:
            reasons.append({"event":"initial_start"})
        elif (now-last_call).total_seconds() >= 3600:
            reasons.append({"event":"scheduled_review"})
        if elapsed is not None and 45 <= elapsed <= 90 and abs(move)>=8:
            reasons.append({"event":"minute_price_change","move_pips":move,"elapsed_seconds":elapsed})
        last_mid, last_time = mid, now
        if reasons:
            candles = load_mt5_m15_candles()
            bid, ask = quote(args.login,args.offset)
            now = datetime.now(timezone.utc)
            packet = build_live_packet(candles, now=now, bid=bid, ask=ask, position=None,
                account={"cash_yen":100000,"equity_yen":100000}, memories=memories,
                recent_thoughts=thoughts, notifications=reasons)
            result = generate_json_with_usage(prompt,json.dumps(packet,ensure_ascii=False,allow_nan=False),llm)
            decision = validate_decision(result.payload,None,ReplayConfig(forecast_horizon=8,max_risk_pips=100))
            decision.update(known_at=packet["known_at"],observed_context=packet["context"],origin_mid=packet["current_mid"])
            thoughts.append(decision)
            record = {"decision":decision,"wake_reasons":reasons,"usage":result.usage,"orders_sent":0}
            with (out/"decisions.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
            print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
            calls += 1
            last_call = now
            if args.once:
                break
        time.sleep(60)
    print("Shadow finished. Orders sent: 0")

if __name__ == "__main__":
    main()
