"""BOSS-informed AI; real read-only quotes, simulated positions, no order interface."""
import argparse
from collections import deque
from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fxai.research.boss_physics import PROMPT, load_model, observation, ticks_to_bars
from fxai.research.boss_paper import PaperAccount
from fxai.research.boss_context import REVIEW_PROMPT, compact_packet, encode, input_audit, physics_review


def snapshot(mt5, login, offset):
    account=mt5.account_info(); terminal=mt5.terminal_info()
    if not account or account.login!=login or account.server!="OANDA-Japan MT5 Demo" or account.trade_mode!=mt5.ACCOUNT_TRADE_MODE_DEMO or not terminal or not terminal.connected:
        raise RuntimeError("Pinned OANDA demo login required")
    q=mt5.symbol_info_tick("AUDJPY")
    if q is None or not 0<q.bid<=q.ask or not -2<=time.time()-q.time_msc/1000+offset*3600<=60:
        raise RuntimeError("Invalid or stale quote")
    return float(q.bid),float(q.ask)


def market_physics(mt5, now, offset, model):
    # MT5 timestamps use the same broker offset as current quote validation.
    # Verify latest tick age before using true midpoint history.
    end=now+timedelta(hours=offset)
    ticks=mt5.copy_ticks_range("AUDJPY",end-timedelta(hours=8),end,mt5.COPY_TICKS_ALL)
    out={"activity_status":"tick_history_unavailable"}
    if ticks is not None and len(ticks):
        ts=ticks["time_msc"].astype(np.int64)-offset*3600000
        last=ts.max()
        age=(now.timestamp()*1000-last)/1000
        if -2<=age<=60:
            valid=ts<=int(now.timestamp()*1000)
            bars=ticks_to_bars(ts[valid],ticks["bid"][valid],ticks["ask"][valid])
            # Partial final minute is removed inside observation.
            out=observation(bars,now,model,"mid")
        else:
            out["activity_status"]="tick_timestamp_mismatch_or_stale"
    # Longer history is BID only; never pretend it is the trained MID model.
    rates=mt5.copy_rates_from_pos("AUDJPY",mt5.TIMEFRAME_M1,1,10000)
    if rates is not None and len(rates):
        b=pd.DataFrame(dict(Time=(rates["time"].astype(np.int64)-offset*3600+60)*1000,
                            Close=rates["close"],High=rates["high"],Low=rates["low"]))
        if -2<=(now.timestamp()*1000-b.Time.max())/1000<=180:
            proxy=observation(b,now,None,"bid")
            out["long_history_bid_proxy"]={"price_basis":"bid","motion":proxy.get("v1_motion_diagnostics"),"reference":proxy.get("v1_reference")}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--login",type=int,required=True)
    p.add_argument("--offset",type=int,default=2)
    p.add_argument("--model",type=Path,default=Path("research/boss_physics/model.json"))
    p.add_argument("--allow-untrained",action="store_true",help="Explicitly run without statistical predictions")
    p.add_argument("--compare",action="store_true",help="Also call a separate baseline AI; increases API costs")
    p.add_argument("--max-calls",type=int,default=20,help="Maximum calls per variant")
    p.add_argument("--once",action="store_true")
    p.add_argument("--full-context",action="store_true",help="Disable experience compaction for comparison")
    p.add_argument("--verbose",action="store_true",help="Print full decision and input audit; full JSONL is always saved")
    p.add_argument("--physics-only",action="store_true",help="Print observations once; no AI calls")
    args=p.parse_args()
    if args.max_calls<1:p.error("Positive max-calls required")
    if args.model.exists():model=load_model(args.model)
    elif args.allow_untrained:model=None
    else:p.error("Train the model first or explicitly use --allow-untrained")
    import MetaTrader5 as mt5
    if args.physics_only:
        if not mt5.initialize():raise RuntimeError("MT5 initialize failed")
        try:
            snapshot(mt5,args.login,args.offset)
            print(json.dumps(market_physics(mt5,datetime.now(timezone.utc),args.offset,model),ensure_ascii=False,indent=2,allow_nan=False))
        finally:
            mt5.shutdown()
        return
    from fxai.data.mt5_live import load_mt5_m15_candles
    from fxai.research.live_trader_context import build_live_packet
    from fxai.research.trader_replay import SYSTEM_PROMPT, ReplayConfig, validate_decision
    from fxai.research.wait_review import LEARNING_PROMPT
    from fxai.research.llm import LLMConfig, generate_json_with_usage
    from fxai.research.trader_experience_bank import load_experience_bank
    # Match deployed autonomous prompt without invoking its main function.
    from run_mt5_demo_trader import AUTONOMOUS_TRADER_PROMPT, parse_next_wake

    cfg=ReplayConfig(forecast_horizon=8,max_risk_pips=100,units=10000,max_drawdown_yen=10000)
    llm=LLMConfig.from_env()
    memories=load_experience_bank(ROOT/"research"/"trader_replays")
    common=SYSTEM_PROMPT.split("\n\n",1)[1]+"\n"+LEARNING_PROMPT+"\n"+AUTONOMOUS_TRADER_PROMPT+"""
研究用の仮想口座であり実注文はない。約定はサンプリングしたBid/Askの近似。次に分析したい価格をJSONのnext_wakeにupper_price,lower_price,reasonで指定せよ。売買注文ではない。"""
    variants=["boss","baseline"] if args.compare else ["boss"]
    state={name:dict(account=PaperAccount(),thoughts=deque(maxlen=12),wake=None,last=None,calls=0) for name in variants}
    out=ROOT/"research"/"boss_ai_paper"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    def log(record):
        with (out/"events.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
        shown=record
        if not args.verbose and record.get("event")=="input_audit":
            audit=record["audit"]
            shown={**record,"audit":{k:audit[k] for k in ("system_prompt","packet_before","packet_after")}}
            shown["audit"]["largest_sections"]=sorted(audit["fields"].items(),key=lambda item:item[1]["before"]["utf8_bytes"],reverse=True)[:5]
        elif not args.verbose and record.get("event")=="decision":
            d=record["decision"]
            shown={**{k:record[k] for k in ("event","variant","paper_action","cash_yen","equity_yen","sampled_dd_yen","closed_trades","usage","orders_sent")},
                   "decision":{k:d[k] for k in ("action","market_read","reason","forecast","learning_update","boss_review") if k in d},
                   "next_wake":record.get("next_wake")}
        print(json.dumps(shown,ensure_ascii=False,allow_nan=False),flush=True)
    log(dict(event="start",orders_sent=0,variants=variants,trained=model is not None,model_cutoff=model["cutoff"] if model else None,llm=llm.model,compacted=not args.full_context,log_path=str(out/"events.jsonl")))
    if not mt5.initialize():raise RuntimeError("MT5 initialize failed")
    def quote():return snapshot(mt5,args.login,args.offset)
    try:
        while any(s["calls"]<args.max_calls for s in state.values()):
            try:
                bid,ask=quote()
            except RuntimeError:
                if args.once:raise
                time.sleep(15);continue
            now=datetime.now(timezone.utc); mid=(bid+ask)/2; ready=[]
            for name,s in state.items():
                closed=s["account"].observe(bid,ask,now.isoformat())
                if closed:log(dict(event="paper_stop",variant=name,trade=closed,orders_sent=0))
                w=s["wake"]
                trigger=closed or s["last"] is None or (now-s["last"]).total_seconds()>=3600 or (w and (mid>=w["upper_price"] or mid<=w["lower_price"]))
                if s["calls"]<args.max_calls and trigger:ready.append(name)
            if ready:
                candles=load_mt5_m15_candles()
                if not mt5.initialize():raise RuntimeError("MT5 reconnect failed")
                bid,ask=quote(); now=datetime.now(timezone.utc)
                physics=market_physics(mt5,now,args.offset,model) if "boss" in ready else None
                # All ready variants receive the same market evidence timestamp and quote.
                for name in ready:
                    s=state[name]; a=s["account"]; a.observe(bid,ask,now.isoformat())
                    packet=build_live_packet(candles,now=now,bid=bid,ask=ask,position=a.packet(bid,ask),
                        account={"cash_yen":a.cash,"equity_yen":a.equity(bid,ask)},memories=memories,
                        recent_thoughts=s["thoughts"],notifications=[{"event":"paper_review"}])
                    packet["paper_closed_trades"]=a.trades[-6:]
                    packet["simulation_note"]="quote sampled only; no real fills, no swap"
                    if name=="boss":packet["boss_physics"]=physics
                    s["calls"]+=1;s["last"]=now;s["wake"]=None
                    prompt=common+("\n"+PROMPT+"\n"+REVIEW_PROMPT if name=="boss" else "")
                    sent=packet if args.full_context else compact_packet(packet)
                    audit=input_audit(prompt,packet,sent)
                    log(dict(event="input_audit",variant=name,audit=audit,orders_sent=0))
                    result=None
                    try:
                        result=generate_json_with_usage(prompt,encode(sent),llm)
                        d=validate_decision(result.payload,packet["position"],cfg)
                        if name=="boss":d["boss_review"]=physics_review(result.payload.get("boss_review"),physics)
                    except (ValueError,RuntimeError) as e:
                        log(dict(event="decision_rejected",variant=name,error=type(e).__name__,usage=result.usage if result else None,orders_sent=0));continue
                    # Execute only against a fresh simulated quote, not the old observation.
                    try:ev_bid,ev_ask=quote()
                    except RuntimeError:
                        log(dict(event="paper_fill_skipped_stale_quote",variant=name,orders_sent=0));continue
                    fill_at=datetime.now(timezone.utc).isoformat()
                    filled=a.apply(d,ev_bid,ev_ask,fill_at,packet["current_mid"])
                    d.update(known_at=packet["known_at"],origin_mid=packet["current_mid"],learning_update=str(result.payload.get("learning_update",""))[:600])
                    s["thoughts"].append(d);s["wake"]=parse_next_wake(result.payload,(ev_bid+ev_ask)/2)
                    log(dict(event="decision",variant=name,decision=d,physics=physics if name=="boss" else None,paper_action=filled,
                             cash_yen=a.cash,equity_yen=a.equity(ev_bid,ev_ask),sampled_dd_yen=a.max_dd,position=a.position,
                             closed_trades=len(a.trades),usage=result.usage,next_wake=s["wake"],orders_sent=0))
                if args.once:break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        mt5.shutdown()
        for name,s in state.items():
            a=s["account"]
            log(dict(event="finish",variant=name,calls=s["calls"],cash_yen=a.cash,position=a.position,trades=a.trades,sampled_dd_yen=a.max_dd,orders_sent=0))

if __name__=="__main__":main()
