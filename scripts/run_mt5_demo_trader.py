"""Integrated demo trader. Default is read-only; execution requires explicit opt-in."""
import argparse
import json
import math
import sys
import time
import msvcrt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fxai.data.mt5_demo_broker import DemoBroker
from fxai.data.demo_virtual_account import VirtualAccount
from fxai.data.demo_trader_state import TraderState
from fxai.data.demo_history_sync import synchronize
from fxai.data.demo_wake import WakeMonitor
from fxai.data.demo_market_observations import load_market_observations
from fxai.data.demo_trade_cycle import run_cycle, configure_recovery
from fxai.data.mt5_live import load_mt5_m15_candles
from fxai.research.live_trader_context import build_live_packet
from fxai.research.trader_replay import SYSTEM_PROMPT, ACTIVE_OPPORTUNITY_PROMPT, ReplayConfig, validate_decision, model_evidence_packet
from fxai.research.demo_live_learning import LiveLearning
from fxai.research.wait_review import LEARNING_PROMPT
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.trader_experience_bank import load_experience_bank

LIVE_TRADE_MANAGEMENT_PROMPT = """デモ運用でのエントリーと保有の計画を立てよ。
BUY/SELLの前に、最初に取りに行く具体的な価格と狙う値幅をthesisに書け。節目に届く前に入る、抜けたところで入る、抜けた後の戻りを待つ、のうち今の入り方を選んだ理由をreasonに書け。節目の一時的な抜けや反発を想定し、どこまでの逆行なら仮説が成立するか、どの値動きなら仮説が崩れるかをinvalidationに書け。次の目標までの値幅が費用とリスクに見合うかを、今のエントリー候補価格から判断せよ。

extension_conditionには、最初の目標に到達した後も保有するために必要な具体的な値動きと、どんな戻りや失速なら決済を検討するかを書け。既存ポジションでは当初の計画と観測された動きを照合せよ。最初の目標に到達した後は、そこから先の値幅を狙う根拠が実際に出たか、含み益を返すリスクに見合うかを判断せよ。続伸の根拠が確認できればHOLDを選べる。戻りや失速で続伸の根拠が崩れたら、自分でEXITを選ぶことも検討せよ。到達しただけで機械的に決済せず、元の仮説がまだ崩れていないという理由だけで保有を続けるな。

ストップ変更は、どの支持抵抗や戻りの構造を根拠に置くかを説明せよ。建値に戻すこと自体を変更理由にするな。保有中のnext_wakeのreasonには、各価格で何を観察して保有・ストップ変更・決済を見直すかを書け。既存のストップ、資金保護、発注制約を守れ。"""


def parse_next_wake(payload, mid):
    plan=payload.get("next_wake")
    if not isinstance(plan,dict):
        return None
    upper,lower=plan.get("upper_price"),plan.get("lower_price")
    reason=plan.get("reason")
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (upper,lower)):
        return None
    if not 0<lower<mid<upper or not isinstance(reason,str) or not reason.strip() or len(reason)>600:
        return None
    return {"upper_price":upper,"lower_price":lower,"reason":reason}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--login",type=int,required=True)
    p.add_argument("--offset",type=int,default=2)
    p.add_argument("--max-calls",type=int,default=None,help="Optional AI call limit; omitted means unlimited")
    p.add_argument("--once",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--execute-demo",action="store_true")
    mode.add_argument("--reconcile-only",action="store_true",help="Recover existing confirmed order and print state; no new orders or AI calls")
    args=p.parse_args()
    if args.max_calls is not None and args.max_calls < 1:
        p.error("--max-calls must be positive when specified")
    if args.execute_demo and args.login != 400109406:
        p.error("Execution restricted to the authorized demo login")
    folder=ROOT/"research"/"demo_trader"/str(args.login)
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/"trader.lock").open("a+b")
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        lock.close()
        raise RuntimeError("Another trader is already running")
    broker=DemoBroker(args.login,args.offset,str(folder/"orders.sqlite"),execution_enabled=args.execute_demo)
    account=VirtualAccount(str(folder/"account.sqlite"),args.login)
    state=TraderState(folder/"state.json",args.login)
    configure_recovery(broker,state)
    learning=LiveLearning(str(folder/"learning.sqlite"))
    wake=WakeMonitor()
    memories=[] if args.reconcile_only else load_experience_bank(ROOT/"research"/"trader_replays")
    llm=None if args.reconcile_only else LLMConfig.from_env()
    prompt=SYSTEM_PROMPT+"\n"+LIVE_TRADE_MANAGEMENT_PROMPT+"\n"+ACTIVE_OPPORTUNITY_PROMPT+"\n"+LEARNING_PROMPT+\
        '\n毎回、次に再分析したい上側価格と下側価格をPythonに伝えてから眠れ。現在のmidより上・下の価格を相場構造に基づいて指定せよ。売買注文ではない。JSONのトップレベルに next_wake: {"upper_price": number, "lower_price": number, "reason": "日本語の理由"} を追加せよ。'
    config=ReplayConfig(forecast_horizon=8,max_risk_pips=100,units=10000,max_drawdown_yen=10000)
    history_file=folder/"history_start.txt"
    if not history_file.exists():
        start=datetime.now(timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)-timedelta(days=1)
        earliest=broker.journal.db.execute("SELECT MIN(created) FROM intents").fetchone()[0]
        if earliest:
            start=min(start,datetime.fromisoformat(earliest)-timedelta(days=1))
        tmp=history_file.with_suffix(".tmp")
        tmp.write_text(start.isoformat(),encoding="utf-8")
        tmp.replace(history_file)
    history_start=datetime.fromisoformat(history_file.read_text(encoding="utf-8"))
    pool=ThreadPoolExecutor(max_workers=1)
    queued=[]
    calls=0
    bounds=None
    next_wake=None
    retrying_invalid=False
    quote_paused=False
    def status(event, error=None):
        record={"event":event,"known_at":datetime.now(timezone.utc).isoformat(),
                "error":error,"model_calls":calls}
        with (folder/"runtime_events.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,ensure_ascii=False)+"\n")
        print(json.dumps(record,ensure_ascii=False),flush=True)
    try:
        if args.reconcile_only:
            if not mt5.initialize():
                raise RuntimeError("MT5 connection failed")
            pending=broker.journal.pending()
            evidence=broker.reconcile() if pending is not None else None
            funds=synchronize(broker,state,account,history_start=history_start)
            _,_,_,positions=broker.snapshot()
            print(json.dumps({"mode":"reconcile_only","recovered_intent":pending[0] if pending else None,
                              "evidence":evidence,"pending":broker.journal.pending() is not None,
                              "positions":[p._asdict() for p in positions],"account":funds,
                              "orders_sent":0,"model_calls":0},ensure_ascii=False,indent=2,allow_nan=False),flush=True)
            return
        while args.max_calls is None or calls<args.max_calls:
            future=None
            try:
                if not mt5.initialize():
                    raise RuntimeError("MT5 connection failed")
                if broker.journal.pending() is not None:
                    broker.reconcile()
                funds=synchronize(broker,state,account,history_start=history_start)
                _,_,q,positions=broker.snapshot()
                position=positions[0] if positions else None
                if quote_paused:
                    status("quote_recovered")
                    quote_paused=False
                    wake=WakeMonitor()
                    next_wake=None
                    queued=[{"event":"quote_recovered"}]
                events=wake.observe(time.monotonic(),q.bid,q.ask,position,bounds)
                if next_wake is not None:
                    mid=(q.bid+q.ask)/2
                    if mid>=next_wake["upper_price"] or mid<=next_wake["lower_price"]:
                        events.append({"event":"ai_wake_price_reached","mid":mid,"target":next_wake})
                        next_wake=None
                events=queued+events
                queued=[]
                if events:
                    next_wake=None
                    candles=load_mt5_m15_candles()
                    if not mt5.initialize():
                        raise RuntimeError("MT5 reconnect failed")
                    funds=synchronize(broker,state,account,history_start=history_start)
                    _,_,q,positions=broker.snapshot()
                    position=positions[0] if positions else None
                    now=datetime.now(timezone.utc)
                    m1,forming_m15=load_market_observations(broker,now=now)
                    packet=build_live_packet(candles,now=now,bid=q.bid,ask=q.ask,
                        position=state.observed_position(position,now.isoformat()) if position else None,
                        account=funds,memories=memories,recent_thoughts=state.data["recent"],notifications=events,recent_m1=m1[-30:])
                    packet.update(current_bid=float(q.bid),current_ask=float(q.ask),forming_m15=forming_m15,
                        live_candle_note="M1 and forming M15 are broker BID bars; recorded spread is not historical ASK OHLC.")
                    context=packet["context"]
                    learning.mature(state,m1,now=now,offset=broker.offset,config=config)
                    previous=state.data["recent"][-1].get("known_at") if state.data["recent"] else None
                    packet.update(learning.packet(context,now,previous))
                    packet=model_evidence_packet(packet)
                    bounds=(context["range_low_96"],context["range_high_96"])
                    wake.called(time.monotonic())
                    future=pool.submit(generate_json_with_usage,prompt,json.dumps(packet,ensure_ascii=False,allow_nan=False),llm)
                    calls+=1
                    while not future.done():
                        _,_,live_quote,live_positions=broker.snapshot()
                        live_position=live_positions[0] if live_positions else None
                        for event in wake.observe(time.monotonic(),live_quote.bid,live_quote.ask,live_position,bounds):
                            event["observed_at"]=datetime.now(timezone.utc).isoformat()
                            queued.append(event)
                        time.sleep(5)
                    result=None
                    try:
                        result=future.result()
                        decision=validate_decision(result.payload,position,config)
                    except ValueError as exc:
                        # Invalid JSON/decision is not a trading signal. Never send an order.
                        payload=result.payload if result is not None else None
                        record={"event":"invalid_model_decision","error":str(exc),
                                "payload":payload,"wake_events":events,"orders_sent":0,
                                "usage":result.usage if result is not None else {},
                                "model_calls":calls}
                        with (folder/"decision_errors.jsonl").open("a",encoding="utf-8") as f:
                            f.write(json.dumps(record,ensure_ascii=False,default=str)+"\n")
                        print(json.dumps(record,ensure_ascii=False,indent=2,default=str),flush=True)
                        if args.once:
                            break
                        # Refresh market/position before retrying, rather than repairing a stale order.
                        if not retrying_invalid:
                            queued.append({"event":"invalid_decision_retry","error":str(exc),
                                           "instruction":"Return valid JSON matching the required schema. BUY/SELL require top-level thesis, invalidation, extension_condition and risk_pips. Each explanation must be nonempty and at most 600 characters."})
                            retrying_invalid=True
                        else:
                            retrying_invalid=False
                        time.sleep(5)
                        continue
                    retrying_invalid=False
                    decision.update(known_at=packet["known_at"],origin_mid=packet["current_mid"],
                                    learning_update=result.payload.get("learning_update",""))
                    execution=None
                    if args.execute_demo:
                        funds=synchronize(broker,state,account,history_start=history_start)
                        execution=run_cycle(broker,state,account,result.payload,config,
                            position.ticket if position else None,packet)
                        funds=synchronize(broker,state,account,history_start=history_start)
                        learning.remember(state.data["recent"])
                        decision=execution.get("decision",decision)
                        if execution.get("refresh_required"):
                            queued.append({"event":"position_changed_during_decision"})
                    next_wake=parse_next_wake(result.payload,packet["current_mid"])
                    decision["next_wake"]=next_wake
                    if next_wake is None:
                        status("invalid_next_wake","Missing or invalid wake prices; existing wake rules remain active")
                    record={"decision":decision,"wake_events":events,"account":funds,"execution":execution,"orders_sent":int(bool(execution and execution.get("execution"))),"usage":result.usage}
                    with (folder/("execution.jsonl" if args.execute_demo else "preview.jsonl")).open("a",encoding="utf-8") as f:
                        f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                    print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
                    if args.once:
                        break
                time.sleep(5)
            except RuntimeError as exc:
                if str(exc) != "Stale or invalid quote":
                    raise
                # Never execute a decision made across a quote outage.
                if future is not None:
                    future.cancel()
                    try:
                        future.result()
                    except Exception:
                        pass
                if not quote_paused:
                    status("quote_paused", str(exc))
                quote_paused=True
                next_wake=None
                queued=[]
                if args.once:
                    break
                time.sleep(5)
    finally:
        pool.shutdown(wait=True)
        mt5.shutdown()
        learning.close()
        account.close()
        broker.journal.close()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        lock.close()

if __name__=="__main__":
    main()
