"""Read-only AI decision preview using the existing live context builder."""
import sys
from pathlib import Path
import json
import MetaTrader5 as mt5
from run_live_paper_monitor import _run_llm_trader_signal
from argparse import Namespace

def main():
    if not mt5.initialize():
        raise RuntimeError("MT5 connection failed")
    try:
        a=mt5.account_info()
        if not a or a.trade_mode!=mt5.ACCOUNT_TRADE_MODE_DEMO or a.server!="OANDA-Japan MT5 Demo":
            raise RuntimeError("OANDA demo required")
        positions=mt5.positions_get()
        if positions is None or positions:
            raise RuntimeError("Preview supports flat accounts only")
    finally:
        mt5.shutdown()
    args=Namespace(live_source="mt5",mt5_symbol="AUDJPY",mt5_bars=1200,
        max_source_age_minutes=15,units=10000,initial_cash=100000,
        max_drawdown_yen=10000,max_risk_pips=100)
    result=_run_llm_trader_signal(args)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("Preview only. Orders sent: 0")
if __name__=="__main__":
    main()
