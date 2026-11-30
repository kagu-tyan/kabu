"""Validate a demo market order with order_check only; never send."""
import time
import MetaTrader5 as m

def main():
    if not m.initialize():
        raise RuntimeError(m.last_error())
    try:
        a=m.account_info()
        t=m.terminal_info()
        if not a or not t or a.trade_mode!=m.ACCOUNT_TRADE_MODE_DEMO or a.server!="OANDA-Japan MT5 Demo":
            raise RuntimeError("Demo account required")
        if not (t.connected and t.trade_allowed and not t.tradeapi_disabled and a.trade_allowed and a.trade_expert):
            raise RuntimeError("Trading unavailable")
        s=m.symbol_info("AUDJPY")
        q=m.symbol_info_tick("AUDJPY")
        if not s or not q or not 0<=time.time()-q.time_msc/1000+7200<=60 or not 0<q.bid<=q.ask or q.ask-q.bid>0.03:
            raise RuntimeError("Invalid or stale quote")
        positions=m.positions_get()
        orders=m.orders_get()
        if positions is None or orders is None or positions or orders:
            raise RuntimeError("Expected empty demo account")
        volume=10000/s.trade_contract_size
        if not s.volume_min<=volume<=s.volume_max or abs(volume/s.volume_step-round(volume/s.volume_step))>1e-7:
            raise RuntimeError("Invalid volume")
        for side,price,stop in [(m.ORDER_TYPE_BUY,q.ask,q.ask-0.10),(m.ORDER_TYPE_SELL,q.bid,q.bid+0.10)]:
            request=dict(action=m.TRADE_ACTION_DEAL,symbol="AUDJPY",volume=volume,type=side,price=price,sl=round(stop,s.digits),deviation=10,type_filling=m.ORDER_FILLING_IOC,type_time=m.ORDER_TIME_GTC,magic=261201)
            result=m.order_check(request)
            print("BUY" if side==m.ORDER_TYPE_BUY else "SELL",result)
            if result is None or result.retcode!=0:
                raise RuntimeError("Order check failed")
            if result.margin>100000:
                raise RuntimeError("Margin exceeds virtual allocation")
        print("Order checks passed. Orders sent: 0")
    finally:
        m.shutdown()

if __name__=="__main__":
    main()
