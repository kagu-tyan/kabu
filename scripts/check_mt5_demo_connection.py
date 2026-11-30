"""Read-only MT5 demo preflight. Never submits orders."""
import argparse
import json
import time
import MetaTrader5 as mt5

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="AUDJPY")
    p.add_argument("--units", type=int, default=10000)
    p.add_argument("--server-utc-offset-hours", type=int, choices=range(-12, 15), default=0)
    a = p.parse_args()
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        account = mt5.account_info()
        terminal = mt5.terminal_info()
        if account is None or terminal is None:
            raise RuntimeError("Account or terminal unavailable")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO or account.server != "OANDA-Japan MT5 Demo":
            raise RuntimeError("Only OANDA Japan MT5 demo is permitted")
        if not mt5.symbol_select(a.symbol, True):
            raise RuntimeError("Symbol unavailable")
        info = mt5.symbol_info(a.symbol)
        tick = mt5.symbol_info_tick(a.symbol)
        positions = mt5.positions_get()
        orders = mt5.orders_get()
        if any(x is None for x in (info, tick, positions, orders)):
            raise RuntimeError("Incomplete broker snapshot")
        lots = a.units / info.trade_contract_size
        volume_ok = (info.volume_min <= lots <= info.volume_max and
                     abs(lots / info.volume_step - round(lots / info.volume_step)) < 1e-7)
        age = time.time() - (tick.time_msc / 1000 - a.server_utc_offset_hours * 3600)
        spread = (tick.ask - tick.bid) / 0.01
        checks = dict(connected=bool(terminal.connected),
                      account_trade=bool(account.trade_allowed and account.trade_expert),
                      terminal_trade=bool(terminal.trade_allowed and not terminal.tradeapi_disabled),
                      fresh_quote=bool(-5 <= age <= 60 and 0 < tick.bid <= tick.ask),
                      spread_ok=bool(0 <= spread <= 3),
                      volume_ok=volume_ok,
                      symbol_full_trade=info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL,
                      empty_account=not positions and not orders)
        print(json.dumps(dict(server=account.server, balance=account.balance,
              currency=account.currency, symbol=a.symbol, lots=lots,
              bid=tick.bid, ask=tick.ask, quote_age_seconds=age,
              server_utc_offset_hours=a.server_utc_offset_hours,
              spread_pips=spread, stop_level_points=info.trade_stops_level,
              freeze_level_points=info.trade_freeze_level,
              filling_mode=info.filling_mode, checks=checks,
              ready=all(checks.values()), orders_sent=0), indent=2))
        return 0 if all(checks.values()) else 1
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    raise SystemExit(main())
