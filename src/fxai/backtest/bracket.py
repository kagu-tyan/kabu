from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from fxai.config import Instrument


@dataclass(frozen=True)
class BracketTrade:
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    units: int
    pnl: float
    exit_reason: str
    bars_held: int

    def to_dict(self) -> dict:
        return asdict(self)


def run_bracket_backtest(
    candles: pd.DataFrame,
    predictions: pd.DataFrame,
    instrument: Instrument,
    *,
    initial_cash: float = 100_000.0,
    units: int = 1_000,
    max_hold_bars: int = 4,
    default_risk_pips: float = 8.0,
    default_reward_pips: float = 12.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data = candles.copy().sort_values("timestamp").reset_index(drop=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    preds = predictions.copy()
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    pred_by_time = {row.timestamp: row for row in preds.itertuples(index=False)}

    cash = initial_cash
    trades: list[BracketTrade] = []
    equity_points = []
    index = 1
    while index < len(data):
        previous_time = data.loc[index - 1, "timestamp"]
        pred = pred_by_time.get(previous_time)
        if pred is None or int(pred.predicted_target) == 0:
            equity_points.append({"timestamp": data.loc[index, "timestamp"], "equity": cash})
            index += 1
            continue

        side = int(pred.predicted_target)
        risk_pips = float(getattr(pred, "risk_pips", default_risk_pips))
        reward_pips = float(getattr(pred, "reward_pips", default_reward_pips))
        hold_bars = int(getattr(pred, "max_hold_bars", max_hold_bars))
        entry_row = data.loc[index]
        entry_price = float(entry_row["open_ask"] if side == 1 else entry_row["open_bid"])
        stop_price = entry_price - risk_pips * instrument.pip_size if side == 1 else entry_price + risk_pips * instrument.pip_size
        take_price = entry_price + reward_pips * instrument.pip_size if side == 1 else entry_price - reward_pips * instrument.pip_size

        exit_index, exit_price, exit_reason = _find_exit(
            data,
            start_index=index,
            side=side,
            stop_price=stop_price,
            take_price=take_price,
            max_hold_bars=hold_bars,
        )
        pnl = (exit_price - entry_price) * units if side == 1 else (entry_price - exit_price) * units
        cash += pnl
        trades.append(
            BracketTrade(
                entry_time=entry_row["timestamp"].isoformat(),
                exit_time=data.loc[exit_index, "timestamp"].isoformat(),
                side="BUY" if side == 1 else "SELL",
                entry_price=entry_price,
                exit_price=exit_price,
                units=units,
                pnl=pnl,
                exit_reason=exit_reason,
                bars_held=exit_index - index + 1,
            )
        )
        equity_points.append({"timestamp": data.loc[exit_index, "timestamp"], "equity": cash})
        index = exit_index + 1

    equity = pd.DataFrame(equity_points)
    trades_df = pd.DataFrame([trade.to_dict() for trade in trades])
    metrics = _metrics(initial_cash, cash, equity, trades_df)
    return trades_df, equity, metrics


def _find_exit(
    data: pd.DataFrame,
    *,
    start_index: int,
    side: int,
    stop_price: float,
    take_price: float,
    max_hold_bars: int,
) -> tuple[int, float, str]:
    end_index = min(len(data) - 1, start_index + max_hold_bars - 1)
    for index in range(start_index, end_index + 1):
        row = data.loc[index]
        if side == 1:
            if float(row["low_bid"]) <= stop_price:
                return index, stop_price, "stop_loss"
            if float(row["high_bid"]) >= take_price:
                return index, take_price, "take_profit"
        else:
            if float(row["high_ask"]) >= stop_price:
                return index, stop_price, "stop_loss"
            if float(row["low_ask"]) <= take_price:
                return index, take_price, "take_profit"

    row = data.loc[end_index]
    exit_price = float(row["close_bid"] if side == 1 else row["close_ask"])
    return end_index, exit_price, "time_exit"


def _metrics(initial_cash: float, ending_cash: float, equity: pd.DataFrame, trades: pd.DataFrame) -> dict:
    wins = trades[trades["pnl"] > 0] if not trades.empty else pd.DataFrame()
    losses = trades[trades["pnl"] < 0] if not trades.empty else pd.DataFrame()
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(losses["pnl"].sum()) if not losses.empty else 0.0
    max_drawdown = 0.0
    if not equity.empty:
        max_drawdown = float((equity["equity"] - equity["equity"].cummax()).min())
    return {
        "initial_cash": float(initial_cash),
        "ending_equity": float(ending_cash),
        "total_pnl": float(ending_cash - initial_cash),
        "return_pct": float((ending_cash - initial_cash) / initial_cash * 100),
        "trade_count": int(len(trades)),
        "win_rate": float(len(wins) / len(trades) * 100) if len(trades) else 0.0,
        "profit_factor": gross_profit / abs(gross_loss) if gross_loss < 0 else None,
        "max_drawdown": max_drawdown,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
