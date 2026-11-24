from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from fxai.config import Instrument


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    units: int = 1_000
    slippage_pips: float = 0.0


@dataclass(frozen=True)
class Trade:
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    units: int
    pnl: float
    bars_held: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict


def run_backtest(
    candles: pd.DataFrame,
    signals: pd.Series,
    instrument: Instrument,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    config = config or BacktestConfig()
    if config.initial_cash <= 0 or config.units <= 0 or config.slippage_pips < 0:
        raise ValueError("Invalid backtest cash, units or slippage")
    if len(signals) != len(candles):
        raise ValueError("Signals must align positionally with candles")
    data = candles.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data["signal"] = signals.to_numpy()
    if data["timestamp"].isna().any() or data["timestamp"].duplicated().any():
        raise ValueError("Invalid or duplicate candle timestamps")
    data = data.sort_values("timestamp").reset_index(drop=True)
    data["signal"] = data["signal"].fillna(0).astype(int).clip(-1, 1)

    required_columns = {"open_bid", "open_ask", "close_bid", "close_ask"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Missing required candle columns: {sorted(missing)}")

    prices = data[list(required_columns)].astype(float)
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Invalid executable prices")
    if (prices["open_ask"] < prices["open_bid"]).any() or (prices["close_ask"] < prices["close_bid"]).any():
        raise ValueError("Crossed executable prices")
    cash = config.initial_cash
    position = 0
    entry_price = 0.0
    entry_time = None
    entry_index = None
    trades: list[Trade] = []
    equity_points = []
    slippage = config.slippage_pips * instrument.pip_size

    # Shift once so each signal is executed on the next completed bar.
    executable_signals = data["signal"].shift(1).fillna(0).astype(int)

    for index, row in data.iterrows():
        target = int(executable_signals.iloc[index])
        timestamp = row["timestamp"]

        if target != position:
            if position != 0:
                exit_price = _exit_price(row, position, slippage)
                pnl = _pnl(position, entry_price, exit_price, config.units)
                cash += pnl
                trades.append(
                    Trade(
                        entry_time=entry_time.isoformat(),
                        exit_time=timestamp.isoformat(),
                        side="BUY" if position == 1 else "SELL",
                        entry_price=entry_price,
                        exit_price=exit_price,
                        units=config.units,
                        pnl=pnl,
                        bars_held=index - entry_index,
                    )
                )

            position = target
            if position != 0:
                entry_price = _entry_price(row, position, slippage)
                entry_time = timestamp
                entry_index = index
            else:
                entry_price = 0.0
                entry_time = None
                entry_index = None

        mark_price = _mark_price(row, position, slippage) if position != 0 else 0.0
        unrealized = _pnl(position, entry_price, mark_price, config.units) if position != 0 else 0.0
        equity_points.append(
            {
                "timestamp": timestamp,
                "cash": cash,
                "unrealized_pnl": unrealized,
                "equity": cash + unrealized,
                "position": position,
            }
        )

    if position != 0 and not data.empty:
        row = data.iloc[-1]
        timestamp = row["timestamp"]
        exit_price = _final_exit_price(row, position, slippage)
        pnl = _pnl(position, entry_price, exit_price, config.units)
        cash += pnl
        trades.append(
            Trade(
                entry_time=entry_time.isoformat(),
                exit_time=timestamp.isoformat(),
                side="BUY" if position == 1 else "SELL",
                entry_price=entry_price,
                exit_price=exit_price,
                units=config.units,
                pnl=pnl,
                bars_held=len(data) - 1 - entry_index,
            )
        )
        equity_points[-1]["cash"] = cash
        equity_points[-1]["unrealized_pnl"] = 0.0
        equity_points[-1]["equity"] = cash
        equity_points[-1]["position"] = 0

    equity_curve = pd.DataFrame(equity_points)
    trades_df = pd.DataFrame([trade.to_dict() for trade in trades])
    return BacktestResult(
        equity_curve=equity_curve,
        trades=trades_df,
        metrics=_build_metrics(config.initial_cash, equity_curve, trades_df),
    )


def _entry_price(row: pd.Series, position: int, slippage: float) -> float:
    return float(row["open_ask"] + slippage) if position == 1 else float(row["open_bid"] - slippage)


def _exit_price(row: pd.Series, position: int, slippage: float) -> float:
    return float(row["open_bid"] - slippage) if position == 1 else float(row["open_ask"] + slippage)


def _final_exit_price(row: pd.Series, position: int, slippage: float) -> float:
    return float(row["close_bid"] - slippage) if position == 1 else float(row["close_ask"] + slippage)


def _mark_price(row: pd.Series, position: int, slippage: float) -> float:
    return _final_exit_price(row, position, slippage)


def _pnl(position: int, entry_price: float, exit_price: float, units: int) -> float:
    if position == 1:
        return (exit_price - entry_price) * units
    if position == -1:
        return (entry_price - exit_price) * units
    return 0.0


def _build_metrics(initial_cash: float, equity_curve: pd.DataFrame, trades: pd.DataFrame) -> dict:
    ending_equity = float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty else initial_cash
    total_pnl = ending_equity - initial_cash
    wins = trades[trades["pnl"] > 0] if not trades.empty else pd.DataFrame()
    losses = trades[trades["pnl"] < 0] if not trades.empty else pd.DataFrame()
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(losses["pnl"].sum()) if not losses.empty else 0.0
    profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else None

    if equity_curve.empty:
        max_drawdown = 0.0
    else:
        peak = equity_curve["equity"].cummax().clip(lower=initial_cash)
        max_drawdown = float((equity_curve["equity"] - peak).min())

    return {
        "initial_cash": float(initial_cash),
        "ending_equity": ending_equity,
        "total_pnl": float(total_pnl),
        "return_pct": float(total_pnl / initial_cash * 100),
        "trade_count": int(len(trades)),
        "win_rate": float(len(wins) / len(trades) * 100) if len(trades) else 0.0,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "average_profit": float(wins["pnl"].mean()) if not wins.empty else 0.0,
        "average_loss": float(losses["pnl"].mean()) if not losses.empty else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
