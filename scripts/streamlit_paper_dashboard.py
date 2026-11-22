from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = PROJECT_ROOT / "research" / "paper_trades"


def main() -> None:
    st.set_page_config(page_title="kabu Paper Trade Dashboard", layout="wide")
    st.title("kabu Paper Trade Dashboard")
    reports = sorted(PAPER_DIR.glob("*_report.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not reports:
        st.warning("No paper trade reports found. Run scripts/run_research_paper_trade.py first.")
        return

    selected = st.sidebar.selectbox("Report", reports, format_func=lambda path: path.name)
    report = json.loads(Path(selected).read_text(encoding="utf-8"))
    metrics = report.get("metrics", {})
    stem = Path(selected).name.replace("_report.json", "")
    trades_path = PAPER_DIR / f"{stem}_trades.csv"
    equity_path = PAPER_DIR / f"{stem}_equity.csv"
    signals_path = PAPER_DIR / f"{stem}_signals.csv"

    st.subheader(report.get("strategy_name", report.get("strategy_id", "Unknown strategy")))
    st.caption(report.get("hypothesis", ""))
    cols = st.columns(5)
    cols[0].metric("Total PnL", f"{metrics.get('total_pnl', 0):,.0f} JPY")
    cols[1].metric("Return", f"{metrics.get('return_pct', 0):.2f}%")
    cols[2].metric("Max DD", f"{metrics.get('max_drawdown', 0):,.0f} JPY")
    cols[3].metric("Trades", f"{metrics.get('trade_count', 0):,}")
    cols[4].metric("Win Rate", f"{metrics.get('win_rate', 0):.1f}%")

    st.json(
        {
            "instrument": report.get("instrument"),
            "units": report.get("units"),
            "slippage_pips": report.get("slippage_pips"),
            "dataset": report.get("dataset"),
            "candles": report.get("candles"),
        }
    )

    if equity_path.exists():
        equity = pd.read_csv(equity_path)
        if not equity.empty and "timestamp" in equity.columns and "equity" in equity.columns:
            equity["timestamp"] = pd.to_datetime(equity["timestamp"], utc=True)
            st.subheader("Equity Curve")
            st.line_chart(equity.set_index("timestamp")["equity"])

    if trades_path.exists():
        trades = pd.read_csv(trades_path)
        st.subheader("Trades")
        st.dataframe(trades, use_container_width=True)

    if signals_path.exists():
        signals = pd.read_csv(signals_path)
        st.subheader("Recent Signals")
        st.dataframe(signals.tail(100), use_container_width=True)


if __name__ == "__main__":
    main()
