from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.data.quality import build_quality_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download AUD/JPY candles from yfinance as a research fallback.")
    parser.add_argument("--period", default="60d", help="yfinance period, e.g. 30d, 60d.")
    parser.add_argument("--interval", default="15m", help="yfinance interval, e.g. 15m, 1h.")
    parser.add_argument("--synthetic-spread-pips", type=float, default=0.6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw = yf.download(
        "AUDJPY=X",
        period=args.period,
        interval=args.interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise SystemExit("yfinance returned no AUDJPY rows.")

    candles = _to_internal_candles(raw, synthetic_spread_pips=args.synthetic_spread_pips)
    report = build_quality_report(candles, expected_interval=args.interval, wide_spread_pips=10.0)

    output_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_period = args.period.replace("/", "_")
    safe_interval = args.interval.replace("/", "_")
    safe_spread = f"{args.synthetic_spread_pips:g}".replace(".", "p")
    data_path = output_dir / f"{AUDJPY.symbol}_M15_yfinance_{safe_period}_{safe_interval}_s{safe_spread}.parquet"
    report_path = output_dir / f"{AUDJPY.symbol}_M15_yfinance_{safe_period}_{safe_interval}_s{safe_spread}_quality.json"

    candles.to_parquet(data_path, index=False)
    report_path.write_text(
        json.dumps(
            {
                "instrument": AUDJPY.symbol,
                "source": "yfinance",
                "ticker": "AUDJPY=X",
                "period": args.period,
                "interval": args.interval,
                "synthetic_spread_pips": args.synthetic_spread_pips,
                "note": "Research fallback only. Bid/Ask are synthetic and not suitable for final cost validation.",
                "m15": report.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Rows: {len(candles):,}")
    print(f"Start: {candles['timestamp'].iloc[0]}")
    print(f"End: {candles['timestamp'].iloc[-1]}")
    print(f"Saved data:   {data_path}")
    print(f"Saved report: {report_path}")
    return 0


def _to_internal_candles(raw: pd.DataFrame, *, synthetic_spread_pips: float) -> pd.DataFrame:
    data = raw.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    timestamp_column = "Datetime" if "Datetime" in data.columns else "Date"
    data["timestamp"] = pd.to_datetime(data[timestamp_column], utc=True)
    data = data.rename(
        columns={
            "Open": "open_mid",
            "High": "high_mid",
            "Low": "low_mid",
            "Close": "close_mid",
            "Volume": "volume",
        }
    )
    data = data.dropna(subset=["open_mid", "high_mid", "low_mid", "close_mid"])
    data = data[data["timestamp"].dt.dayofweek < 5].copy()

    spread = synthetic_spread_pips * AUDJPY.pip_size
    half_spread = spread / 2
    for name in ("open", "high", "low", "close"):
        data[f"{name}_bid"] = data[f"{name}_mid"] - half_spread
        data[f"{name}_ask"] = data[f"{name}_mid"] + half_spread

    data["volume_bid"] = data.get("volume", 0)
    data["volume_ask"] = data.get("volume", 0)
    data["spread"] = spread
    data["spread_pips"] = synthetic_spread_pips

    columns = [
        "timestamp",
        "open_bid",
        "high_bid",
        "low_bid",
        "close_bid",
        "volume_bid",
        "open_ask",
        "high_ask",
        "low_ask",
        "close_ask",
        "volume_ask",
        "open_mid",
        "high_mid",
        "low_mid",
        "close_mid",
        "spread",
        "spread_pips",
    ]
    return data[columns].sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    raise SystemExit(main())
