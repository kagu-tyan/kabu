from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class QualityReport:
    rows: int
    start: str | None
    end: str | None
    duplicate_timestamps: int
    missing_values: dict[str, int]
    expected_interval: str
    gaps_over_expected_interval: int
    invalid_bid_ohlc_rows: int
    invalid_ask_ohlc_rows: int
    non_positive_price_rows: int
    negative_spread_rows: int
    spread_pips_min: float | None
    spread_pips_median: float | None
    spread_pips_mean: float | None
    spread_pips_max: float | None
    wide_spread_rows: int

    def to_dict(self) -> dict:
        return asdict(self)


def build_quality_report(
    df: pd.DataFrame,
    *,
    expected_interval: str | pd.Timedelta = "1min",
    wide_spread_pips: float = 10.0,
) -> QualityReport:
    if df.empty:
        return QualityReport(
            rows=0,
            start=None,
            end=None,
            duplicate_timestamps=0,
            missing_values={},
            expected_interval=str(pd.Timedelta(expected_interval)),
            gaps_over_expected_interval=0,
            invalid_bid_ohlc_rows=0,
            invalid_ask_ohlc_rows=0,
            non_positive_price_rows=0,
            negative_spread_rows=0,
            spread_pips_min=None,
            spread_pips_median=None,
            spread_pips_mean=None,
            spread_pips_max=None,
            wide_spread_rows=0,
        )

    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp")

    expected_delta = pd.Timedelta(expected_interval)
    gaps = data["timestamp"].diff().dropna()
    gaps_over_expected_interval = int((gaps > expected_delta).sum())

    price_columns = [
        column
        for column in data.columns
        if column.startswith(("open_", "high_", "low_", "close_"))
    ]
    non_positive = int((data[price_columns] <= 0).any(axis=1).sum()) if price_columns else 0

    spread_pips = data["spread_pips"] if "spread_pips" in data.columns else pd.Series(dtype=float)

    return QualityReport(
        rows=int(len(data)),
        start=data["timestamp"].iloc[0].isoformat(),
        end=data["timestamp"].iloc[-1].isoformat(),
        duplicate_timestamps=int(data["timestamp"].duplicated().sum()),
        missing_values={key: int(value) for key, value in data.isna().sum().items() if value},
        expected_interval=str(expected_delta),
        gaps_over_expected_interval=gaps_over_expected_interval,
        invalid_bid_ohlc_rows=_invalid_ohlc_rows(data, "bid"),
        invalid_ask_ohlc_rows=_invalid_ohlc_rows(data, "ask"),
        non_positive_price_rows=non_positive,
        negative_spread_rows=int((spread_pips < 0).sum()) if not spread_pips.empty else 0,
        spread_pips_min=_safe_stat(spread_pips, "min"),
        spread_pips_median=_safe_stat(spread_pips, "median"),
        spread_pips_mean=_safe_stat(spread_pips, "mean"),
        spread_pips_max=_safe_stat(spread_pips, "max"),
        wide_spread_rows=int((spread_pips > wide_spread_pips).sum()) if not spread_pips.empty else 0,
    )


def _invalid_ohlc_rows(df: pd.DataFrame, side: str) -> int:
    columns = [f"open_{side}", f"high_{side}", f"low_{side}", f"close_{side}"]
    if not all(column in df.columns for column in columns):
        return 0

    open_, high, low, close = (df[column] for column in columns)
    invalid = (high < low) | (open_ > high) | (open_ < low) | (close > high) | (close < low)
    return int(invalid.sum())


def _safe_stat(series: pd.Series, name: str) -> float | None:
    clean = series.dropna()
    if clean.empty:
        return None
    value = getattr(clean, name)()
    return float(value)
