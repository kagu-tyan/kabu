"""Summarize saved trader replay runs across files.

This does not run new LLM calls. It reads research/trader_replays JSON files and
reports raw and target-unit scaled performance for research review.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _number(value, default=0.0):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _model_name(record):
    settings = record.get("model_settings") or {}
    requested = settings.get("requested_model")
    used = sorted({u.get("model") for u in record.get("llm_usage", []) if u.get("model")})
    return used[0] if len(used) == 1 else requested or "unknown"


def _token_usage(record):
    usage = record.get("llm_usage", [])
    prompt = sum(_number((u.get("usage") or {}).get("prompt_tokens")) for u in usage)
    completion = sum(_number((u.get("usage") or {}).get("completion_tokens")) for u in usage)
    total = sum(_number((u.get("usage") or {}).get("total_tokens")) for u in usage)
    return {"llm_calls": len(usage), "prompt_tokens": int(prompt),
            "completion_tokens": int(completion), "total_tokens": int(total or prompt + completion)}


def _trade_rows(record, path, scale):
    rows = []
    for trade in record.get("trades", []):
        pnl = _number(trade.get("pnl_yen"))
        exit_bar = trade.get("exit_bar") or trade.get("entry_bar")
        month = exit_bar[:7] if isinstance(exit_bar, str) and len(exit_bar) >= 7 else "unknown"
        rows.append({
            "file": path.name,
            "month": month,
            "side": "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else "UNKNOWN",
            "entry_bar": trade.get("entry_bar"),
            "exit_bar": trade.get("exit_bar"),
            "exit_reason": trade.get("exit_reason"),
            "pnl_yen": pnl,
            "scaled_pnl_yen": pnl * scale,
        })
    return rows


def summarize_file(path: Path, *, scale: float, base_units: int = 1000) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    units = (record.get("config") or {}).get("units")
    # Legacy fallback is the caller-provided base-unit conversion.
    if isinstance(units, (int, float)) and not isinstance(units, bool) and units > 0:
        scale = scale * base_units / units
    metrics = record.get("metrics") or {}
    forecast = (record.get("forecast_comparison") or {}).get("overall") or {}
    trades = _trade_rows(record, path, scale)
    wins = sum(row["pnl_yen"] > 0 for row in trades)
    months = {}
    for row in trades:
        months[row["month"]] = months.get(row["month"], 0.0) + row["scaled_pnl_yen"]
    token_usage = _token_usage(record)
    return {
        "file": path.name,
        "units": units,
        "applied_scale": scale,
        "model": _model_name(record),
        "mode": record.get("mode"),
        "data_role": record.get("data_role"),
        "start_index": record.get("partition_start_index"),
        "source": record.get("source"),
        "trades": int(_number(metrics.get("trades"), len(trades))),
        "wins": wins,
        "win_rate": round(wins / len(trades), 6) if trades else None,
        "pnl_yen": _number(metrics.get("pnl_yen")),
        "scaled_pnl_yen": _number(metrics.get("pnl_yen")) * scale,
        "max_close_drawdown_yen": _number(metrics.get("max_close_drawdown_yen")) * scale,
        "scored_forecasts": int(_number(metrics.get("scored_forecasts"))),
        "model_brier": forecast.get("model_brier"),
        "model_mae_pips": forecast.get("model_mae_pips"),
        "historical_brier": (forecast.get("historical") or {}).get("mean_brier"),
        "historical_mae_pips": (forecast.get("historical") or {}).get("mean_absolute_error_pips"),
        "months": months,
        **token_usage,
    }


def aggregate(rows):
    months = {}
    for row in rows:
        for month, pnl in row["months"].items():
            months[month] = months.get(month, 0.0) + pnl
    return {
        "runs": len(rows),
        "trades": sum(row["trades"] for row in rows),
        "scaled_pnl_yen": sum(row["scaled_pnl_yen"] for row in rows),
        "worst_run_drawdown_yen": min((row["max_close_drawdown_yen"] for row in rows), default=0.0),
        "positive_runs": sum(row["scaled_pnl_yen"] > 0 for row in rows),
        "months": months,
        "positive_month_rate": (sum(v > 0 for v in months.values()) / len(months)) if months else None,
        "worst_month_pnl_yen": min(months.values()) if months else None,
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
        "total_tokens": sum(row["total_tokens"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--target-units", type=int, default=10000)
    parser.add_argument("--base-units", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "reports")
    args = parser.parse_args()
    if args.base_units <= 0 or args.target_units <= 0:
        parser.error("Units must be positive")
    scale = args.target_units / args.base_units
    paths = sorted(args.input_dir.glob("*.json"))
    rows = []
    for path in paths:
        try:
            rows.append(summarize_file(path, scale=scale, base_units=args.base_units))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    result = {"scale": {"base_units": args.base_units, "target_units": args.target_units},
              "aggregate": aggregate(rows), "runs": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"trader_replay_summary_{stamp}.json"
    csv_path = args.output_dir / f"trader_replay_summary_{stamp}.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [k for k in rows[0].keys() if k != "months"] if rows else ["file"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    raise SystemExit(main())
