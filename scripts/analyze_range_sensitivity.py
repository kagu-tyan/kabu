from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze sensitivity around a range-reversion sweep candidate.")
    parser.add_argument("--sweep", default="data/processed/AUDJPY/reports/range_reversion_sweep.csv")
    parser.add_argument("--adx", type=float, default=22)
    parser.add_argument("--bb", type=float, default=0.15)
    parser.add_argument("--rsi", type=float, default=38)
    parser.add_argument("--spread", type=float, default=1.0)
    parser.add_argument("--adx-delta", type=float, default=2)
    parser.add_argument("--bb-delta", type=float, default=0.03)
    parser.add_argument("--rsi-delta", type=float, default=3)
    parser.add_argument("--spread-delta", type=float, default=0.2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sweep_path = Path(args.sweep)
    sweep = pd.read_csv(sweep_path)
    neighborhood = sweep[
        (sweep["adx_max"].between(args.adx - args.adx_delta, args.adx + args.adx_delta))
        & (sweep["bb_edge"].between(args.bb - args.bb_delta, args.bb + args.bb_delta))
        & (sweep["rsi_edge"].between(args.rsi - args.rsi_delta, args.rsi + args.rsi_delta))
        & (sweep["spread_max"].between(args.spread - args.spread_delta, args.spread + args.spread_delta))
    ].copy()
    if neighborhood.empty:
        raise SystemExit("No candidates found in sensitivity neighborhood.")

    positive = neighborhood[neighborhood["total_pnl"] > 0]
    robust = neighborhood[(neighborhood["total_pnl"] > 0) & (neighborhood["pass_windows"] >= 2)]
    summary = {
        "sweep": str(sweep_path),
        "center": {"adx": args.adx, "bb": args.bb, "rsi": args.rsi, "spread": args.spread},
        "candidate_count": int(len(neighborhood)),
        "positive_count": int(len(positive)),
        "positive_rate_pct": float(len(positive) / len(neighborhood) * 100),
        "robust_count": int(len(robust)),
        "robust_rate_pct": float(len(robust) / len(neighborhood) * 100),
        "total_pnl_min": float(neighborhood["total_pnl"].min()),
        "total_pnl_median": float(neighborhood["total_pnl"].median()),
        "total_pnl_max": float(neighborhood["total_pnl"].max()),
        "worst_drawdown_min": float(neighborhood["worst_drawdown"].min()),
        "worst_drawdown_median": float(neighborhood["worst_drawdown"].median()),
        "worst_drawdown_max": float(neighborhood["worst_drawdown"].max()),
    }
    top = neighborhood.sort_values(
        ["pass_windows", "active_windows", "total_pnl", "worst_drawdown"],
        ascending=[False, False, False, False],
    ).head(20)

    output_json = sweep_path.with_name("range_reversion_sensitivity.json")
    output_csv = sweep_path.with_name("range_reversion_sensitivity_top.csv")
    output_json.write_text(
        json.dumps({"summary": summary, "top": top.to_dict(orient="records")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    top.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("")
    print(top.to_string(index=False))
    print(f"Saved JSON: {output_json}")
    print(f"Saved CSV: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
