"""Run the predeclared research-only market study without API calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.market_study import study
from fxai.research.partitions import load_partition_manifest, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", required=True, type=Path)
    args = parser.parse_args()
    source = load_partition_manifest(args.split_manifest)["research_candles"]
    result = study(pd.read_parquet(source))
    result.update(data_role="research", research_candles_sha256=file_sha256(source), source=str(source))
    out = ROOT / "research" / "market_studies"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with dest.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print("Research-only; no API calls. Down frequency difference in percentage points.")
    for row in result["results"]:
        print(f"{row['hypothesis']} | horizon={row['horizon_bars']} | {row['evidence']['status']}")
        for name, period in row["periods"].items():
            m = period["matched"]
            delta = f"down_delta={100*m['difference']['down']:+.1f}pp return_delta={m['difference']['return_pips']:+.2f}pips" if m else "no matched comparison"
            all_p = row["all_anchor_sensitivity"][name]
            print(f"  {name}: events={period['event']['n']} matched={period['matched_event_n']} controls={period['matched_control_n']} months={len(period['monthly'])} {delta} [{period['support']}]")
            if m:
                d = period["matched_event_distribution"]["distribution"]
                print(f"    down={100*m['event']['down']:.1f}% up={100*m['event']['up']:.1f}% flat={100*m['event']['flat']:.1f}% return_p10/50/90={d['return_pips']['0.1']:.1f}/{d['return_pips']['0.5']:.1f}/{d['return_pips']['0.9']:.1f} adverse_up_p90={d['up_excursion_pips']['0.9']:.1f}pips")
            sm = all_p["matched"]
            if sm:
                print(f"    overlapping sensitivity: matched={all_p['matched_event_n']} down_delta={100*sm['difference']['down']:+.1f}pp return_delta={sm['difference']['return_pips']:+.2f}pips")
        if row["evidence"]["reasons"]:
            print("  not promoted: " + ", ".join(row["evidence"]["reasons"]))
    print(f"Saved: {dest}")


if __name__ == "__main__":
    main()
