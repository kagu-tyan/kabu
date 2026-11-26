"""Summarize winning playbooks and loss-dominant contexts from replay memory."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxai.research.trader_experience_bank import KEYS, classify_outcome, load_experience_bank


def _side(memory: dict) -> str:
    outcome = memory.get("outcome") or {}
    if outcome.get("type") == "executed_trade":
        return str(outcome.get("side") or memory.get("action") or "UNKNOWN")
    if outcome.get("type") == "wait_shadow":
        buy = outcome.get("buy_pnl_pips")
        sell = outcome.get("sell_pnl_pips")
        if isinstance(buy, (int, float)) and isinstance(sell, (int, float)):
            return "BUY" if buy > sell else "SELL"
    return str(memory.get("action") or "UNKNOWN")


def _pips(memory: dict) -> float | None:
    outcome = memory.get("outcome") or {}
    if outcome.get("type") == "executed_trade":
        value = outcome.get("actual_exit_pips")
        return float(value) if isinstance(value, (int, float)) else None
    if outcome.get("type") == "wait_shadow":
        side = _side(memory)
        value = outcome.get("buy_pnl_pips" if side == "BUY" else "sell_pnl_pips")
        return float(value) if isinstance(value, (int, float)) else None
    return None


def _context_key(memory: dict) -> tuple:
    context = memory.get("context") or {}
    return tuple(str(context.get(key, "unknown")) for key in KEYS) + (_side(memory),)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "reports")
    parser.add_argument("--min-samples", type=int, default=3)
    args = parser.parse_args()

    memories = load_experience_bank(args.input_dir)
    groups = defaultdict(list)
    for memory in memories:
        if memory.get("outcome") is None:
            continue
        groups[_context_key(memory)].append(memory)

    rows = []
    for key, items in groups.items():
        if len(items) < args.min_samples:
            continue
        pips = [value for item in items if (value := _pips(item)) is not None]
        if not pips:
            continue
        labels = [item.get("outcome_label") or classify_outcome(item.get("outcome")) for item in items]
        wins = sum(value > 0 for value in pips)
        losses = sum(value <= 0 for value in pips)
        mean_pips = sum(pips) / len(pips)
        row = {
            "market_regime": key[0],
            "market_phase": key[1],
            "regime_volatility": key[2],
            "range_location_96": key[3],
            "side": key[4],
            "samples": len(pips),
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / len(pips), 6),
            "mean_pips": round(mean_pips, 6),
            "win_executed": labels.count("win_executed"),
            "direction_ok_timing_loss": labels.count("direction_ok_timing_loss"),
            "loss_executed": labels.count("loss_executed"),
            "win_wait_buy": labels.count("win_wait_buy"),
            "win_wait_sell": labels.count("win_wait_sell"),
            "loss_wait": labels.count("loss_wait"),
        }
        if mean_pips > 0 and wins > losses:
            row["classification"] = "winning_candidate"
        elif mean_pips <= 0 and losses >= wins:
            row["classification"] = "avoid_candidate"
        else:
            row["classification"] = "mixed"
        rows.append(row)

    rows.sort(key=lambda row: (
        row["classification"] != "winning_candidate",
        -row["mean_pips"],
        -row["samples"],
    ))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "experience_patterns_latest.csv"
    json_path = args.output_dir / "experience_patterns_latest.json"
    json_path.write_text(json.dumps({"memory_count": len(memories), "patterns": rows},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(rows[0].keys()) if rows else ["classification"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "memory_count": len(memories),
        "patterns": len(rows),
        "winning_candidates": sum(row["classification"] == "winning_candidate" for row in rows),
        "avoid_candidates": sum(row["classification"] == "avoid_candidate" for row in rows),
        "top_winners": rows[:5],
        "saved_csv": str(csv_path),
        "saved_json": str(json_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
