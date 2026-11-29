"""Run a paper-trading style replay preset.

This is still simulated research. It never sends broker orders.
Defaults target AUD/JPY selection data, latest available window, 10k units and
the current trader learning stack.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPLAY_DIR = ROOT / "research" / "trader_replays"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path,
                        default=ROOT / "data" / "processed" / "AUDJPY" / "research_partitions" / "manifest.json")
    parser.add_argument("--data-role", choices=("research", "selection"), default="selection")
    parser.add_argument("--bars", type=int, default=120)
    parser.add_argument("--minute-monitor", action="store_true", help="Enable cached M1 execution and two-minute AI wake monitoring.")
    parser.add_argument("--max-api-calls", type=int, default=16)
    parser.add_argument("--max-reflection-calls", type=int, default=2)
    parser.add_argument("--start-index", type=int, default=None,
                        help="Optional fixed start index. Defaults to latest window.")
    parser.add_argument("--units", type=int, default=10000)
    parser.add_argument("--initial-cash", type=float, default=100000.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10000.0)
    parser.add_argument("--max-risk-pips", type=float, default=None,
                        help="Optional per-trade cap; omit to let the AI choose within account drawdown limits.")
    parser.add_argument("--model", default=None, help="Optional OPENAI_MODEL override, e.g. gpt-6-luna.")
    parser.add_argument("--fast", action="store_true",
                        help="Faster experience farming: shorter window, fewer calls, no reflection.")
    parser.add_argument("--winning-only", action="store_true",
                        help="Only allow entries backed by nearby winning memories.")
    parser.add_argument("--no-winning-only", action="store_true",
                        help="Deprecated no-op; entries are unrestricted by default.")
    parser.add_argument("--evidence-probe", action="store_true",
                        help="Allow research-only conversion of model WAIT decisions into evidence-probe trades.")
    parser.add_argument("--no-evidence-probe", action="store_true",
                        help="Deprecated no-op; evidence probes are disabled by default.")
    parser.add_argument("--no-card", action="store_true", help="Do not create the latest paper-trader card after replay.")
    parser.add_argument("--no-readiness", action="store_true", help="Do not refresh the live-readiness gate after replay.")
    args = parser.parse_args()
    if args.fast:
        if args.bars == 120:
            args.bars = 48
        if args.max_api_calls == 16:
            args.max_api_calls = 8
        if args.max_reflection_calls == 2:
            args.max_reflection_calls = 0
        if args.model is None:
            args.model = "gpt-6-luna"
    before = _latest_replay()
    command = [
        sys.executable, str(ROOT / "scripts" / "run_trader_replay.py"),
        "--split-manifest", str(args.split_manifest),
        "--data-role", args.data_role,
        "--bars", str(args.bars),
        "--max-api-calls", str(args.max_api_calls),
        "--use-llm",
        "--forecast-horizon", "8",
        "--active-opportunity",
        "--wait-learning",
        "--post-exit-learning",
        "--max-reflection-calls", str(args.max_reflection_calls),
        "--units", str(args.units),
        "--initial-cash", str(args.initial_cash),
        "--max-drawdown-yen", str(args.max_drawdown_yen),
        "--max-risk-pips", str(args.max_risk_pips if args.max_risk_pips is not None else args.max_drawdown_yen / (0.01 * args.units)),
    ]
    if args.minute_monitor:
        command.append("--minute-monitor")
    if args.start_index is None:
        command.append("--latest")
    else:
        command.extend(["--start-index", str(args.start_index)])
    if args.winning_only and not args.no_winning_only:
        command.append("--winning-playbook-only")
    if args.evidence_probe and not args.no_evidence_probe:
        command.append("--evidence-probe-trading")
    env = None
    if args.model:
        env = os.environ.copy()
        env["OPENAI_MODEL"] = args.model
    status = subprocess.call(command, cwd=ROOT, env=env)
    if status != 0 or args.no_card:
        return status
    after = _latest_replay()
    if after is None or after == before:
        print("Replay finished, but no new replay JSON was found; paper card skipped.", flush=True)
        return status
    card_command = [sys.executable, str(ROOT / "scripts" / "make_paper_trader_card.py"), "--input", str(after)]
    card_status = subprocess.call(card_command, cwd=ROOT)
    if not args.no_readiness:
        readiness_command = [sys.executable, str(ROOT / "scripts" / "check_live_readiness.py")]
        subprocess.call(readiness_command, cwd=ROOT)
    return card_status


def _latest_replay() -> Path | None:
    if not REPLAY_DIR.exists():
        return None
    files = sorted(REPLAY_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


if __name__ == "__main__":
    raise SystemExit(main())
