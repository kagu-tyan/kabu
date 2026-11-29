"""Accumulate paper-trade experience across different market windows quickly.

Runs multiple short windows, optionally in parallel, and by default spreads them
across the whole chosen partition so the bot does not keep practicing the same
month. This never places broker orders.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxai.research.partitions import load_partition_manifest


def _window_plan(
    candles_path: Path,
    *,
    bars: int,
    runs: int,
    start_index: int | None,
    step: int | None,
    offset_bars: int,
    sample_mode: str,
    seed: int | None,
) -> list[dict]:
    stamps = pd.to_datetime(pd.read_parquet(candles_path, columns=["timestamp"])["timestamp"], utc=True)
    rows = len(stamps)
    min_start = max(1, 200)
    max_start = rows - bars
    if max_start < min_start:
        raise ValueError(f"Partition too short for bars={bars}: rows={rows}")
    if start_index is not None and step is not None:
        starts = [start_index + i * step for i in range(runs)]
    elif sample_mode == "random":
        rng = random.Random(seed)
        population = range(min_start, max_start + 1)
        if runs <= len(population):
            starts = sorted(rng.sample(list(population), runs))
        else:
            starts = sorted(rng.choice(population) for _ in range(runs))
    else:
        if runs == 1:
            starts = [max_start]
        else:
            span = max_start - min_start
            starts = [min_start + round(i * span / (runs - 1)) for i in range(runs)]
        if offset_bars:
            usable = max_start - min_start + 1
            starts = [min_start + ((start - min_start + offset_bars) % usable) for start in starts]
    plan = []
    for index, start in enumerate(starts, start=1):
        if not min_start <= start <= max_start:
            raise ValueError(f"start_index {start} outside usable range {min_start}..{max_start}")
        end = start + bars - 1
        plan.append({
            "index": index,
            "start_index": start,
            "bars": bars,
            "from": stamps.iloc[start].isoformat(),
            "to": stamps.iloc[end].isoformat(),
            "month": str(stamps.iloc[start])[:7],
        })
    return plan


def _run_one(job: dict, args: argparse.Namespace, env: dict[str, str], data_role: str) -> dict:
    print(
        f"=== Run {job['index']} role={data_role} {job['from']} -> {job['to']} "
        f"(start={job['start_index']}) ===",
        flush=True,
    )
    command = [
        sys.executable, str(ROOT / "scripts" / "run_paper_replay.py"),
        "--split-manifest", str(args.split_manifest),
        "--data-role", data_role,
        "--start-index", str(job["start_index"]),
        "--bars", str(args.bars),
        "--max-api-calls", str(args.max_api_calls),
        "--max-reflection-calls", str(args.max_reflection_calls),
        "--units", str(args.units),
        "--model", args.model,
        "--no-card",
        "--no-readiness",
    ]
    if args.minute_monitor:
        command.append("--minute-monitor")
    if args.max_risk_pips is not None:
        command.extend(["--max-risk-pips", str(args.max_risk_pips)])
    if args.winning_only and not args.no_winning_only:
        command.append("--winning-only")
    if args.evidence_probe and not args.no_evidence_probe:
        command.append("--evidence-probe")
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    output_lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        output_lines.append(line)
        print(line, end="", flush=True)
    status = process.wait()
    saved = _saved_replay_path("".join(output_lines))
    result = _summarize_run(saved) if saved is not None else {}
    if result:
        verdict = "WIN" if result["pnl_yen"] > 0 else "LOSS" if result["pnl_yen"] < 0 else "FLAT"
        print(
            f"RUN RESULT {job['index']} role={data_role} month={job['month']} "
            f"{verdict} trades={result['trades']} pnl={result['pnl_yen']:+.0f} yen "
            f"dd={result['max_close_drawdown_yen']:+.0f} yen file={saved.name}",
            flush=True,
        )
    if status != 0:
        print(f"Run {job['index']} failed with status {status}", flush=True)
    return {**job, "data_role": data_role, "status": status, **result}


def _saved_replay_path(stdout: str) -> Path | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("Saved: "):
            path = Path(line.removeprefix("Saved: ").strip())
            return path if path.exists() else None
    return None


def _summarize_run(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    metrics = record.get("metrics") or {}
    return {
        "replay_file": path.name,
        "trades": int(metrics.get("trades") or len(record.get("trades") or [])),
        "pnl_yen": float(metrics.get("pnl_yen") or 0.0),
        "max_close_drawdown_yen": float(metrics.get("max_close_drawdown_yen") or 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3, help="Parallel windows. 1 = sequential.")
    parser.add_argument("--data-role", choices=("research", "selection", "both"), default="selection")
    parser.add_argument("--bars", type=int, default=48)
    parser.add_argument("--minute-monitor", action="store_true", help="Enable cached M1 execution and two-minute AI wake monitoring.")
    parser.add_argument("--max-api-calls", type=int, default=8)
    parser.add_argument("--max-reflection-calls", type=int, default=0)
    parser.add_argument("--max-risk-pips", type=float, default=None,
                        help="Optional per-trade cap; omit to let the AI choose within account drawdown limits.")
    parser.add_argument("--start-index", type=int, default=None,
                        help="Optional manual start. If omitted, windows are spread across the partition.")
    parser.add_argument("--step", type=int, default=None,
                        help="Optional manual step. Use with --start-index. Default is auto-spread.")
    parser.add_argument("--offset-bars", type=int, default=0,
                        help="Shift auto-spread windows by this many bars to practice different market windows.")
    parser.add_argument("--sample-mode", choices=("spread", "random"), default="spread",
                        help="How to choose replay windows when --start-index is omitted.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional random seed for reproducible --sample-mode random batches.")
    parser.add_argument("--units", type=int, default=10000)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--winning-only", action="store_true",
                        help="Only allow entries backed by nearby winning memories.")
    parser.add_argument("--no-winning-only", action="store_true",
                        help="Deprecated no-op; entries are unrestricted by default.")
    parser.add_argument("--evidence-probe", action="store_true",
                        help="Allow research-only conversion of model WAIT decisions into evidence-probe trades.")
    parser.add_argument("--no-evidence-probe", action="store_true",
                        help="Deprecated no-op; evidence probes are disabled by default.")
    parser.add_argument("--split-manifest", type=Path,
                        default=ROOT / "data" / "processed" / "AUDJPY" / "research_partitions" / "manifest.json")
    parser.add_argument("--archive-results", action="store_true",
                        help="Refresh artifacts/trader_replay_archive after the batch completes.")
    parser.add_argument("--archive-output-dir", type=Path,
                        default=ROOT / "artifacts" / "trader_replay_archive")
    parser.add_argument("--analysis-output-dir", type=Path,
                        default=ROOT / "artifacts" / "trader_replay_analysis")
    parser.add_argument("--analysis-limit", type=int, default=6)
    args = parser.parse_args()
    if args.runs <= 0 or args.workers <= 0:
        parser.error("runs and workers must be positive")
    if (args.start_index is None) != (args.step is None):
        parser.error("Use both --start-index and --step together, or neither for auto-spread")
    if args.workers > args.runs:
        args.workers = args.runs

    paths = load_partition_manifest(args.split_manifest)
    roles = ("research", "selection") if args.data_role == "both" else (args.data_role,)
    jobs: list[tuple[str, dict]] = []
    for role in roles:
        role_runs = args.runs if args.data_role != "both" else max(1, args.runs // 2)
        role_seed = None if args.seed is None else args.seed + (0 if role == "research" else 1_000_000)
        plan = _window_plan(
            paths[f"{role}_candles"],
            bars=args.bars,
            runs=role_runs,
            start_index=args.start_index,
            step=args.step,
            offset_bars=args.offset_bars,
            sample_mode=args.sample_mode,
            seed=role_seed,
        )
        jobs.extend((role, job) for job in plan)

    env = os.environ.copy()
    env["OPENAI_MODEL"] = args.model
    env["PYTHONIOENCODING"] = "utf-8"
    print(json.dumps({
        "plan": {
            "runs": len(jobs),
            "workers": args.workers,
            "model": args.model,
            "bars": args.bars,
            "max_api_calls": args.max_api_calls,
            "max_risk_pips": args.max_risk_pips,
            "evidence_probe": args.evidence_probe and not args.no_evidence_probe,
            "winning_only": args.winning_only and not args.no_winning_only,
            "spread": args.start_index is None,
            "offset_bars": args.offset_bars,
            "sample_mode": args.sample_mode,
            "seed": args.seed,
            "months": sorted({job["month"] for _, job in jobs}),
            "windows": [
                {"role": role, "month": job["month"], "from": job["from"], "to": job["to"], "start_index": job["start_index"]}
                for role, job in jobs
            ],
        }
    }, ensure_ascii=False, indent=2), flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_one, job, args, env, role) for role, job in jobs]
        for future in as_completed(futures):
            results.append(future.result())

    failures = sum(1 for item in results if item["status"] != 0)
    card = subprocess.call([sys.executable, str(ROOT / "scripts" / "make_paper_trader_card.py")], cwd=ROOT)
    readiness = subprocess.call([sys.executable, str(ROOT / "scripts" / "check_live_readiness.py")], cwd=ROOT)
    summary = subprocess.call(
        [sys.executable, str(ROOT / "scripts" / "summarize_trader_replays.py"), "--target-units", "10000"],
        cwd=ROOT,
    )
    archive = 0
    if args.archive_results:
        archive = subprocess.call(
            [sys.executable, str(ROOT / "scripts" / "archive_trader_replay_results.py"),
             "--output-dir", str(args.archive_output_dir)],
            cwd=ROOT,
        )
        if archive == 0:
            archive = subprocess.call(
                [sys.executable, str(ROOT / "scripts" / "export_trader_replay_analysis.py"),
                 "--output-dir", str(args.analysis_output_dir),
                 "--limit", str(args.analysis_limit)],
                cwd=ROOT,
            )
    print(json.dumps({
        "completed_runs": len(jobs) - failures,
        "failed_runs": failures,
        "workers": args.workers,
        "months_covered": sorted({item["month"] for item in results}),
        "run_results": [
            {
                "run": item["index"],
                "role": item["data_role"],
                "month": item["month"],
                "trades": item.get("trades"),
                "pnl_yen": item.get("pnl_yen"),
                "max_close_drawdown_yen": item.get("max_close_drawdown_yen"),
                "file": item.get("replay_file"),
            }
            for item in sorted(results, key=lambda row: (row["data_role"], row["index"]))
        ],
        "readiness_status": readiness,
        "archive_status": archive,
        "note": "Diverse-window experience batch finished. Check latest_live_readiness.md.",
    }, ensure_ascii=False), flush=True)
    return 0 if failures == 0 and card == 0 and summary == 0 and archive == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
