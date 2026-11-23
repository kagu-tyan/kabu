from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def month_chunks(start: date, end: date):
    cursor = start
    while cursor < end:
        next_month = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
        stop = min(next_month, end)
        yield cursor, stop
        cursor = stop


def parse_args():
    parser = argparse.ArgumentParser(description="Restartable AUDJPY historical M15 research data preparation.")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2026-11-01", help="Exclusive end date.")
    parser.add_argument("--horizon-bars", type=int, default=8)
    parser.add_argument("--threshold-pips", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=int, default=30)
    parser.add_argument("--retry-attempts", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-repair", action="store_true", help="Disable a slow retry of incomplete months.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run(command: list[str], dry_run: bool):
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def main():
    args = parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start >= end or end > date.today():
        raise SystemExit("Require start < end <= today (end is exclusive).")
    if args.horizon_bars < 1 or args.threshold_pips <= 0:
        raise SystemExit("Invalid horizon or threshold.")
    m15_dir = ROOT / "data" / "processed" / "AUDJPY" / "M15"
    dataset_dir = ROOT / "data" / "processed" / "AUDJPY" / "datasets"
    completed, incomplete, errors = [], [], []
    for first, last in month_chunks(start, end):
        stem = f"AUDJPY_M15_{first}_{last}"
        candle = m15_dir / f"{stem}.parquet"
        quality = m15_dir / f"{stem}_quality.json"
        dataset = dataset_dir / f"{stem}_h{args.horizon_bars}_t{args.threshold_pips:g}_dataset.parquet"
        dataset_report = dataset.with_name(dataset.stem + "_report.json")
        period = f"{first}..{last}"
        if not args.force and all(path.exists() for path in (candle, quality, dataset, dataset_report)):
            try:
                report = json.loads(quality.read_text(encoding="utf-8"))
                if not report.get("failed_days"):
                    print(f"SKIP completed {period}")
                    completed.append(period)
                    continue
            except (OSError, ValueError):
                pass
        try:
            run([sys.executable, "scripts/download_audjpy.py", "--start", str(first),
                 "--end", str(last), "--timeout-seconds", str(args.timeout_seconds),
                 "--retry-attempts", str(args.retry_attempts), "--workers", str(args.workers), "--skip-errors"], args.dry_run)
            if not args.dry_run:
                if not candle.exists() or not quality.exists():
                    raise RuntimeError("Missing M15 file or quality report")
                report = json.loads(quality.read_text(encoding="utf-8"))
                failed_days = report.get("failed_days", [])
                if failed_days and not args.no_repair:
                    print(f"REPAIR {period}: retrying failed days with one worker")
                    run([sys.executable, "scripts/download_audjpy.py", "--start", str(first),
                         "--end", str(last), "--timeout-seconds", str(max(60, args.timeout_seconds)),
                         "--retry-attempts", str(max(3, args.retry_attempts)),
                         "--workers", "1", "--skip-errors"], False)
                    report = json.loads(quality.read_text(encoding="utf-8"))
                    failed_days = report.get("failed_days", [])
                if failed_days:
                    incomplete.append({"period": period, "failed_days": failed_days})
                    print(f"INCOMPLETE {period}: {len(failed_days)} failed days; dataset withheld")
                    continue
            run([sys.executable, "scripts/build_dataset.py", "--data", str(candle),
                 "--horizon-bars", str(args.horizon_bars),
                 "--threshold-pips", str(args.threshold_pips)], args.dry_run)
            if not args.dry_run and (not dataset.exists() or not dataset_report.exists()):
                raise RuntimeError("Missing generated dataset or dataset report")
            completed.append(period)
        except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
            errors.append({"period": period, "error": str(exc)})
            print(f"ERROR {period}: {exc}")
    summary = {"start": str(start), "end_exclusive": str(end),
               "completed": completed, "incomplete": incomplete,
               "errors": errors, "dry_run": args.dry_run}
    if not args.dry_run:
        report_path = ROOT / "data" / "processed" / "AUDJPY" / "reports" / "historical_preparation_summary.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Summary: {report_path}")
    print(f"Completed: {len(completed)}; incomplete: {len(incomplete)}; errors: {len(errors)}")
    return 1 if incomplete or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
