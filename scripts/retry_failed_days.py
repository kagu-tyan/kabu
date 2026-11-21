from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.data.dukascopy import load_or_download_m1_range


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retry failed AUD/JPY Dukascopy days.")
    parser.add_argument("--report", help="Quality report JSON. Defaults to newest report with failed days.")
    parser.add_argument("--dates", help="Comma-separated dates to retry, e.g. 2026-09-21,2026-09-22")
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-rebuild", action="store_true", help="Only retry raw files; do not rebuild range output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_path = Path(args.report) if args.report else _latest_report_with_failures()
    report = _load_report(report_path) if report_path else {}
    days = _parse_dates(args.dates) if args.dates else [date.fromisoformat(day) for day in report.get("failed_days", [])]

    if not days:
        print("No failed days to retry.")
        return 0

    print(f"Retrying {len(days)} day(s): {', '.join(str(day) for day in days)}")
    for day in days:
        print(f"[{day}] retry", flush=True)
        load_or_download_m1_range(
            AUDJPY,
            day,
            day + timedelta(days=1),
            overwrite=args.overwrite,
            timeout_seconds=args.timeout_seconds,
            retry_attempts=args.retry_attempts,
            skip_errors=True,
            skip_weekends=True,
            progress_callback=lambda current_day, status: print(f"[{current_day}] {status}", flush=True),
        )

    should_rebuild = not args.no_rebuild and report and (args.report or not args.dates)
    if should_rebuild:
        start = report.get("start")
        end = report.get("end_exclusive")
        if start and end:
            print(f"Rebuilding original range: {start} to {end}")
            command = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "download_audjpy.py"),
                "--start",
                start,
                "--end",
                end,
                "--timeout-seconds",
                str(args.timeout_seconds),
                "--retry-attempts",
                str(args.retry_attempts),
                "--skip-errors",
            ]
            subprocess.run(command, check=True)

    return 0


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_dates(value: str) -> list[date]:
    return [date.fromisoformat(part.strip()) for part in value.split(",") if part.strip()]


def _latest_report_with_failures() -> Path | None:
    data_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    candidates = sorted(data_dir.glob("*_quality.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            report = _load_report(path)
        except json.JSONDecodeError:
            continue
        if report.get("failed_days"):
            return path
    return candidates[0] if candidates else None


if __name__ == "__main__":
    raise SystemExit(main())
