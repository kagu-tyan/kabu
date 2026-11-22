from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update AUD/JPY data, rebuild features, and show research signal.")
    parser.add_argument("--start", help="Start date inclusive. Defaults to end - days.")
    parser.add_argument("--end", help="End date exclusive. Defaults to tomorrow UTC date.")
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--strategy-id", default="range_reversion_sweep_best_v1")
    parser.add_argument("--horizon-bars", type=int, default=8)
    parser.add_argument("--threshold-pips", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=int, default=8)
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument("--use-cached-only", action="store_true", help="Build from cached raw files without downloading.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    end = date.fromisoformat(args.end) if args.end else date.today() + timedelta(days=1)
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days)

    if args.use_cached_only:
        data_path = _run_cached_build(start, end)
    else:
        data_path = _run_download(start, end, args.timeout_seconds, args.retry_attempts)

    dataset_path = _run_dataset(data_path, args.horizon_bars, args.threshold_pips)
    _run_signal(args.strategy_id, dataset_path, data_path)
    return 0


def _run_download(start: date, end: date, timeout_seconds: int, retry_attempts: int) -> Path:
    _run(
        [
            sys.executable,
            "scripts/download_audjpy.py",
            "--start",
            str(start),
            "--end",
            str(end),
            "--timeout-seconds",
            str(timeout_seconds),
            "--retry-attempts",
            str(retry_attempts),
            "--skip-errors",
        ]
    )
    return PROJECT_ROOT / "data" / "processed" / "AUDJPY" / "M15" / f"AUDJPY_M15_{start}_{end}.parquet"


def _run_cached_build(start: date, end: date) -> Path:
    _run(
        [
            sys.executable,
            "scripts/build_cached_dukascopy_audjpy.py",
            "--start",
            str(start),
            "--end",
            str(end),
        ]
    )
    return PROJECT_ROOT / "data" / "processed" / "AUDJPY" / "M15" / f"AUDJPY_M15_cached_{start}_{end}.parquet"


def _run_dataset(data_path: Path, horizon_bars: int, threshold_pips: float) -> Path:
    _run(
        [
            sys.executable,
            "scripts/build_dataset.py",
            "--data",
            str(data_path),
            "--horizon-bars",
            str(horizon_bars),
            "--threshold-pips",
            f"{threshold_pips:g}",
        ]
    )
    return (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "AUDJPY"
        / "datasets"
        / f"{data_path.stem}_h{horizon_bars}_t{threshold_pips:g}_dataset.parquet"
    )


def _run_signal(strategy_id: str, dataset_path: Path, candles_path: Path) -> None:
    _run(
        [
            sys.executable,
            "scripts/make_research_signal.py",
            "--strategy-id",
            strategy_id,
            "--dataset",
            str(dataset_path),
            "--candles",
            str(candles_path),
        ]
    )


def _run(command: list[str]) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
