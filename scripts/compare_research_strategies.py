from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fxai.config import AUDJPY, PROCESSED_DIR
from fxai.research.registry import built_in_strategies
from fxai.research.runner import ResearchRunConfig, run_research_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare registered research strategies across datasets and slippage assumptions."
    )
    parser.add_argument("--dataset", help="Feature dataset parquet. Use with --candles for a single window.")
    parser.add_argument("--candles", help="M15 candle parquet. Use with --dataset for a single window.")
    parser.add_argument("--slippage-pips", default="0,0.2,0.5")
    parser.add_argument("--units", type=int, default=10_000)
    parser.add_argument("--monthly-target-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    parser.add_argument("--include-yfinance", action="store_true", help="Include yfinance-derived datasets.")
    parser.add_argument(
        "--include-all-datasets",
        action="store_true",
        help="Include multiple horizon/threshold datasets from the same candle source.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pairs = _dataset_pairs(args)
    slippages = [float(value.strip()) for value in args.slippage_pips.split(",") if value.strip()]
    if not pairs:
        raise SystemExit("No dataset/candle pairs found. Build M15 candles and datasets first.")

    detail_rows = []
    for dataset_path, candles_path in pairs:
        window_id = _window_id(dataset_path)
        for slippage in slippages:
            config = ResearchRunConfig(
                units=args.units,
                monthly_target_yen=args.monthly_target_yen,
                max_drawdown_yen=args.max_drawdown_yen,
                slippage_pips=slippage,
            )
            for strategy in built_in_strategies():
                try:
                    record = run_research_strategy(
                        strategy,
                        dataset_path=dataset_path,
                        candles_path=candles_path,
                        output_dir=PROJECT_ROOT / "research" / "experiments",
                        config=config,
                    )
                    evaluation = record["evaluation"]
                    detail_rows.append(
                        {
                            "window_id": window_id,
                            "dataset": str(dataset_path),
                            "candles": str(candles_path),
                            "strategy_id": strategy.strategy_id,
                            "name": strategy.name,
                            "family": strategy.metadata.get("family"),
                            "slippage_pips": slippage,
                            "total_pnl": evaluation["total_pnl"],
                            "monthly_pace": evaluation["monthly_pace"],
                            "max_drawdown": evaluation["max_drawdown"],
                            "trade_count": evaluation["trade_count"],
                            "win_rate": evaluation["win_rate"],
                            "profit_factor": evaluation["profit_factor"],
                            "passed": evaluation["passed"],
                            "verdict": evaluation["verdict"],
                            "error": None,
                            "record_path": record["record_path"],
                        }
                    )
                except Exception as exc:
                    detail_rows.append(
                        {
                            "window_id": window_id,
                            "dataset": str(dataset_path),
                            "candles": str(candles_path),
                            "strategy_id": strategy.strategy_id,
                            "name": strategy.name,
                            "family": strategy.metadata.get("family"),
                            "slippage_pips": slippage,
                            "total_pnl": None,
                            "monthly_pace": None,
                            "max_drawdown": None,
                            "trade_count": 0,
                            "win_rate": None,
                            "profit_factor": None,
                            "passed": False,
                            "verdict": "ERROR",
                            "error": f"{type(exc).__name__}: {exc}",
                            "record_path": None,
                        }
                    )

    detail = pd.DataFrame(detail_rows)
    summary = _summarize(detail)
    output_dir = PROCESSED_DIR / AUDJPY.symbol / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{AUDJPY.symbol}_research_strategy_comparison"
    detail_csv = output_dir / f"{stem}_detail.csv"
    summary_csv = output_dir / f"{stem}_summary.csv"
    detail_json = output_dir / f"{stem}_detail.json"
    summary_json = output_dir / f"{stem}_summary.json"
    detail.to_csv(detail_csv, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    detail_json.write_text(json.dumps(detail.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")
    summary_json.write_text(
        json.dumps(summary.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(summary.to_string(index=False))
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved detail CSV: {detail_csv}")
    return 0


def _dataset_pairs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.dataset or args.candles:
        if not args.dataset or not args.candles:
            raise SystemExit("--dataset and --candles must be provided together.")
        return [(Path(args.dataset), Path(args.candles))]

    dataset_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    candle_dir = PROCESSED_DIR / AUDJPY.symbol / "M15"
    datasets = sorted(dataset_dir.glob(f"{AUDJPY.symbol}_M15_*_dataset.parquet"))
    candles = {path.stem: path for path in candle_dir.glob(f"{AUDJPY.symbol}_M15_*.parquet")}
    pairs = []
    for dataset in datasets:
        candle = _source_candle_from_report(dataset) or candles.get(_candle_key_from_dataset(dataset))
        if candle is not None:
            pairs.append((dataset, candle))
    if not args.include_yfinance:
        pairs = [
            (dataset, candle)
            for dataset, candle in pairs
            if "yfinance" not in dataset.name.lower() and "yfinance" not in candle.name.lower()
        ]
    if not args.include_all_datasets:
        pairs = _dedupe_pairs_by_candle_source(pairs)
    return pairs


def _window_id(dataset_path: Path) -> str:
    return dataset_path.stem.removesuffix("_dataset")


def _source_candle_from_report(dataset_path: Path) -> Path | None:
    report_path = dataset_path.with_name(f"{dataset_path.stem}_report.json")
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source = report.get("source_data")
    if not source:
        return None
    source_path = Path(source)
    return source_path if source_path.exists() else None


def _candle_key_from_dataset(dataset_path: Path) -> str:
    stem = dataset_path.stem.removesuffix("_dataset")
    return re.sub(r"_h\d+_t[\d.]+$", "", stem)


def _dedupe_pairs_by_candle_source(pairs: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    by_candle: dict[str, tuple[Path, Path]] = {}
    for dataset, candle in pairs:
        candle_key = str(_absolute_path(candle))
        current = by_candle.get(candle_key)
        if current is None or _dataset_preference(dataset) > _dataset_preference(current[0]):
            by_candle[candle_key] = (dataset, candle)
    return list(by_candle.values())


def _absolute_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _dataset_preference(dataset_path: Path) -> tuple[int, float]:
    # h8_t5 is the current research default. mtime breaks ties without changing old files.
    preferred_default = 1 if "_h8_t5_" in dataset_path.name else 0
    return (preferred_default, dataset_path.stat().st_mtime)


def _summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy_id, group in detail.groupby("strategy_id", sort=False):
        valid = group[group["verdict"] != "ERROR"].copy()
        positive_count = int((valid["total_pnl"] > 0).sum())
        passed_count = int(group["passed"].sum())
        row_count = int(len(group))
        valid_count = int(len(valid))
        error_count = row_count - valid_count
        worst_drawdown = float(valid["max_drawdown"].min()) if valid_count else 0.0
        min_total_pnl = float(valid["total_pnl"].min()) if valid_count else 0.0
        total_pnl_sum = float(valid["total_pnl"].sum()) if valid_count else 0.0
        mean_monthly_pace = float(valid["monthly_pace"].mean()) if valid_count else 0.0
        trade_count_sum = int(valid["trade_count"].sum()) if valid_count else 0
        positive_rate = positive_count / valid_count * 100 if valid_count else 0.0
        pass_rate = passed_count / valid_count * 100 if valid_count else 0.0
        robust_score = (
            positive_rate
            + pass_rate
            + total_pnl_sum / 1000
            + mean_monthly_pace / 1000
            + min_total_pnl / 1000
            - abs(worst_drawdown) / 1000
        )
        rows.append(
            {
                "strategy_id": strategy_id,
                "name": str(group["name"].iloc[0]),
                "family": group["family"].iloc[0],
                "tested_rows": row_count,
                "valid_rows": valid_count,
                "error_count": error_count,
                "tested_windows": int(group["window_id"].nunique()),
                "tested_slippages": int(group["slippage_pips"].nunique()),
                "positive_count": positive_count,
                "positive_rate": positive_rate,
                "passed_count": passed_count,
                "pass_rate": pass_rate,
                "total_pnl_sum": total_pnl_sum,
                "min_total_pnl": min_total_pnl,
                "mean_monthly_pace": mean_monthly_pace,
                "worst_drawdown": worst_drawdown,
                "trade_count_sum": trade_count_sum,
                "median_win_rate": float(valid["win_rate"].median()) if valid_count else 0.0,
                "median_profit_factor": float(valid["profit_factor"].dropna().median())
                if valid_count and valid["profit_factor"].notna().any()
                else None,
                "robust_score": float(robust_score),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["positive_rate", "pass_rate", "min_total_pnl", "robust_score"],
        ascending=[False, False, False, False],
    )


if __name__ == "__main__":
    raise SystemExit(main())
