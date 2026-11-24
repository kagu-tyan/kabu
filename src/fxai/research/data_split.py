from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fxai.config import AUDJPY, PROCESSED_DIR, PROJECT_ROOT


@dataclass(frozen=True)
class DatasetPair:
    role: str
    dataset: Path
    candles: Path
    start: pd.Timestamp
    end: pd.Timestamp
    rows: int

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "dataset": str(self.dataset),
            "candles": str(self.candles),
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "rows": self.rows,
        }


@dataclass(frozen=True)
class ResearchDataSplit:
    research: list[DatasetPair]
    selection: DatasetPair
    final_holdout: DatasetPair

    def prompt_excluded_candles(self) -> list[Path]:
        return [self.selection.candles, self.final_holdout.candles]

    def to_dict(self) -> dict:
        return {
            "research": [pair.to_dict() for pair in self.research],
            "selection": self.selection.to_dict(),
            "final_holdout": self.final_holdout.to_dict(),
        }


def build_research_data_split(*, min_dataset_rows: int = 80) -> ResearchDataSplit:
    pairs = discover_dataset_pairs(min_dataset_rows=min_dataset_rows)
    final_holdout = pairs[-1] if pairs else None
    if final_holdout is None:
        raise ValueError("No dataset pairs are available for a final holdout split.")
    selection_candidates = [pair for pair in pairs if pair.end < final_holdout.start]
    if not selection_candidates:
        raise ValueError("No non-overlapping selection dataset exists before the final holdout.")
    selection = selection_candidates[-1]
    research = [pair for pair in pairs if pair.end < selection.start]
    if not research:
        raise ValueError("No non-overlapping research dataset exists before the selection dataset.")
    split = ResearchDataSplit(
        research=[_with_role(pair, "research") for pair in research],
        selection=_with_role(selection, "selection"),
        final_holdout=_with_role(final_holdout, "final_holdout"),
    )
    validate_non_overlapping_split(split)
    return split


def build_manual_research_data_split(
    *,
    research_dataset: Path,
    research_candles: Path,
    selection_dataset: Path,
    selection_candles: Path,
    final_dataset: Path,
    final_candles: Path,
) -> ResearchDataSplit:
    split = ResearchDataSplit(
        research=[_pair_from_paths("research", research_dataset, research_candles)],
        selection=_pair_from_paths("selection", selection_dataset, selection_candles),
        final_holdout=_pair_from_paths("final_holdout", final_dataset, final_candles),
    )
    validate_non_overlapping_split(split)
    return split


def validate_non_overlapping_split(split: ResearchDataSplit) -> None:
    ordered = sorted(split.research, key=lambda pair: pair.start)
    if not ordered or any(pd.isna(pair.start) or pd.isna(pair.end) or pair.start > pair.end
                          for pair in [*ordered, split.selection, split.final_holdout]):
        raise ValueError("Invalid or empty research split")
    if any(left.end >= right.start for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Research windows overlap; use explicit non-overlapping periods")
    latest_research_end = max(pair.end for pair in split.research)
    if latest_research_end >= split.selection.start:
        raise ValueError("Research data must end before selection data starts.")
    if split.selection.end >= split.final_holdout.start:
        raise ValueError("Selection data must end before final holdout starts.")


def discover_dataset_pairs(*, min_dataset_rows: int = 80) -> list[DatasetPair]:
    dataset_dir = PROCESSED_DIR / AUDJPY.symbol / "datasets"
    rows = []
    for dataset_path in sorted(dataset_dir.glob(f"{AUDJPY.symbol}_M15_*_h8_t5_dataset.parquet")):
        if "yfinance" in dataset_path.name.lower():
            continue
        report_path = dataset_path.with_name(f"{dataset_path.stem}_report.json")
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if int(report.get("rows", 0)) < min_dataset_rows:
            continue
        candles_path = Path(report["source_data"])
        if not candles_path.is_absolute():
            candles_path = PROJECT_ROOT / candles_path
        if not candles_path.exists():
            continue
        candle_times = pd.read_parquet(candles_path, columns=["timestamp"])["timestamp"]
        rows.append(
            DatasetPair(
                role="unassigned",
                dataset=dataset_path,
                candles=candles_path,
                start=pd.to_datetime(candle_times.min(), utc=True),
                end=pd.to_datetime(candle_times.max(), utc=True),
                rows=int(report.get("rows", 0)),
            )
        )
    return sorted(rows, key=lambda row: (row.end, row.start, row.rows))


def _pair_from_paths(role: str, dataset: Path, candles: Path) -> DatasetPair:
    if not dataset.exists():
        raise ValueError(f"Dataset does not exist: {dataset}")
    if not candles.exists():
        raise ValueError(f"Candles file does not exist: {candles}")
    candle_times = pd.read_parquet(candles, columns=["timestamp"])["timestamp"]
    dataset_rows = len(pd.read_parquet(dataset, columns=["timestamp"]))
    return DatasetPair(
        role=role,
        dataset=dataset,
        candles=candles,
        start=pd.to_datetime(candle_times.min(), utc=True),
        end=pd.to_datetime(candle_times.max(), utc=True),
        rows=dataset_rows,
    )


def _with_role(pair: DatasetPair, role: str) -> DatasetPair:
    return DatasetPair(
        role=role,
        dataset=pair.dataset,
        candles=pair.candles,
        start=pair.start,
        end=pair.end,
        rows=pair.rows,
    )
