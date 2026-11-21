from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


@dataclass(frozen=True)
class Instrument:
    symbol: str
    dukascopy_symbol: str
    price_scale: int
    pip_size: float


AUDJPY = Instrument(
    symbol="AUDJPY",
    dukascopy_symbol="AUDJPY",
    price_scale=1000,
    pip_size=0.01,
)
