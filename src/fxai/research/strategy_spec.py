from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


Comparator = Literal[">", ">=", "<", "<=", "==", "!="]
SignalSide = Literal["BUY", "SELL", "WAIT"]


@dataclass(frozen=True)
class FeatureCondition:
    feature: str
    comparator: Comparator
    value: float

    def evaluate(self, data: pd.DataFrame) -> pd.Series:
        if self.feature not in data.columns:
            raise ValueError(f"Missing feature for condition: {self.feature}")
        if self.feature == "target" or self.feature == "timestamp" or self.feature.startswith("future_"):
            raise ValueError(f"Forbidden feature: {self.feature}")
        series = pd.to_numeric(data[self.feature], errors="raise")
        valid = np.isfinite(series)
        if self.comparator == ">":
            return valid & (series > self.value)
        if self.comparator == ">=":
            return valid & (series >= self.value)
        if self.comparator == "<":
            return valid & (series < self.value)
        if self.comparator == "<=":
            return valid & (series <= self.value)
        if self.comparator == "==":
            return valid & (series == self.value)
        if self.comparator == "!=":
            return valid & (series != self.value)
        raise ValueError(f"Unsupported comparator: {self.comparator}")


@dataclass(frozen=True)
class SignalRule:
    side: SignalSide
    conditions: list[FeatureCondition]

    def evaluate(self, data: pd.DataFrame) -> pd.Series:
        if not self.conditions:
            return pd.Series(False, index=data.index)
        mask = pd.Series(True, index=data.index)
        for condition in self.conditions:
            mask &= condition.evaluate(data)
        return mask


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    name: str
    hypothesis: str
    rules: list[SignalRule]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def generate_signals(self, features: pd.DataFrame) -> pd.DataFrame:
        data = features.copy().sort_values("timestamp").reset_index(drop=True)
        signals = pd.Series(0, index=data.index)
        reasons = pd.Series("WAIT: no rule matched", index=data.index, dtype=object)

        buy = pd.Series(False, index=data.index)
        sell = pd.Series(False, index=data.index)
        for rule in self.rules:
            if rule.side == "WAIT":
                continue
            target = 1 if rule.side == "BUY" else -1
            mask = rule.evaluate(data)
            if target == 1:
                buy |= mask
            else:
                sell |= mask
            signals.loc[mask] = target
            reasons.loc[mask] = f"{rule.side}: {len(rule.conditions)} conditions matched"

        conflict = buy & sell
        signals.loc[conflict] = 0
        reasons.loc[conflict] = "WAIT: conflicting BUY and SELL rules"
        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(data["timestamp"], utc=True),
                "signal": signals.astype(int),
                "reason": reasons,
            }
        )
