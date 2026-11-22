from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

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
        series = data[self.feature]
        if self.comparator == ">":
            return series > self.value
        if self.comparator == ">=":
            return series >= self.value
        if self.comparator == "<":
            return series < self.value
        if self.comparator == "<=":
            return series <= self.value
        if self.comparator == "==":
            return series == self.value
        if self.comparator == "!=":
            return series != self.value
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

        for rule in self.rules:
            if rule.side == "WAIT":
                continue
            target = 1 if rule.side == "BUY" else -1
            mask = rule.evaluate(data)
            signals.loc[mask] = target
            reasons.loc[mask] = f"{rule.side}: {len(rule.conditions)} conditions matched"

        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(data["timestamp"], utc=True),
                "signal": signals.astype(int),
                "reason": reasons,
            }
        )
