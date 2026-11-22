from __future__ import annotations

import re
from typing import Any

import pandas as pd


ALLOWED_OPS = {
    "const",
    "column",
    "add",
    "sub",
    "mul",
    "div",
    "abs",
    "neg",
    "lag",
    "diff",
    "rolling_mean",
    "rolling_std",
    "rolling_min",
    "rolling_max",
    "zscore",
}
MAX_WINDOW = 384
MAX_FEATURES = 5


def apply_generated_features(data: pd.DataFrame, feature_specs: list[dict[str, Any]] | None) -> pd.DataFrame:
    if not feature_specs:
        return data
    if len(feature_specs) > MAX_FEATURES:
        raise ValueError(f"generated_features exceeds max count: {MAX_FEATURES}")
    result = data.copy()
    for spec in feature_specs:
        name = validate_feature_name(str(spec.get("name", "")))
        if name in result.columns:
            raise ValueError(f"generated feature already exists: {name}")
        formula = spec.get("formula")
        result[name] = _eval_formula(formula, result).replace([float("inf"), float("-inf")], pd.NA)
    return result.dropna().reset_index(drop=True)


def validate_generated_feature_specs(specs: Any, base_columns: list[str]) -> list[dict[str, Any]]:
    if specs in (None, ""):
        return []
    if not isinstance(specs, list):
        raise ValueError("generated_features must be a list")
    if len(specs) > MAX_FEATURES:
        raise ValueError(f"generated_features exceeds max count: {MAX_FEATURES}")
    available = set(base_columns)
    validated = []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError("generated feature spec must be an object")
        name = validate_feature_name(str(spec.get("name", "")))
        if name in available:
            raise ValueError(f"generated feature conflicts with existing column: {name}")
        formula = spec.get("formula")
        _validate_formula(formula, available)
        available.add(name)
        validated.append(
            {
                "name": name,
                "description": str(spec.get("description", ""))[:500],
                "rationale": str(spec.get("rationale", ""))[:1000],
                "formula": formula,
            }
        )
    return validated


def validate_feature_name(name: str) -> str:
    if not re.fullmatch(r"ai_feat_[a-z0-9_]{4,64}", name):
        raise ValueError("generated feature name must match ai_feat_[a-z0-9_]{4,64}")
    return name


def _eval_formula(node: Any, data: pd.DataFrame) -> pd.Series:
    if not isinstance(node, dict):
        raise ValueError("formula node must be an object")
    op = node.get("op")
    if op not in ALLOWED_OPS:
        raise ValueError(f"unsupported formula op: {op}")
    if op == "const":
        return pd.Series(float(node["value"]), index=data.index)
    if op == "column":
        name = str(node["name"])
        if name not in data.columns:
            raise ValueError(f"unknown formula column: {name}")
        return data[name].astype(float)
    if op in {"add", "sub", "mul", "div"}:
        left = _eval_formula(node.get("left"), data)
        right = _eval_formula(node.get("right"), data)
        if op == "add":
            return left + right
        if op == "sub":
            return left - right
        if op == "mul":
            return left * right
        return left / right.replace(0, pd.NA)
    if op == "abs":
        return _eval_formula(node.get("value"), data).abs()
    if op == "neg":
        return -_eval_formula(node.get("value"), data)
    if op == "lag":
        return _eval_formula(node.get("value"), data).shift(_positive_int(node.get("periods"), "periods"))
    if op == "diff":
        return _eval_formula(node.get("value"), data).diff(_positive_int(node.get("periods"), "periods"))
    if op.startswith("rolling_"):
        value = _eval_formula(node.get("value"), data)
        window = _window(node.get("window"))
        rolling = value.rolling(window, min_periods=window)
        if op == "rolling_mean":
            return rolling.mean()
        if op == "rolling_std":
            return rolling.std()
        if op == "rolling_min":
            return rolling.min()
        if op == "rolling_max":
            return rolling.max()
    if op == "zscore":
        value = _eval_formula(node.get("value"), data)
        window = _window(node.get("window"))
        mean = value.rolling(window, min_periods=window).mean()
        std = value.rolling(window, min_periods=window).std()
        return (value - mean) / std.replace(0, pd.NA)
    raise ValueError(f"unhandled formula op: {op}")


def _validate_formula(node: Any, available_columns: set[str]) -> None:
    if not isinstance(node, dict):
        raise ValueError("formula node must be an object")
    op = node.get("op")
    if op not in ALLOWED_OPS:
        raise ValueError(f"unsupported formula op: {op}")
    if op == "const":
        if not isinstance(node.get("value"), (int, float)):
            raise ValueError("const value must be numeric")
        return
    if op == "column":
        if node.get("name") not in available_columns:
            raise ValueError(f"unknown formula column: {node.get('name')}")
        return
    if op in {"add", "sub", "mul", "div"}:
        _validate_formula(node.get("left"), available_columns)
        _validate_formula(node.get("right"), available_columns)
        return
    if op in {"abs", "neg"}:
        _validate_formula(node.get("value"), available_columns)
        return
    if op in {"lag", "diff"}:
        _positive_int(node.get("periods"), "periods")
        _validate_formula(node.get("value"), available_columns)
        return
    if op.startswith("rolling_") or op == "zscore":
        _window(node.get("window"))
        _validate_formula(node.get("value"), available_columns)
        return


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or value <= 0 or value > MAX_WINDOW:
        raise ValueError(f"{name} must be an integer between 1 and {MAX_WINDOW}")
    return value


def _window(value: Any) -> int:
    return _positive_int(value, "window")
