from __future__ import annotations

import json
import math
import re
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from fxai.research.context_features import CONTEXT_CATEGORIES, CONTEXT_COLUMNS, CONTEXT_POLICY
from fxai.research.generated_features import validate_generated_feature_specs
from fxai.research.strategy_spec import FeatureCondition, SignalRule, StrategySpec


ALLOWED_COMPARATORS: set[str] = {">", ">=", "<", "<=", "==", "!="}
RESERVED_COLUMNS = {"timestamp", "future_return_pips", "target"}


def feature_columns_from_dataset(dataset_path: Path, *, include_context: bool = False) -> list[str]:
    dataset = pd.read_parquet(dataset_path)
    columns = [column for column in dataset.columns if column not in RESERVED_COLUMNS
               and not column.startswith(("future_", "ctx_"))
               and pd.api.types.is_numeric_dtype(dataset[column])]
    return columns + list(CONTEXT_COLUMNS) if include_context else columns


def build_research_prompt(
    *,
    summary_path: Path,
    detail_path: Path,
    autonomous_dir: Path,
    research_candles_paths: list[Path],
    feature_columns: list[str],
    context_evidence: str = "Not computed.",
) -> str:
    history = _history_summary(summary_path, detail_path, research_candles_paths)
    autonomous_history = _autonomous_history(autonomous_dir, research_candles_paths)
    context_instruction = (
        'Each rule must include an affirmative context category condition (ctx_regime_* or ctx_phase_*, comparator ==, value 1). '
        'These categories are one-hot numeric flags. ctx_ready is enforced separately. '
        'Do not use mixed/uncertain categories for entries. Use a distinct entry trigger and spread filter. '
        'Momentum is ATR-normalized price movement; body balance is a price-action proxy, not actual order flow.'
        if "ctx_ready" in feature_columns else "Use the available legacy regime features."
    )
    return f"""
Goal:
- Start with a causal market-context hypothesis: broad direction, local phase, momentum change and uncertainty.
- Explain which context makes the proposed entry meaningful and which context invalidates it. Distinguish pullback from reversal; do not assume either is known in advance.
- Prefer a minimal set of complementary signals. Treat correlated price indicators as overlapping evidence, not independent votes.
- Propose a no-trade condition and an ablation comparison against a simpler baseline in research_direction.
- Treat all observed frequencies as training evidence, not calibrated probabilities. Never tune on final holdout results.
- Discover AUD/JPY strategies that can finish positive by calendar month.
- Do not report untested strategies as successful.
- Individual losing trades are acceptable, but monthly PnL, drawdown, cost robustness, and overfit risk matter.

Current research history, excluding the validation candle file:
{history}

Previous autonomous LLM attempts:
{autonomous_history}

Training-only descriptive market-context evidence (not trading returns or calibrated probabilities):
{context_evidence}

Available executable feature columns:
{", ".join(feature_columns)}

Output exactly one JSON object with this shape:
{{
  "strategy_id": "ai_short_snake_case_id",
  "name": "Human readable name",
  "hypothesis": "Market behavior hypothesis, not just indicator names.",
  "failure_analysis": "What prior failures suggest and how this hypothesis responds.",
  "research_direction": "Why this is the next research step.",
  "feature_ideas": ["Ideas for future generated features, if needed"],
  "generated_features": [
    {{
      "name": "ai_feat_short_snake_case",
      "description": "What this feature measures",
      "rationale": "Why this feature may expose market behavior",
      "formula": {{
        "op": "zscore",
        "value": {{"op": "diff", "periods": 1, "value": {{"op": "column", "name": "volatility_20_pips"}}}},
        "window": 20
      }}
    }}
  ],
  "rules": [
    {{
      "side": "BUY",
      "conditions": [
        {{"feature": "ctx_regime_up", "comparator": "==", "value": 1}},
        {{"feature": "return_4", "comparator": ">", "value": 0.0001}},
        {{"feature": "spread_pips", "comparator": "<=", "value": 1.0}}
      ]
    }},
    {{
      "side": "SELL",
      "conditions": [
        {{"feature": "ctx_regime_down", "comparator": "==", "value": 1}},
        {{"feature": "return_4", "comparator": "<", "value": -0.0001}},
        {{"feature": "spread_pips", "comparator": "<=", "value": 1.0}}
      ]
    }}
  ],
  "metadata": {{
    "family": "mean_reversion | breakout | regime_switch | other",
    "novelty": "What is new compared with the current strategies"
  }}
}}

Hard constraints:
- {context_instruction}
- Treat repeated failure themes as evidence. If recent attempts failed with mean-reversion plus narrow-spread filters, move to a materially different market hypothesis unless you can explain a genuinely new mechanism.
- Reuse a meaningful generated feature when testing a different market hypothesis. Do not repeat an identical executable strategy or rename a feature to claim novelty. Prefer generated_features: [] when existing context features suffice.
- Avoid pure threshold tweaking. The new proposal should change at least one of: market regime concept, generated feature mechanism, entry logic, or risk filter logic.
- Use actual recorded failures below rather than assuming a particular indicator or family has failed. Distinguish insufficient trade support from evidence against a hypothesis.
- Prefer a different research theme such as session/time-of-day behavior, directional persistence, candle-sequence asymmetry, failed breakout/rejection, volatility contraction-to-expansion transition, range boundary migration, or spread shock avoidance.
- If you use mean reversion again, it must include a genuinely new mechanism beyond spread and simple volatility filters.
- The generated feature should measure a market behavior, not simply rename an existing technical indicator.
- Use only the executable feature columns listed above for rule conditions.
- You may define up to 5 generated_features using the safe formula DSL, then use them in rule conditions.
- Generated feature names must start with ai_feat_.
- Formula ops allowed: const, column, add, sub, mul, div, abs, neg, lag, diff, rolling_mean, rolling_std, rolling_min, rolling_max, zscore.
- Every formula operand must itself be a JSON object. column uses name; const uses numeric value; add/sub/mul/div use left and right; abs/neg use value; lag/diff use value and periods; rolling_* and zscore use value and window. Never use bare strings or numbers as operands.
- Formula windows/periods must be positive and <= 384. Negative lag or future references are forbidden.
- formula must be a nested JSON object. Do not write formulas as strings, prose, algebra text, or Python code.
- If you cannot express a new feature with the DSL, put it in feature_ideas and leave generated_features empty.
- Do not use timestamp, target, future_return_pips, or future information.
- Use at most 2 BUY/SELL rules total.
- Use 3 to 6 conditions per context-first rule, including context, entry trigger and upper spread bound.
- Always include a spread_pips filter.
- Prefer robust hypotheses over overfit numeric tweaks. Use available regime features explicitly where relevant; do not invent unavailable columns. Context gating must be evaluated separately before deployment.
- You may propose new feature ideas in feature_ideas, but rules must remain executable with existing features.
""".strip()


def strategy_from_llm_json(payload: dict[str, Any], feature_columns: list[str]) -> StrategySpec:
    if not isinstance(payload, dict):
        raise ValueError("Strategy proposal must be a JSON object")
    generated_features = validate_generated_feature_specs(payload.get("generated_features", []), feature_columns)
    allowed_features = set(feature_columns) | {feature["name"] for feature in generated_features}
    strategy_id = _normalize_strategy_id(str(payload.get("strategy_id", "")))
    name = _required_string(payload, "name", max_length=120)
    hypothesis = _required_string(payload, "hypothesis", max_length=1200)
    rules_payload = payload.get("rules")
    if not isinstance(rules_payload, list) or not 1 <= len(rules_payload) <= 2:
        raise ValueError("rules must contain 1 or 2 BUY/SELL rules")

    context_required = "ctx_ready" in feature_columns
    rules = []
    for rule_payload in rules_payload:
        if not isinstance(rule_payload, dict):
            raise ValueError("each rule must be an object")
        side = str(rule_payload.get("side", "")).upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError(f"unsupported side: {side}")
        conditions_payload = rule_payload.get("conditions")
        if not isinstance(conditions_payload, list) or not 2 <= len(conditions_payload) <= 6:
            raise ValueError("each rule must contain 2 to 6 conditions")
        conditions = [_condition_from_payload(item, allowed_features) for item in conditions_payload]
        if not any(condition.feature == "spread_pips" for condition in conditions):
            raise ValueError("each rule must include a spread_pips condition")
        if context_required:
            if not any(c.feature == "spread_pips" and c.comparator in {"<", "<="} and c.value > 0 for c in conditions):
                raise ValueError("Context-first rules require an upper bound on spread")
            if not any(c.feature in CONTEXT_CATEGORIES and c.feature not in {"ctx_regime_mixed", "ctx_phase_uncertain"}
                       and c.comparator == "==" and c.value == 1 for c in conditions):
                raise ValueError("Each rule requires an affirmative market context category")
            if not any(not c.feature.startswith("ctx_") and c.feature != "spread_pips" for c in conditions):
                raise ValueError("Each rule requires an entry trigger distinct from context and spread")
        rules.append(SignalRule(side=side, conditions=conditions))

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    metadata = {
        **metadata,
        "source": "llm_autonomous_research",
        "failure_analysis": str(payload.get("failure_analysis", "")),
        "research_direction": str(payload.get("research_direction", "")),
        "feature_ideas": payload.get("feature_ideas", []),
        "generated_features": generated_features,
    }
    if context_required:
        metadata["context_policy"] = CONTEXT_POLICY
    else:
        metadata.pop("context_policy", None)
    return StrategySpec(
        strategy_id=strategy_id,
        name=name,
        hypothesis=hypothesis,
        rules=rules,
        metadata=metadata,
    )


def save_autonomous_research_record(record: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    strategy_id = record.get("strategy", {}).get("strategy_id", record.get("data_role", "unknown"))
    path = output_dir / f"{timestamp}_{strategy_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _history_summary(summary_path: Path, detail_path: Path, research_candles_paths: list[Path]) -> str:
    if not summary_path.exists() or not detail_path.exists():
        return "No prior comparison report found. Start with a conservative, testable hypothesis."

    detail = pd.read_csv(detail_path)
    if "candles" not in detail.columns:
        return "Comparison report has no auditable candle paths; excluded."
    expected = {str(p.resolve()) for p in research_candles_paths}
    detail = detail[detail["candles"].map(lambda value: str(Path(str(value)).resolve()) in expected)]
    if detail.empty:
        return "Prior rows are empty after validation split. Start with a conservative, testable hypothesis."

    grouped = []
    for strategy_id, group in detail.groupby("strategy_id", sort=False):
        valid = group[group["verdict"] != "ERROR"]
        if valid.empty:
            continue
        grouped.append(
            {
                "strategy_id": strategy_id,
                "positive_rate": float((valid["total_pnl"] > 0).mean() * 100),
                "total_pnl_sum": float(valid["total_pnl"].sum()),
                "min_total_pnl": float(valid["total_pnl"].min()),
                "worst_drawdown": float(valid["max_drawdown"].min()),
                "trade_count_sum": int(valid["trade_count"].sum()),
                "median_profit_factor": float(valid["profit_factor"].dropna().median())
                if valid["profit_factor"].notna().any()
                else None,
            }
        )
    ranked = sorted(grouped, key=lambda item: (item["positive_rate"], item["min_total_pnl"]), reverse=True)
    return json.dumps({"top": ranked[:4], "bottom": ranked[-4:]}, ensure_ascii=False, indent=2)


def _autonomous_history(autonomous_dir: Path, research_candles_paths: list[Path]) -> str:
    if not autonomous_dir.exists():
        return "No previous autonomous attempts found."
    rows = []
    family_stats: dict[str, dict] = {}
    expected = {str(p.resolve()) for p in research_candles_paths}
    for path in sorted(autonomous_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if record.get("data_role") != "research" or record.get("llm_model") == "template":
            continue
        recorded = {str(Path(p).resolve()) for p in record.get("research_candles", [])}
        if recorded != expected:
            continue
        strategy = record.get("strategy", {})
        metadata = strategy.get("metadata", {})
        evaluation = record.get("evaluation", {})
        family = str(metadata.get("family", "other"))[:80]
        stats = family_stats.setdefault(family, {"attempts": 0, "positive_total": 0, "passed": 0})
        stats["attempts"] += 1
        pnl = evaluation.get("total_pnl")
        stats["positive_total"] += int(isinstance(pnl, (int, float)) and pnl > 0)
        stats["passed"] += int(evaluation.get("passed") is True)
        if len(rows) >= 8:
            continue
        rows.append(
            {
                "strategy_id": strategy.get("strategy_id"),
                "hypothesis": strategy.get("hypothesis"),
                "generated_features": metadata.get("generated_features", []),
                "rules": strategy.get("rules", []),
                "total_pnl": evaluation.get("total_pnl"),
                "monthly_pnl": evaluation.get("monthly_pnl"),
                "positive_month_rate": evaluation.get("positive_month_rate"),
                "worst_month_pnl": evaluation.get("worst_month_pnl"),
                "monthly_pace": evaluation.get("monthly_pace"),
                "max_drawdown": evaluation.get("max_drawdown"),
                "trade_count": evaluation.get("trade_count"),
                "win_rate": evaluation.get("win_rate"),
                "verdict": evaluation.get("verdict"),
                "prior_hypothesis_rationale": metadata.get("failure_analysis"),
                "prior_proposed_research_direction": metadata.get("research_direction"),
                "context_diagnostics": record.get("research_context_diagnostics"),
            }
        )
    if not rows:
        return "No previous autonomous research attempts found."
    families = dict(sorted(family_stats.items(), key=lambda item: item[1]["attempts"], reverse=True)[:12])
    return json.dumps({"all_matching_runs_by_family": families, "recent_runs": rows}, ensure_ascii=False, indent=2)


def _condition_from_payload(payload: Any, allowed_features: set[str]) -> FeatureCondition:
    if not isinstance(payload, dict):
        raise ValueError("condition must be an object")
    feature = str(payload.get("feature", ""))
    if feature not in allowed_features:
        raise ValueError(f"unsupported feature: {feature}")
    comparator = str(payload.get("comparator", ""))
    if comparator not in ALLOWED_COMPARATORS:
        raise ValueError(f"unsupported comparator: {comparator}")
    value = payload.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"condition value must be numeric for feature: {feature}")
    return FeatureCondition(feature=feature, comparator=comparator, value=float(value))  # type: ignore[arg-type]


def _normalize_strategy_id(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")
    if not normalized.startswith("ai_"):
        normalized = f"ai_{normalized}"
    normalized = re.sub(r"_+", "_", normalized)[:67].strip("_")
    if re.fullmatch(r"ai_[a-z0-9_]{4,64}", normalized):
        return normalized
    suffix = zlib.crc32(value.encode("utf-8")) & 0xFFFFFFFF
    return f"ai_generated_{suffix:08x}"


def _required_string(payload: dict[str, Any], key: str, *, max_length: int) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()[:max_length]
