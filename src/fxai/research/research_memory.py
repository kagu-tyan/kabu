"""Context-indexed retrieval of completed research, not live trading advice.

Research outcomes describe whole tested strategies, not isolated market laws.
Selection/final evaluations are deliberately never exposed to this retrieval path.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from fxai.research.context_features import CONTEXT_POLICY, PHASES, REGIMES

MEMORY_POLICY = "context_retrieval_v1"
MEMORY_LIMIT = 8
MIN_CONTEXT_OBSERVATIONS = 100
EXCLUDED_REGIMES = {"mixed"}
EXCLUDED_PHASES = {"uncertain"}


def _number(value, default=0.0):
    return float(value) if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) else default


def rule_contexts(strategy: dict) -> list[dict]:
    """Extract asserted context from executable rules, not the LLM's prose."""
    contexts = []
    for rule in strategy.get("rules", []):
        flags = {"regime": set(), "phase": set()}
        for condition in rule.get("conditions", []):
            if condition.get("comparator") != "==" or condition.get("value") != 1:
                continue
            feature = str(condition.get("feature", ""))
            for kind, allowed in (("regime", REGIMES), ("phase", PHASES)):
                prefix = f"ctx_{kind}_"
                if feature.startswith(prefix) and feature[len(prefix):] in allowed:
                    flags[kind].add(feature[len(prefix):])
        # Contradictory one-hot conditions cannot establish a context.
        if any(len(values) > 1 for values in flags.values()):
            continue
        if any(flags.values()):
            contexts.append({kind: next(iter(values), None) for kind, values in flags.items()})
    return contexts


def load_research_memories(directory: Path, research_candles_paths: list[Path],
                           research_identity: list[dict] | None = None,
                           run_config: dict | None = None) -> list[dict]:
    """Keep existing legacy records, label their weaker identity, exclude known mismatches."""
    expected = {str(p.resolve()) for p in research_candles_paths}
    memories = []
    if not directory.exists():
        return memories
    for path in sorted(directory.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("data_role") != "research" or record.get("llm_model") == "template":
                continue
            if {str(Path(p).resolve()) for p in record.get("research_candles", [])} != expected:
                continue
            stored_identity = record.get("research_identity")
            if research_identity is not None and stored_identity is not None and stored_identity != research_identity:
                continue
            if run_config is not None and record.get("run_config") != run_config:
                continue
            strategy = record["strategy"]
            evaluation = record["evaluation"]
            metadata = strategy.get("metadata", {})
            if metadata.get("context_policy") != CONTEXT_POLICY or not isinstance(evaluation, dict):
                continue
            contexts = rule_contexts(strategy)
            if not contexts or not isinstance(evaluation.get("trade_count"), int) or evaluation["trade_count"] < 0:
                continue
            if not isinstance(evaluation.get("verdict"), str) or not math.isfinite(_number(evaluation.get("total_pnl"), float("nan"))):
                continue
            # Explicit allowlist: no selection, final, proposed conclusions or arbitrary record metadata.
            memories.append({
                "memory_id": path.stem,
                "strategy_id": strategy.get("strategy_id"),
                "hypothesis": str(strategy.get("hypothesis", ""))[:1200],
                "family": str(metadata.get("family", "other"))[:80],
                "contexts": contexts,
                "rules": strategy.get("rules", []),
                "generated_features": metadata.get("generated_features", []),
                "research_evaluation": {key: evaluation.get(key) for key in (
                    "total_pnl", "monthly_pace", "monthly_pnl", "positive_month_rate",
                    "worst_month_pnl", "max_drawdown", "trade_count", "win_rate", "verdict")},
                "identity_status": "hash_verified" if research_identity is not None and stored_identity == research_identity else "legacy_path_only",
            })
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return memories


def context_match(memory: dict, focus: dict) -> tuple[int, str]:
    """Exact > same direction with unspecified phase > related phase/direction.

    Cross-direction and cross-phase results are analogies, not direct evidence.
    """
    candidates = [(0, "unrelated")]
    for context in memory["contexts"]:
        regime, phase = context.get("regime"), context.get("phase")
        same_regime = regime == focus["regime"]
        same_phase = phase == focus["phase"]
        if same_regime and same_phase:
            candidates.append((5, "exact_context"))
        elif same_regime and phase is None:
            candidates.append((4, "same_regime_phase_unspecified"))
        elif same_phase and regime is None:
            candidates.append((3, "same_phase_regime_unspecified"))
        elif same_phase:
            candidates.append((2, "analogous_phase_different_regime"))
        elif same_regime:
            candidates.append((1, "same_regime_different_phase"))
    return max(candidates, key=lambda item: item[0])


def choose_research_focus(context_evidence: str, memories: list[dict], *,
                          regime: str | None = None, phase: str | None = None) -> dict | None:
    """Explore supported, less-tested contexts first; never rank by future returns or PnL."""
    try:
        groups = json.loads(context_evidence).get("groups", [])
    except (ValueError, AttributeError):
        groups = []
    grouped = {}
    for row in groups:
        r, p = row.get("market_regime"), row.get("market_phase")
        if r not in REGIMES or p not in PHASES or r in EXCLUDED_REGIMES or p in EXCLUDED_PHASES:
            continue
        if regime is not None and regime != r or phase is not None and phase != p:
            continue
        key = (r, p)
        grouped.setdefault(key, []).append(row)
    focuses = []
    for (r, p), rows in grouped.items():
        observations = sum(int(_number(row.get("observations"))) for row in rows)
        if observations < MIN_CONTEXT_OBSERVATIONS:
            continue
        focus = {"regime": r, "phase": p, "observations": observations,
                 "volatility_groups": sorted(rows, key=lambda row: -_number(row.get("observations")))}
        focus["prior_exact_tests"] = sum(context_match(memory, focus)[0] == 5 for memory in memories)
        focuses.append(focus)
    if not focuses:
        return None
    return min(focuses, key=lambda item: (item["prior_exact_tests"], -item["observations"], item["regime"], item["phase"]))


def retrieve_research_memories(memories: list[dict], focus: dict | None,
                               limit: int = MEMORY_LIMIT) -> list[dict]:
    """Rank related historical experiments and reserve space for relevant negative results.

    Trade support is a heuristic, not statistical confidence; no unrelated filler.
    """
    if focus is None or limit <= 0:
        return []
    ranked = []
    for memory in memories:
        relevance, relation = context_match(memory, focus)
        if not relevance:
            continue
        evaluation = memory["research_evaluation"]
        trades = max(0, int(_number(evaluation.get("trade_count"))))
        monthly = evaluation.get("monthly_pnl")
        active_months = sum(_number(value) != 0 for value in monthly.values()) if isinstance(monthly, dict) else 0
        support = (min(trades, 200), active_months)
        row = {**memory, "retrieval_relation": relation, "relevance": relevance,
               "trade_support": trades, "nonzero_pnl_months": active_months}
        ranked.append((relevance, memory["identity_status"] == "hash_verified", support, memory["memory_id"], row))
    ranked.sort(key=lambda item: item[:-1], reverse=True)
    selected = [item[-1] for item in ranked[:limit]]
    # Only a related, sufficiently observed losing result; never claim it disproves a market law.
    negative = next((item[-1] for item in ranked if item[0] >= 3 and
                     item[-1]["trade_support"] >= 10 and
                     _number(item[-1]["research_evaluation"].get("total_pnl")) < 0), None)
    if limit > 1 and negative is not None and negative not in selected:
        selected[-1] = negative
    return selected


def build_memory_packet(directory: Path, research_candles_paths: list[Path], context_evidence: str, *,
                        research_identity: list[dict] | None = None, run_config: dict | None = None,
                        regime: str | None = None, phase: str | None = None) -> dict:
    memories = load_research_memories(directory, research_candles_paths, research_identity, run_config)
    focus = choose_research_focus(context_evidence, memories, regime=regime, phase=phase)
    selected = retrieve_research_memories(memories, focus)
    families = Counter(memory["family"] for memory in memories)
    return {"policy": MEMORY_POLICY, "focus": focus, "memory_pool_size": len(memories),
            "family_attempt_counts": dict(families.most_common(12)), "memories": selected,
            "note": "Research-only results for whole strategies; related does not mean causal or profitable. "
                    "Low trade support and legacy path-only identity limit conclusions. "
                    "Do not treat overlapping historical observations as independent validation."}


def validate_focus(strategy: dict, focus: dict | None) -> None:
    if focus is None:
        return
    required = {f"ctx_regime_{focus['regime']}", f"ctx_phase_{focus['phase']}"}
    for rule in strategy.get("rules", []):
        asserted = {str(c.get("feature", "")) for c in rule.get("conditions", [])
                    if c.get("comparator") == "==" and c.get("value") == 1
                    and str(c.get("feature", "")).startswith(("ctx_regime_", "ctx_phase_"))}
        if asserted != required:
            raise ValueError("Research focus requires exactly these affirmative context categories in each rule: "
                             + ", ".join(sorted(required)))
