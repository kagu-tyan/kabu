import json
from pathlib import Path

import pytest

from fxai.research.research_memory import (
    build_memory_packet, choose_research_focus, load_research_memories,
    retrieve_research_memories, validate_focus,
)


def write_record(directory, name, candles, regime, phase, *, pnl=-100, trades=50, role="research", model="gpt", identity=None):
    conditions = [{"feature": f"ctx_regime_{regime}", "comparator": "==", "value": 1}]
    if phase:
        conditions.append({"feature": f"ctx_phase_{phase}", "comparator": "==", "value": 1})
    record = {"data_role": role, "llm_model": model, "research_candles": [str(candles)],
              "strategy": {"strategy_id": name, "hypothesis": "test",
                           "metadata": {"context_policy": "context_v1", "family": "test"},
                           "rules": [{"side": "BUY", "conditions": conditions}]},
              "evaluation": {"trade_count": trades, "total_pnl": pnl, "verdict": "FAIL",
                             "monthly_pnl": {"2023-01": pnl}},
              "selection_evaluation": {"secret": "SELECTION_SENTINEL"},
              "final_evaluation": {"secret": "FINAL_SENTINEL"}}
    if identity is not None:
        record["research_identity"] = identity
    (directory / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    return record["strategy"]


def evidence():
    return json.dumps({"groups": [
        {"market_regime": "up", "market_phase": "weakening", "observations": 500},
        {"market_regime": "down", "market_phase": "continuation", "observations": 200},
        {"market_regime": "range", "market_phase": "range", "observations": 50},
        {"market_regime": "mixed", "market_phase": "uncertain", "observations": 9000}]})


def test_old_exact_memories_beat_recent_unrelated(tmp_path):
    candles = tmp_path / "candles.parquet"
    write_record(tmp_path, "000_old_exact", candles, "up", "weakening", pnl=-100)
    write_record(tmp_path, "001_old_broad", candles, "up", None)
    for i in range(20):
        write_record(tmp_path, f"new_{i:02}", candles, "down", "continuation")
    packet = build_memory_packet(tmp_path, [candles], evidence(), regime="up", phase="weakening")
    assert packet["memory_pool_size"] == 22
    assert [m["memory_id"] for m in packet["memories"]] == ["000_old_exact", "001_old_broad"]
    assert packet["memories"][0]["retrieval_relation"] == "exact_context"
    assert "SELECTION_SENTINEL" not in json.dumps(packet)
    assert "FINAL_SENTINEL" not in json.dumps(packet)


def test_retrieval_keeps_negative_evidence_and_caps_eight(tmp_path):
    candles = tmp_path / "candles.parquet"
    for i in range(10):
        write_record(tmp_path, f"profit_{i}", candles, "up", "weakening", pnl=100, trades=100)
    write_record(tmp_path, "negative", candles, "up", "weakening", trades=20)
    memories = load_research_memories(tmp_path, [candles])
    chosen = retrieve_research_memories(memories, {"regime": "up", "phase": "weakening"})
    assert len(chosen) == 8
    assert "negative" in {m["memory_id"] for m in chosen}


def test_excludes_wrong_source_and_keeps_legacy(tmp_path):
    candles = tmp_path / "candles.parquet"
    identity = [{"candles_sha256": "a", "dataset_sha256": "b"}]
    write_record(tmp_path, "legacy", candles, "up", "weakening")
    write_record(tmp_path, "exact", candles, "up", "weakening", identity=identity)
    write_record(tmp_path, "wrong_hash", candles, "up", "weakening", identity=[])
    write_record(tmp_path, "wrong_path", tmp_path / "other", "up", "weakening")
    write_record(tmp_path, "selection", candles, "up", "weakening", role="selection")
    write_record(tmp_path, "final", candles, "up", "weakening", role="final_holdout")
    write_record(tmp_path, "template", candles, "up", "weakening", model="template")
    write_record(tmp_path, "error", candles, "up", "weakening", role="research_error")
    memories = load_research_memories(tmp_path, [candles], identity)
    assert {m["memory_id"]: m["identity_status"] for m in memories} == {
        "exact": "hash_verified", "legacy": "legacy_path_only"}


def test_focus_rotates_to_underexplored_supported_context(tmp_path):
    candles = tmp_path / "candles.parquet"
    assert choose_research_focus(evidence(), [])["regime"] == "up"
    strategy = write_record(tmp_path, "one", candles, "up", "weakening")
    memories = load_research_memories(tmp_path, [candles])
    focus = choose_research_focus(evidence(), memories)
    assert (focus["regime"], focus["phase"]) == ("down", "continuation")
    assert choose_research_focus(evidence(), memories, regime="range") is None
    validate_focus(strategy, {"regime": "up", "phase": "weakening"})
    with pytest.raises(ValueError, match="Research focus"):
        validate_focus(strategy, focus)
