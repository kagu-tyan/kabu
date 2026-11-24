import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fxai.research.generated_features import validate_generated_feature_specs


def load_loop():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_autonomous_research_loop.py"
    spec = importlib.util.spec_from_file_location("research_loop_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formula_reuse_is_not_strategy_duplication():
    loop = load_loop()
    def strategy(name, threshold):
        return {"metadata": {"context_policy": "context_v1", "generated_features": [
            {"name": name, "formula": {"op": "column", "name": "return_4"}}]},
            "rules": [{"side": "BUY", "conditions": [{"feature": name, "comparator": ">", "value": threshold}]}]}
    assert loop._strategy_fingerprint(strategy("ai_feat_one", 1)) == loop._strategy_fingerprint(strategy("ai_feat_two", 1))
    assert loop._strategy_fingerprint(strategy("ai_feat_one", 1)) != loop._strategy_fingerprint(strategy("ai_feat_one", 2))


def test_invalid_formula_has_feature_name():
    with pytest.raises(ValueError, match="ai_feat_test: formula node must be an object"):
        validate_generated_feature_specs([{"name": "ai_feat_test", "formula": {"op": "abs", "value": "return_4"}}], ["return_4"])


def test_rejected_proposal_retries_within_budget(monkeypatch, tmp_path):
    loop = load_loop()
    monkeypatch.setattr(loop, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(loop, "parse_args", lambda: SimpleNamespace(
        iterations=1, max_api_calls=2, max_errors=3, max_runtime_seconds=60,
        max_estimated_cost_usd=.25, estimated_cost_per_1k_tokens=.0006,
        use_template_proposal=False, units=10000, monthly_target_yen=0,
        max_drawdown_yen=10000, slippage_pips=.2))
    monkeypatch.setattr(loop.LLMConfig, "from_env", lambda: None)
    pair = SimpleNamespace(dataset=tmp_path/"data", candles=tmp_path/"candles")
    split = SimpleNamespace(research=[pair], selection=pair, final_holdout=pair, to_dict=lambda: {})
    monkeypatch.setattr(loop, "_data_split", lambda args: split)
    monkeypatch.setattr(loop, "file_sha256", lambda path: "test")
    monkeypatch.setattr(loop, "training_context_evidence", lambda paths: json.dumps({"groups": [{"market_regime": "up", "market_phase": "weakening", "observations": 200}]}))
    monkeypatch.setattr(loop, "feature_columns_from_dataset", lambda *args, **kwargs: [])
    monkeypatch.setattr(loop, "build_research_prompt", lambda **kwargs: "prompt")
    prompts = []
    def propose(system, prompt, config):
        prompts.append(prompt)
        return SimpleNamespace(payload={}, usage={}, model="test")
    monkeypatch.setattr(loop, "generate_json_with_usage", propose)
    def reject(*args):
        raise ValueError("invalid formula")
    monkeypatch.setattr(loop, "strategy_from_llm_json", reject)
    assert loop.main() == 1
    assert len(prompts) == 2
    assert "invalid formula" in prompts[1]
    records = list((tmp_path/"research"/"autonomous_runs").glob("*.json"))
    assert len(records) == 2
    assert all(json.loads(p.read_text(encoding="utf-8"))["iteration"] == 1 for p in records)


def test_record_saves_do_not_overwrite_at_identical_timestamp(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from fxai.research import autonomous

    fixed = datetime(2026, 11, 24, 12, 4, 16, 727947, tzinfo=timezone.utc)
    monkeypatch.setattr(autonomous, "datetime", SimpleNamespace(now=lambda tz: fixed))
    paths = [autonomous.save_autonomous_research_record(
        {"data_role": "research_error", "attempt": attempt}, tmp_path
    ) for attempt in (1, 2, 3)]
    assert len(set(paths)) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3
    assert [json.loads(p.read_text(encoding="utf-8"))["attempt"] for p in paths] == [1, 2, 3]
