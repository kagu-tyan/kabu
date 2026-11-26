import pytest

from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research import llm


def test_placeholder_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "自分のキー")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="placeholder"):
        LLMConfig.from_env()


def test_legacy_and_reasoning_request_settings(monkeypatch):
    requests = []
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": '{"action":"WAIT"}'}}],
                    "model": "fake", "usage": {"completion_tokens": 10}}

    def post(url, **kwargs):
        requests.append(kwargs)
        return Response()

    monkeypatch.setattr(llm.requests, "post", post)
    old = generate_json_with_usage("JSON", "test", LLMConfig("fake", "gpt-4.1"))
    new = generate_json_with_usage("JSON", "test", LLMConfig("fake", "gpt-5.5",
                  reasoning_effort="medium", max_completion_tokens=8192))
    luna = generate_json_with_usage("JSON", "test", LLMConfig("fake", "gpt-6-luna"))
    assert old.payload == new.payload == {"action": "WAIT"}
    assert requests[0]["json"]["temperature"] == 0.7
    assert "reasoning_effort" not in requests[0]["json"]
    assert "max_completion_tokens" not in requests[0]["json"]
    assert "temperature" not in requests[1]["json"]
    assert requests[1]["json"]["reasoning_effort"] == "medium"
    assert requests[1]["json"]["max_completion_tokens"] == 8192
    assert requests[0]["json"]["messages"] == requests[1]["json"]["messages"]
    assert requests[1]["json"]["response_format"] == {"type": "json_object"}
    assert "temperature" not in requests[2]["json"]
    assert "reasoning_effort" not in requests[2]["json"]
    assert luna.payload == {"action": "WAIT"}
