from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests

from fxai.research.windows_credentials import read_trader_key


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    model: str
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = 90
    reasoning_effort: str | None = None
    max_completion_tokens: int | None = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or read_trader_key()
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY or LLM_API_KEY, or save a Windows Trader key using scripts/save_trader_api_key.ps1.")
        if api_key.strip() in {"自分のキー", "YOUR_API_KEY", "your_api_key", "sk-xxx"}:
            raise RuntimeError(
                "OPENAI_API_KEY is still a placeholder. Set your real OpenAI API key, not 自分のキー."
            )
        try:
            api_key.encode("ascii")
        except UnicodeEncodeError as exc:
            raise RuntimeError(
                "OPENAI_API_KEY must be ASCII. Japanese placeholder text cannot be used as the key."
            ) from exc
        return cls(
            api_key=api_key,
            model=os.environ.get("OPENAI_MODEL") or os.environ.get("LLM_MODEL") or "gpt-4o-mini",
            base_url=(os.environ.get("OPENAI_BASE_URL") or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            timeout_seconds=int(os.environ.get("LLM_TIMEOUT_SECONDS", "90")),
        )


@dataclass(frozen=True)
class LLMJsonResult:
    payload: dict[str, Any]
    model: str
    usage: dict[str, Any]


def _supports_custom_temperature(model: str) -> bool:
    return not model.startswith(("gpt-5", "gpt-6", "o3", "o4"))


def generate_json(system_prompt: str, user_prompt: str, config: LLMConfig | None = None) -> dict[str, Any]:
    return generate_json_with_usage(system_prompt, user_prompt, config).payload


def generate_json_with_usage(
    system_prompt: str,
    user_prompt: str,
    config: LLMConfig | None = None,
) -> LLMJsonResult:
    config = config or LLMConfig.from_env()
    body = {
        "model": config.model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if config.reasoning_effort is None and _supports_custom_temperature(config.model):
        body["temperature"] = 0.7
    elif config.reasoning_effort is not None:
        # Keep reasoning model requests free of sampling parameters.
        body["reasoning_effort"] = config.reasoning_effort
    if config.max_completion_tokens is not None:
        body["max_completion_tokens"] = config.max_completion_tokens
    response = requests.post(
        f"{config.base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=config.timeout_seconds,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        message = response.text[:1200].replace(config.api_key, "[redacted]")
        raise RuntimeError(f"LLM HTTP {response.status_code}: {message}") from exc
    payload = response.json()
    content = payload["choices"][0]["message"]["content"]
    return LLMJsonResult(
        payload=json.loads(content),
        model=str(payload.get("model", config.model)),
        usage=payload.get("usage", {}),
    )
