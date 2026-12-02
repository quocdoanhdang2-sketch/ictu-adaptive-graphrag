"""Pluggable On-Premise & Cloud LLM Providers for ICTU Adaptive GraphRAG (Axis 4).

Supports hot-swapping between cloud Gemini and on-premise open-source LLMs
(vLLM, Ollama, LM Studio) via ``LLM_PROVIDER=gemini|openai_compat|ollama``:
- ``BaseResilientLLM``: unified abstract interface.
- ``OpenAICompatibleLLM``: OpenAI-compatible HTTP client with Pydantic v2 JSON schema
  enforcement and transient 429/503/timeout retry backoff.
- ``create_llm(tier="fast"|"strong")``: factory used across LangGraph agents.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

from src.agents.state import ResilientGeminiLLM

logger = logging.getLogger("agents.llm_providers")

_LOCAL_BACKOFF_SCHEDULE: tuple[int, ...] = (1, 3, 6)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


class BaseResilientLLM(ABC):
    """Unified interface implemented by both cloud Gemini and on-premise OpenAI-compatible LLMs."""

    @abstractmethod
    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> tuple[str, dict[str, int], str]:
        """Generate plain text; returns ``(text, token_dict, model_used)``."""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
    ) -> tuple[BaseModel, dict[str, int], str]:
        """Generate validated Pydantic v2 object; returns ``(parsed_obj, token_dict, model_used)``."""


def _extract_json_block(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    m = _JSON_FENCE_RE.search(cleaned)
    if m:
        return m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned or "{}"


class OpenAICompatibleLLM(BaseResilientLLM):
    """On-premise LLM adapter for vLLM / Ollama / LM Studio OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        http_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url or os.getenv("LOCAL_LLM_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.model = (model or os.getenv("LOCAL_LLM_MODEL") or "qwen2.5:7b-instruct").strip()
        self.api_key = (api_key or os.getenv("LOCAL_LLM_API_KEY") or "ollama").strip()
        self.timeout = timeout
        self._http_client = http_client
        self._sleep = sleep_fn

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        attempt = 0
        while True:
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(url, json=payload, headers=headers)
                else:
                    with httpx.Client(timeout=self.timeout, verify=True) as client:
                        resp = client.post(url, json=payload, headers=headers)

                status = int(getattr(resp, "status_code", 200))
                if status in (429, 502, 503, 504) and attempt < len(_LOCAL_BACKOFF_SCHEDULE):
                    wait_s = _LOCAL_BACKOFF_SCHEDULE[attempt]
                    attempt += 1
                    logger.warning("Local LLM HTTP %d; backing off %ds...", status, wait_s)
                    self._sleep(wait_s)
                    continue
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()
                return dict(resp.json())
            except Exception as exc:
                err_low = str(exc).lower()
                is_transient = any(k in err_low for k in ("429", "503", "timeout", "timed out", "temporarily"))
                if is_transient and attempt < len(_LOCAL_BACKOFF_SCHEDULE):
                    wait_s = _LOCAL_BACKOFF_SCHEDULE[attempt]
                    attempt += 1
                    logger.warning("Local LLM transient error (%s); backing off %ds...", err_low[:80], wait_s)
                    self._sleep(wait_s)
                    continue
                raise

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> tuple[str, dict[str, int]]:
        choices = data.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()
        usage = data.get("usage") or {}
        tokens = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        }
        return content, tokens

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> tuple[str, dict[str, int], str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_chat_completions(payload)
        text, tokens = self._parse_response(data)
        return text, tokens, self.model

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
    ) -> tuple[BaseModel, dict[str, int], str]:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        enforced_system = (
            f"{system_prompt}\n\n"
            "BẮT BUỘC trả về duy nhất một đối tượng JSON hợp lệ tuân thủ chính xác JSON Schema sau "
            f"(không giải thích thêm):\n{schema_json}"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": enforced_system},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_chat_completions(payload)
        raw_text, tokens = self._parse_response(data)
        json_str = _extract_json_block(raw_text)
        parsed = schema.model_validate_json(json_str)
        return parsed, tokens, self.model


def create_llm(
    tier: Literal["fast", "strong"] = "fast",
    provider: str | None = None,
) -> Any:
    """Factory creating either ``ResilientGeminiLLM`` or ``OpenAICompatibleLLM`` via ``LLM_PROVIDER``."""
    load_dotenv()
    active_provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if active_provider in {"openai_compat", "ollama", "vllm", "lmstudio"}:
        default_url = (
            "http://localhost:11434/v1"
            if active_provider == "ollama"
            else (os.getenv("LOCAL_LLM_BASE_URL") or "http://localhost:8001/v1")
        )
        return OpenAICompatibleLLM(
            base_url=os.getenv("LOCAL_LLM_BASE_URL") or default_url,
            model=os.getenv("LOCAL_LLM_MODEL") or "qwen2.5:7b-instruct",
            api_key=os.getenv("LOCAL_LLM_API_KEY") or "local-key",
        )
    return ResilientGeminiLLM(tier=tier)
