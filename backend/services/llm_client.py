"""Centralized Google Gemini LLM client with structured JSON output and safe fallback.

Features:
- Loads GEMINI_API_KEY and GEMINI_MODEL from environment / .env
- Default model: gemini-2.5-flash (configurable)
- JSON-mode structured output validated against a Pydantic BaseModel
- Retries once on transient errors or invalid JSON/schema output
- Enforces a 15-second HTTP timeout
- Never raises unhandled exceptions; returns LLMResponse(used_llm=False) on missing key or failure
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from backend.config import DEFAULT_LLM_MODEL, LLM_TIMEOUT_SECONDS, PROJECT_ROOT

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse(Generic[T]):
    """Container for an LLM structured generation call."""

    data: T | None
    used_llm: bool
    model: str
    error: str | None = None
    raw_text: str | None = None

    @property
    def heuristic_mode(self) -> bool:
        return not self.used_llm


def get_api_key(api_key: str | None = None) -> str:
    """Resolve the Gemini API key from argument or environment/.env."""
    if api_key and api_key.strip():
        return api_key.strip()
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key in ("", "your_gemini_api_key_here", "REPLACE_ME"):
        return ""
    return key


def get_default_model(model: str | None = None) -> str:
    """Resolve the Gemini model name."""
    if model and model.strip():
        return model.strip()
    return os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL).strip() or "gemini-2.5-flash"


def is_llm_available(api_key: str | None = None) -> bool:
    """Return True if a usable Gemini API key is configured."""
    return bool(get_api_key(api_key))


def _strip_code_fences(text: str) -> str:
    """Remove accidental markdown ```json ... ``` wrappers around JSON text."""
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s*```$", "", clean)
    return clean.strip()


def _call_gemini_api(
    *,
    api_key: str,
    model: str,
    prompt: str,
    schema: type[BaseModel],
    system_instruction: str | None = None,
    temperature: float = 0.3,
    timeout_seconds: float = LLM_TIMEOUT_SECONDS,
) -> str:
    """Invoke the Google GenAI SDK and return raw response text."""
    from google import genai
    from google.genai import types

    timeout_ms = max(1000, int(timeout_seconds * 1000))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )

    config_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": schema,
        "temperature": temperature,
    }
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("Empty response received from Gemini API.")
    return text


def generate_structured(
    *,
    prompt: str,
    schema: type[T],
    system_instruction: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.3,
    timeout_seconds: float = LLM_TIMEOUT_SECONDS,
    max_retries: int = 1,
) -> LLMResponse[T]:
    """Generate JSON output from Gemini, validate with Pydantic, and retry once on failure.

    Never raises exceptions: returns LLMResponse(data=None, used_llm=False, ...) on failure
    so callers can safely fall back to heuristic logic.
    """
    resolved_model = get_default_model(model)
    resolved_key = get_api_key(api_key)

    if not resolved_key:
        return LLMResponse(
            data=None,
            used_llm=False,
            model=resolved_model,
            error="GEMINI_API_KEY is not configured.",
        )

    last_error: str | None = None
    attempts = 1 + max(0, max_retries)

    for attempt in range(attempts):
        try:
            raw_text = _call_gemini_api(
                api_key=resolved_key,
                model=resolved_model,
                prompt=prompt,
                schema=schema,
                system_instruction=system_instruction,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )
            cleaned = _strip_code_fences(raw_text)
            payload = json.loads(cleaned)
            validated = schema.model_validate(payload)
            return LLMResponse(
                data=validated,
                used_llm=True,
                model=resolved_model,
                raw_text=raw_text,
            )
        except (ValidationError, json.JSONDecodeError, Exception) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Gemini structured call attempt %d/%d failed (%s): %s",
                attempt + 1,
                attempts,
                resolved_model,
                last_error,
            )

    return LLMResponse(
        data=None,
        used_llm=False,
        model=resolved_model,
        error=last_error or "Unknown LLM error",
    )
