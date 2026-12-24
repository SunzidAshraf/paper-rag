"""Talk to a language model. Works with any service that copies OpenAI's chat format (Groq, Gemini and others)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import requests

DEFAULT_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LlmError(RuntimeError):
    """The language model could not answer. The message is safe to show on screen."""


@dataclass(frozen=True)
class ChatModel:
    api_key: str = field(repr=False)  # never printed, even in an error report
    url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL

    @classmethod
    def from_settings(cls, settings: Mapping[str, str] | None = None) -> ChatModel | None:
        """Read LLM_API_KEY, LLM_URL and LLM_MODEL. Returns None when there is no key."""
        values = os.environ if settings is None else settings
        key = values.get("LLM_API_KEY", "").strip()
        if not key:
            return None
        url = values.get("LLM_URL", "").strip() or DEFAULT_URL
        return cls(key, url.rstrip("/"), values.get("LLM_MODEL", "").strip() or DEFAULT_MODEL)

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        try:
            response = requests.post(
                f"{self.url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=60,
            )
        except requests.RequestException as error:
            raise LlmError("The language model could not be reached. Check your internet connection.") from error
        if response.status_code in (401, 403):
            raise LlmError("The API key was not accepted.")
        if response.status_code == 429:
            raise LlmError("The free limit was reached. Wait a minute and try again.")
        if response.status_code == 404:
            raise LlmError(f"The model '{self.model}' was not found. Set LLM_MODEL to one your provider offers.")
        if not response.ok:
            raise LlmError(f"The language model returned an error (code {response.status_code}).")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LlmError("The language model sent a reply that could not be read.") from error
        if not isinstance(content, str) or not content.strip():
            raise LlmError("The language model sent an empty reply.")
        return content.strip()
