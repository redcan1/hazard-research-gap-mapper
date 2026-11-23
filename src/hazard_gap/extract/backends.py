"""LLM backends. Each returns raw JSON text for one abstract; validation happens in run.py.

Only Ollama (free, local) is implemented. A paid backend (Anthropic/OpenAI) can be added behind
the same ``Backend`` protocol, but don't run one without the user's explicit OK.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

import requests

from .prompts import SYSTEM_PROMPT, user_prompt
from .schema import Extraction


class Backend(Protocol):
    model: str

    def complete(self, title: str, abstract: str) -> str: ...


@dataclass
class OllamaBackend:
    model: str = "qwen2.5:7b"
    host: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    num_ctx: int = 4096
    # Normal outputs are ~150-300 tokens. The cap stops runaway generation (one abstract hung the
    # first full run until the read timeout); a truncated reply fails validation and is retried.
    num_predict: int = 768
    timeout: float = 180.0
    session: requests.Session = field(default_factory=requests.Session)

    def complete(self, title: str, abstract: str) -> str:
        resp = self.session.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt(title, abstract)},
                ],
                "format": Extraction.model_json_schema(),  # Ollama structured output
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.num_predict,
                },
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
