"""A minimal client for the Ollama chat API."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not DEFAULT_BASE_URL.startswith("http"):
    DEFAULT_BASE_URL = "http://" + DEFAULT_BASE_URL

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        num_ctx: int = 16384,
        think: bool = False,
        timeout: float = 600.0,
        seed: int | None = 0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.think = think
        self.seed = seed
        self._http = httpx.Client(timeout=timeout)

    def chat(
        self,
        messages: list[dict],
        stop: list[str] | None = None,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        options: dict = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.seed is not None:
            options["seed"] = self.seed
        if stop:
            options["stop"] = stop
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        # Only send `think` to models that understand it; older models reject it.
        if self.think is not None:
            body["think"] = self.think
        if json_schema is not None:
            body["format"] = json_schema

        start = time.time()
        try:
            r = self._http.post(f"{self.base_url}/api/chat", json=body)
            if r.status_code == 400 and "think" in r.text and "think" in body:
                body.pop("think")
                r = self._http.post(f"{self.base_url}/api/chat", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        data = r.json()
        content = _THINK_RE.sub("", data.get("message", {}).get("content", "")).strip()
        return LLMResponse(
            content=content,
            prompt_tokens=data.get("prompt_eval_count", 0) or 0,
            completion_tokens=data.get("eval_count", 0) or 0,
            seconds=time.time() - start,
        )

    def ping(self) -> None:
        """Fail fast with a clear message if Ollama or the model is missing."""
        try:
            tags = self._http.get(f"{self.base_url}/api/tags", timeout=5).json()
        except httpx.HTTPError as e:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}. Start it with `ollama serve`."
            ) from e
        names = {m["name"] for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LLMError(
                f"Model {self.model!r} is not pulled. Run `ollama pull {self.model}`."
            )
