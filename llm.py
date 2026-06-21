"""
Step 5 — LLM Integration
Two fully open-source-compatible backends:

  OllamaLLM  — runs models LOCALLY on your machine.
               Install: https://ollama.com
               Pull a model: ollama pull llama3.2:3b
               Supported models (any model in the Ollama library):
                 llama3.2:3b          ← 3 B params, very fast, runs on CPU
                 llama3.1:8b          ← 8 B params, best quality locally
                 mistral:7b           ← 7 B, excellent instruction following
                 phi3:mini            ← 3.8 B, Microsoft, very efficient
                 gemma2:2b            ← 2 B, Google, compact but capable

  GroqLLM    — cloud inference at very high speed (free tier available).
               Sign up: https://console.groq.com
               No GPU required on your end — Groq uses their own hardware.
               Supported models:
                 llama-3.1-8b-instant       ← fastest
                 llama-3.3-70b-versatile    ← most capable
                 mixtral-8x7b-32768         ← very long context (32k tokens)
"""

import json
import requests
from abc import ABC, abstractmethod
from typing import Iterator


# ──────────────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────────────

class BaseLLM(ABC):
    """Common interface for every LLM backend."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Return a complete response as a string."""

    @abstractmethod
    def stream(self, prompt: str, system_prompt: str = "") -> Iterator[str]:
        """Yield response tokens one at a time."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend is reachable/configured."""


# ──────────────────────────────────────────────────────────────────────────────
# Ollama — local open-source LLM runner
# ──────────────────────────────────────────────────────────────────────────────

class OllamaLLM(BaseLLM):
    """Local LLM via Ollama (https://ollama.com)."""

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """Ping the Ollama server."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        """Return names of models already pulled locally."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            data = r.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    # ------------------------------------------------------------------
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        r = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    def stream(self, prompt: str, system_prompt: str = "") -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=180,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if not data.get("done", False):
                    yield data["message"]["content"]


# ──────────────────────────────────────────────────────────────────────────────
# Groq — ultra-fast cloud inference (free tier)
# ──────────────────────────────────────────────────────────────────────────────

class GroqLLM(BaseLLM):
    """Cloud LLM via Groq API (https://console.groq.com — free tier available)."""

    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    AVAILABLE_MODELS = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ]

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def is_available(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        r = requests.post(
            self.API_URL, headers=self._headers(), json=payload, timeout=60
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def stream(self, prompt: str, system_prompt: str = "") -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        with requests.post(
            self.API_URL,
            headers=self._headers(),
            json=payload,
            stream=True,
            timeout=60,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith(b"data: "):
                    continue
                data_str = line[6:]
                if data_str == b"[DONE]":
                    break
                data = json.loads(data_str)
                delta = data["choices"][0]["delta"].get("content", "")
                if delta:
                    yield delta
