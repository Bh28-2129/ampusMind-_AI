"""
Local Ollama LLM client.
Strictly communicates with http://127.0.0.1:11434 — NEVER calls cloud APIs.
Enforces the < 4 billion parameter limit on selected models.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

from src.config import (
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_TEMPERATURE,
    FALLBACK_LLM_MODELS,
    MAX_MODEL_PARAMS_BILLIONS,
    OLLAMA_BASE_URL,
    OLLAMA_REQUEST_TIMEOUT,
    PRIMARY_LLM_MODEL,
)

logger = logging.getLogger(__name__)


@dataclass
class LLMGenerationResult:
    """Output and performance metrics from a single local Ollama generation call."""
    text: str
    model: str
    total_time_sec: float
    load_duration_sec: float
    prompt_eval_duration_sec: float
    eval_duration_sec: float
    prompt_eval_count: int
    eval_count: int
    tokens_per_sec: float


def estimate_param_count_billions(model_name: str, details: Optional[dict] = None) -> Optional[float]:
    """
    Parse parameter count in billions from Ollama model details or model tag string.
    Example: '3.1B' -> 3.1, 'qwen2.5:3b-instruct' -> 3.0, 'phi3.5:3.8b' -> 3.8
    """
    if details and isinstance(details, dict):
        param_str = str(details.get("parameter_size", "")).strip().upper()
        match = re.search(r"(\d+(?:\.\d+)?)\s*([BM])", param_str)
        if match:
            val = float(match.group(1))
            unit = match.group(2)
            return val if unit == "B" else val / 1000.0

    # Fallback: inspect tag name
    name_low = (model_name or "").lower()
    match = re.search(r"[:\-_](\d+(?:\.\d+)?)b(?:\b|[\-_])", name_low)
    if match:
        return float(match.group(1))
    if "mini" in name_low and "phi3" in name_low:
        return 3.8
    return None


class LocalOllamaClient:
    """Client for interacting with a locally running Ollama daemon."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model_name: str = PRIMARY_LLM_MODEL,
        timeout: int = OLLAMA_REQUEST_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

        # Guardrail: prevent accidentally pointing to any remote host
        if not any(
            h in self.base_url for h in ("127.0.0.1", "localhost", "[::1]")
        ):
            raise ValueError(
                f"Security policy violation: Ollama base URL must be localhost, got {self.base_url}"
            )

    def check_status(self) -> Dict:
        """
        Inspect whether Ollama is reachable, list local models, and verify model eligibility.
        Never raises on connection failure so the UI can show clean setup instructions.
        """
        status = {
            "ollama_running": False,
            "base_url": self.base_url,
            "installed_models": [],
            "eligible_models_under_4b": [],
            "selected_model": self.model_name,
            "selected_model_available": False,
            "selected_model_params_b": None,
            "error": None,
        }
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", [])
            status["ollama_running"] = True

            installed_names: List[str] = []
            eligible: List[str] = []
            for m in models:
                name = m.get("name", "")
                details = m.get("details", {})
                params_b = estimate_param_count_billions(name, details)
                installed_names.append(name)
                if params_b is None or params_b < MAX_MODEL_PARAMS_BILLIONS:
                    eligible.append(name)
                if name == self.model_name or name.startswith(self.model_name + ":"):
                    status["selected_model_available"] = True
                    status["selected_model_params_b"] = params_b

            status["installed_models"] = installed_names
            status["eligible_models_under_4b"] = eligible
        except requests.exceptions.ConnectionError:
            status["error"] = (
                "Ollama server is not running on http://127.0.0.1:11434. "
                "Start it with `ollama serve` or launch the Ollama desktop app."
            )
        except Exception as exc:
            status["error"] = f"Could not query Ollama: {exc}"
        return status

    def is_available(self) -> bool:
        return self.check_status()["ollama_running"]

    def resolve_best_local_model(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Return (chosen_model_name, warning_or_none).
        Prefers PRIMARY_LLM_MODEL, then FALLBACK_LLM_MODELS (all < 4B), never cloud models.
        """
        status = self.check_status()
        if not status["ollama_running"]:
            return None, status["error"]

        installed = status["installed_models"]
        if not installed:
            return None, (
                "Ollama is running, but no models are downloaded yet. "
                f"Run: `ollama pull {PRIMARY_LLM_MODEL}`"
            )

        # Match exact requested model first
        for m in installed:
            if m == self.model_name or m == f"{self.model_name}:latest":
                return m, None

        # Match prefix (e.g., qwen2.5:3b-instruct-q4_K_M)
        for m in installed:
            if m.startswith(self.model_name):
                return m, None

        # Try documented <4B fallbacks
        for candidate in FALLBACK_LLM_MODELS:
            for m in installed:
                if m == candidate or m.startswith(candidate):
                    return m, f"Primary model '{self.model_name}' not found; using local <4B fallback '{m}'."

        # Finally pick any installed model verified <4B
        eligible = status["eligible_models_under_4b"]
        if eligible:
            return eligible[0], f"Using locally installed <4B model '{eligible[0]}'."

        return None, (
            f"No eligible local model under {MAX_MODEL_PARAMS_BILLIONS:.0f}B parameters found. "
            f"Installed: {installed}. Run: `ollama pull {PRIMARY_LLM_MODEL}`"
        )

    def warm_up(self, model_name: Optional[str] = None) -> float:
        """
        Pre-load the model into memory/VRAM without generating long output.
        Returns model load time in seconds.
        """
        target = model_name or self.model_name
        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": target,
                "prompt": "Hello",
                "stream": False,
                "keep_alive": "15m",
                "options": {"num_predict": 1, "num_ctx": DEFAULT_NUM_CTX},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        load_ns = data.get("load_duration", 0) or 0
        elapsed = load_ns / 1e9 if load_ns > 0 else (time.perf_counter() - t0)
        logger.info("Warmed up model '%s' in %.2fs", target, elapsed)
        return elapsed

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        model_name: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
    ) -> LLMGenerationResult:
        """Generate a grounded answer strictly via local Ollama /api/generate."""
        target = model_name or self.model_name
        payload = {
            "model": target,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
            },
        }

        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        wall_time = time.perf_counter() - t0
        data = resp.json()

        load_sec = (data.get("load_duration", 0) or 0) / 1e9
        prompt_eval_sec = (data.get("prompt_eval_duration", 0) or 0) / 1e9
        eval_sec = (data.get("eval_duration", 0) or 0) / 1e9
        prompt_eval_count = int(data.get("prompt_eval_count", 0) or 0)
        eval_count = int(data.get("eval_count", 0) or 0)
        tps = (eval_count / eval_sec) if eval_sec > 0 else 0.0

        return LLMGenerationResult(
            text=(data.get("response", "") or "").strip(),
            model=target,
            total_time_sec=wall_time,
            load_duration_sec=load_sec,
            prompt_eval_duration_sec=prompt_eval_sec,
            eval_duration_sec=eval_sec,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            tokens_per_sec=round(tps, 2),
        )
