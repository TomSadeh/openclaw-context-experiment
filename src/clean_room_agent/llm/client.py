"""LLM client for Ollama HTTP transport.

LLMClient is the raw transport layer.  LoggedLLMClient wraps it and records
every call for the traceability chain — use LoggedLLMClient in all production
code so that LLM I/O logging cannot be forgotten.
"""

import re
import sys
import time
from dataclasses import dataclass

import httpx

from clean_room_agent.token_estimation import CHARS_PER_TOKEN_CONSERVATIVE

# Safety margin subtracted from dynamic num_predict to avoid tokenizer
# estimation errors pushing us over the context window.  Tunable.
OUTPUT_MARGIN_TOKENS = 256


@dataclass
class ModelConfig:
    model: str
    base_url: str
    max_tokens: int
    provider: str = "ollama"
    temperature: float = 0.0
    # max_tokens is the minimum reserved output budget.  Upstream budget
    # planning (scope, precision, assembly, prompts) uses it to decide how
    # much input to assemble: available_input = context_window - max_tokens.
    # At call time, the actual num_predict is computed dynamically:
    #   num_predict = context_window - input_tokens - OUTPUT_MARGIN_TOKENS
    # so the model always gets the full remaining space.
    context_window: int = 32768
    # Whether to enable thinking mode.  When False (default), the Ollama
    # payload includes "think": false so models like Qwen3.5 don't waste
    # output budget on <think> tokens.  When True, thinking tokens are
    # generated and stripped via strip_thinking() for traceability logging.
    thinking: bool = False
    # Phase 4: internal base model checkpoint version (e.g., "0.6b-4k-base-v1").
    # Distinguishes fine-tune iterations and architecture (AR vs diffusion)
    # beyond the provider's model tag. None means unversioned (pre-Phase 4).
    model_version: str | None = None
    # Phase 4: per-task LoRA adapter identifier (e.g., "scope-v1").
    # None means base model without adapter.
    adapter: str | None = None

    def __post_init__(self):
        if self.max_tokens >= self.context_window:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must be < "
                f"context_window ({self.context_window})"
            )


@dataclass
class LLMResponse:
    text: str
    thinking: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int


def strip_thinking(raw_text: str) -> tuple[str, str | None]:
    """Strip outermost <think>...</think> block from thinking-model output.

    Uses find()/rfind() to extract the outermost block.  Unclosed <think>
    tags are treated as if the tag extends to end-of-string (fail-fast:
    thinking content never leaks into the response text).

    Returns (clean_text, thinking_content_or_None).
    """
    open_idx = raw_text.find("<think>")
    if open_idx == -1:
        return raw_text, None

    content_start = open_idx + len("<think>")
    close_idx = raw_text.rfind("</think>")

    if close_idx == -1 or close_idx < content_start:
        # Unclosed tag: everything after <think> is thinking content
        thinking = raw_text[content_start:].strip()
        clean = raw_text[:open_idx].strip()
    else:
        thinking = raw_text[content_start:close_idx].strip()
        clean = (raw_text[:open_idx] + raw_text[close_idx + len("</think>"):]).strip()

    return clean, thinking or None


class LLMClient:
    """Thin transport layer for Ollama's /api/generate endpoint."""

    def __init__(self, config: ModelConfig):
        self.config = config
        if config.provider != "ollama":
            raise RuntimeError(
                f"LLM provider '{config.provider}' is not implemented in this MVP client."
            )
        self._http = httpx.Client(timeout=300.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._http.close()

    def __del__(self):
        # Best-effort cleanup for non-context-manager usage.  The primary
        # cleanup path is __exit__.  In __del__, the interpreter may be
        # shutting down (modules set to None), so we avoid raising here.
        try:
            self._http.close()
        except (OSError, AttributeError, TypeError) as e:
            if getattr(sys, "stderr", None) is not None:
                sys.stderr.write(f"LLMClient.__del__ cleanup failed: {e}\n")

    def complete(self, prompt: str, system: str | None = None, *, max_tokens: int | None = None) -> LLMResponse:
        """Send a completion request to Ollama. Fail-fast, no retry.

        max_tokens overrides self.config.max_tokens for this call only.
        Use it for micro-stages that need far less output budget than the
        global default (e.g. scaffold binary stages needing ~50 tokens).
        """
        effective_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        # R3: Budget-validate input before sending
        # Conservative estimate to avoid undercounting (matches batch sizing)
        input_tokens = (len(prompt) + (len(system) if system else 0)) // CHARS_PER_TOKEN_CONSERVATIVE
        available = self.config.context_window - effective_max_tokens
        if input_tokens > available:
            raise ValueError(
                f"Input too large for model context window: ~{input_tokens} tokens "
                f"estimated, but only {available} tokens available "
                f"(context_window={self.config.context_window}, "
                f"max_tokens={effective_max_tokens}). "
                f"Batch or pre-filter the input."
            )

        # Dynamic output budget: capped to effective_max_tokens to prevent runaway generation
        # T69: Clamp to positive to prevent Ollama rejection on estimation error
        remaining = self.config.context_window - input_tokens - OUTPUT_MARGIN_TOKENS
        num_predict = max(1, min(remaining, effective_max_tokens))

        url = f"{self.config.base_url}/api/generate"
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "think": self.config.thinking,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": num_predict,
            },
        }
        if system:
            payload["system"] = system

        start = time.monotonic()
        response = self._http.post(url, json=payload)
        response.raise_for_status()
        elapsed_ms = int((time.monotonic() - start) * 1000)

        data = response.json()
        if "response" not in data:
            raise RuntimeError(
                f"Ollama response missing 'response' field. Keys: {list(data.keys())}"
            )

        raw_text = data["response"]
        clean_text, thinking = strip_thinking(raw_text)
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        if prompt_tokens is None or completion_tokens is None:
            raise RuntimeError(
                "Ollama response missing token counts "
                "('prompt_eval_count' and/or 'eval_count'). "
                f"Keys: {list(data.keys())}"
            )
        if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
            raise RuntimeError(
                "Ollama token counts must be integers. "
                f"Got prompt_eval_count={type(prompt_tokens).__name__}, "
                f"eval_count={type(completion_tokens).__name__}."
            )

        return LLMResponse(
            text=clean_text,
            thinking=thinking,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
        )


class LoggedLLMClient:
    """LLM client that records all calls for the traceability chain.

    Wraps LLMClient and captures full I/O for every call.  Use this in all
    production code paths — retrieval stages, enrichment, Phase 3 execute
    stages — so that logging is automatic and cannot be forgotten.

    After a batch of calls, use ``flush()`` to retrieve and clear the
    accumulated call records, then write them to the raw DB.
    """

    def __init__(self, config: ModelConfig):
        self._client = LLMClient(config)
        self.calls: list[dict] = []

    @property
    def config(self) -> ModelConfig:
        return self._client.config

    def complete(self, prompt: str, system: str | None = None, *, sub_stage: str | None = None, max_tokens: int | None = None) -> LLMResponse:
        """Send a completion request and record the full I/O.

        Failed calls are recorded with error info for traceability (T70),
        then the exception is re-raised.
        """
        start = time.monotonic()
        try:
            response = self._client.complete(prompt, system=system, max_tokens=max_tokens)
        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
            elapsed = int((time.monotonic() - start) * 1000)
            self.calls.append({
                "prompt": prompt,
                "system": system,
                "response": f"[ERROR] {type(e).__name__}: {e}",
                "thinking": "",
                "prompt_tokens": None,
                "completion_tokens": None,
                "elapsed_ms": elapsed,
                "error": str(e),
                "sub_stage": sub_stage,
            })
            raise
        elapsed = int((time.monotonic() - start) * 1000)
        record: dict = {
            "prompt": prompt,
            "system": system,
            "response": response.text,
            "thinking": response.thinking or "",
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "elapsed_ms": elapsed,
            "error": "",
            "sub_stage": sub_stage,
        }
        self.calls.append(record)
        return response

    def flush(self) -> list[dict]:
        """Return and clear accumulated call records."""
        calls = self.calls
        self.calls = []
        return calls

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class EnvironmentLLMClient:
    """Wraps a LoggedLLMClient to auto-prepend environment brief to every prompt.

    The logged prompt includes the brief (traceability).  Budget validation
    accounts for it (it's part of the total prompt size sent to LLMClient).

    All attributes not explicitly defined here (config, flush, close, etc.)
    are delegated to the inner client via __getattr__.  __enter__/__exit__
    are explicit because Python's dunder dispatch bypasses __getattr__.
    """

    def __init__(self, inner: LoggedLLMClient, environment_brief: str):
        self._inner = inner
        self._brief = environment_brief

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def complete(self, prompt: str, system: str | None = None, *, sub_stage: str | None = None, max_tokens: int | None = None) -> LLMResponse:
        enriched = f"{self._brief}\n\n{prompt}" if self._brief else prompt
        return self._inner.complete(enriched, system=system, sub_stage=sub_stage, max_tokens=max_tokens)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._inner.close()
