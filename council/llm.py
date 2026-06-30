"""Thin Ollama client + a deterministic fake for tests + robust JSON extraction.

The whole council is normal Python control flow; this module is only a convenient client and
message abstraction (no LangGraph/agents/memory). Every call is stateless: the caller passes
the full message list, nothing is retained between calls -> agent contexts are separated.
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable

Message = dict          # {"role": "system"|"user"|"assistant", "content": str}
ChatFn = Callable[..., str]   # chat(messages, *, temperature, seed) -> str


def get_base_url() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def _to_lc(messages: list[Message]):
    """Convert role/content dicts (or (role, content) tuples) to LangChain messages."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    mapping = {"system": SystemMessage, "user": HumanMessage,
               "human": HumanMessage, "assistant": AIMessage, "ai": AIMessage}
    out = []
    for m in messages:
        role, content = (m["role"], m["content"]) if isinstance(m, dict) else (m[0], m[1])
        out.append(mapping[role](content=content))
    return out


class OllamaChat:
    """Stateless wrapper around langchain_ollama.ChatOllama (imported lazily).

    ``num_ctx`` / ``num_gpu`` / ``keep_alive`` are load-time options. Sending them consistently
    means every call reuses the SAME resident model instance (important under Docker-Desktop
    WSL2, where a reload can flakily fall back to CPU). num_gpu=99 forces full GPU offload;
    keep_alive=-1 keeps the model resident.
    """

    def __init__(self, model: str, base_url: str | None = None, *, num_ctx: int | None = None,
                 num_gpu: int | None = None, keep_alive=None, num_predict: int | None = None,
                 think: bool | None = None):
        self.model = model
        self.base_url = base_url or get_base_url()
        self.num_ctx = num_ctx
        self.num_gpu = num_gpu
        self.keep_alive = keep_alive
        self.num_predict = num_predict
        self.think = think
        self._cache: dict = {}

    def _client_kwargs(self, temperature: float, seed: int | None) -> dict:
        kwargs = dict(model=self.model, base_url=self.base_url, temperature=temperature)
        if seed is not None:
            kwargs["seed"] = seed
        if self.num_ctx is not None:
            kwargs["num_ctx"] = self.num_ctx
        if self.num_gpu is not None:
            kwargs["num_gpu"] = self.num_gpu
        if self.keep_alive is not None:
            kwargs["keep_alive"] = self.keep_alive
        if self.num_predict is not None:
            kwargs["num_predict"] = self.num_predict
        if self.think is not None:
            # LangChain ChatOllama uses `reasoning` which maps to top-level `think`
            # in the Ollama API. Passing it inside `options` as `think` is silently ignored.
            kwargs["reasoning"] = self.think
        return kwargs

    def _client(self, temperature: float, seed: int | None):
        key = (round(temperature, 6), seed)
        llm = self._cache.get(key)
        if llm is None:
            from langchain_ollama import ChatOllama

            llm = ChatOllama(**self._client_kwargs(temperature, seed))
            self._cache[key] = llm
        return llm

    def chat(self, messages: list[Message], *, temperature: float = 0.1,
             seed: int | None = None) -> str:
        resp = self._client(temperature, seed).invoke(_to_lc(messages))
        return resp.content if hasattr(resp, "content") else str(resp)


class OpenAIChat:
    """Stateless wrapper around an OpenAI-compatible chat endpoint (llama.cpp ``llama-server`` or
    vLLM), via ``langchain_openai.ChatOpenAI``. Used for the fine-tuned model: this Ollama build
    cannot serve the qwen3.5 arch, so the merged Q4_K_M GGUF is served by llama-server instead.
    Same ``chat(messages, temperature, seed) -> str`` contract as :class:`OllamaChat`."""

    def __init__(self, model: str, base_url: str, *, api_key: str = "sk-noauth",
                 num_predict: int | None = None, **_ignored):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.num_predict = num_predict
        self._cache: dict = {}

    def _client(self, temperature: float, seed: int | None):
        key = (round(temperature, 6), seed)
        llm = self._cache.get(key)
        if llm is None:
            from langchain_openai import ChatOpenAI

            kwargs = dict(model=self.model, base_url=self.base_url, api_key=self.api_key,
                          temperature=temperature)
            if seed is not None:
                kwargs["seed"] = seed
            if self.num_predict is not None:
                kwargs["max_tokens"] = self.num_predict
            llm = ChatOpenAI(**kwargs)
            self._cache[key] = llm
        return llm

    def chat(self, messages: list[Message], *, temperature: float = 0.1,
             seed: int | None = None) -> str:
        resp = self._client(temperature, seed).invoke(_to_lc(messages))
        return resp.content if hasattr(resp, "content") else str(resp)


def make_chat(cfg: dict):
    """Build the chat client for a run config. ``backend: openai`` selects an OpenAI-compatible
    server (llama-server/vLLM) at ``base_url``; anything else (default) uses Ollama."""
    backend = str(cfg.get("backend", "ollama")).lower()
    if backend == "openai":
        return OpenAIChat(
            cfg["model"],
            base_url=cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL",
                                                           "http://localhost:8000/v1"),
            api_key=cfg.get("api_key") or os.environ.get("OPENAI_API_KEY", "sk-noauth"),
            num_predict=cfg.get("num_predict"),
        )
    return OllamaChat(cfg["model"], num_ctx=cfg.get("num_ctx"), num_gpu=cfg.get("num_gpu"),
                      keep_alive=cfg.get("keep_alive"), num_predict=cfg.get("num_predict"),
                      think=cfg.get("think"))


class FakeChat:
    """Deterministic chat for tests. ``responder`` is either a callable
    ``(messages, temperature, seed) -> str`` or a list of canned responses consumed in order.
    Records every call in ``self.calls`` for assertions."""

    def __init__(self, responder):
        self._responder = responder
        self._queue = list(responder) if isinstance(responder, (list, tuple)) else None
        self.calls: list[dict] = []

    def chat(self, messages: list[Message], *, temperature: float = 0.1,
             seed: int | None = None) -> str:
        self.calls.append({"messages": messages, "temperature": temperature, "seed": seed})
        if self._queue is not None:
            if not self._queue:
                raise AssertionError("FakeChat ran out of canned responses")
            return self._queue.pop(0)
        return self._responder(messages, temperature, seed)


# --------------------------------------------------------------- JSON parsing

_THINK_BLOCK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove closed <think>/<thinking>/<reasoning> blocks (common reasoning-model wrappers)."""
    return _THINK_BLOCK_RE.sub("", text)


def _json_objects(text: str) -> list[dict]:
    """Every top-level JSON object in the text, in order. Uses the JSON decoder itself, so
    braces inside string literals (e.g. a `simulate { ... }` correction) do not confuse it."""
    decoder = json.JSONDecoder()
    objects, i, n = [], 0, len(text)
    while i < n:
        if text[i] == "{":
            try:
                obj, end = decoder.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            if isinstance(obj, dict):
                objects.append(obj)
            i = end
        else:
            i += 1
    return objects


def extract_json(text: str) -> dict | None:
    """Best-effort extraction of a single JSON object from an LLM response.

    Tolerates reasoning blocks, prose around the JSON, ```json fences, and braces inside
    string values. When several objects appear, the LAST one wins (the final answer). Returns
    None if nothing parseable is found.
    """
    if not text:
        return None
    cleaned = strip_think(text)
    m = _FENCE_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    objects = _json_objects(cleaned)
    if objects:
        return objects[-1]
    try:
        obj = json.loads(cleaned.strip())
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        return None
    return None
