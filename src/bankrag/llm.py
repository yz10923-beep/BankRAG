"""The three model calls RAG needs: embed (local), rerank (DeepSeek), chat (DeepSeek).

- embed:  BAAI bge-small-zh-v1.5 run locally on CPU with sentence-transformers. No API, free.
- rerank: DeepSeek as a listwise LLM reranker: it sees the query and all candidates at
          once and returns them in order. No dedicated cross-encoder needed.
- chat:   DeepSeek through the OpenAI SDK (its API is OpenAI-compatible).
Every call is timed and API calls report tokens, so latency and cost are measurable.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from openai import (APIConnectionError, APITimeoutError, InternalServerError, OpenAI,
                    RateLimitError)

from .config import DEEPSEEK_BASE, SETTINGS


@dataclass
class Usage:
    """Running call / token / latency totals, printed at the end of a run."""

    calls: dict[str, int] = field(default_factory=dict)
    retries: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: dict[str, float] = field(default_factory=dict)

    def add(self, kind: str, secs: float, tin: int = 0, tout: int = 0) -> None:
        with _LOCK:  # graph branches call the models from several threads at once
            self.calls[kind] = self.calls.get(kind, 0) + 1
            self.seconds[kind] = self.seconds.get(kind, 0.0) + secs
            self.tokens_in += tin
            self.tokens_out += tout

    def summary(self) -> str:
        parts = [f"{k}: {n} calls, {self.seconds[k]:.1f}s" for k, n in self.calls.items()]
        retried = f" | retries {self.retries}" if self.retries else ""
        return ("; ".join(parts) + f" | API tokens in {self.tokens_in}, out {self.tokens_out}"
                + retried)


_LOCK = threading.Lock()
_ENCODE_LOCK = threading.Lock()  # one CPU encoder, shared by parallel branches
USAGE = Usage()


# --- embeddings (local) -----------------------------------------------------------------

@cache
def _encoder():
    from sentence_transformers import SentenceTransformer  # slow import; only when needed

    return SentenceTransformer(SETTINGS.embed_model, device="cpu")


def max_tokens() -> int:
    return _encoder().max_seq_length


def token_lengths(texts: list[str]) -> list[int]:
    tok = _encoder().tokenizer
    return [len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]]


def embed(texts: list[str], is_query: bool = False, batch: int = 32) -> np.ndarray:
    """L2-normalised float32 rows. bge-zh wants an instruction prefix on queries only
    (asymmetric retrieval: a short question vs. a long passage)."""
    if is_query:
        texts = [SETTINGS.query_instruction + t for t in texts]
    t0 = time.perf_counter()
    with _ENCODE_LOCK:
        vecs = _encoder().encode(texts, batch_size=batch, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 100, convert_to_numpy=True)
    USAGE.add("embed", time.perf_counter() - t0)
    return vecs.astype(np.float32)


# --- chat (DeepSeek) --------------------------------------------------------------------

@cache
def _deepseek() -> OpenAI:
    if not SETTINGS.deepseek_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill it in.")
    # max_retries=0: retries are done in chat() so they are visible and counted
    return OpenAI(api_key=SETTINGS.deepseek_key, base_url=DEEPSEEK_BASE, max_retries=0,
                  timeout=120)


# 503 "Service is too busy", 429, timeouts and dropped connections are the provider's
# problem, not the pipeline's: retry them. Anything else (400, 401) is a bug: fail at once.
TRANSIENT = (InternalServerError, RateLimitError, APITimeoutError, APIConnectionError)
MAX_ATTEMPTS = 6
BACKOFF_CAP_S = 60.0


def backoff_s(attempt: int) -> float:
    """2, 4, 8, 16, 32, 60 s, with jitter so parallel clients don't retry in lockstep."""
    return min(BACKOFF_CAP_S, 2.0 * 2**attempt) * random.uniform(0.8, 1.2)


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         json_mode: bool = False, kind: str = "chat") -> str:
    """One chat completion. Temperature 0 for repeatable evals."""
    kwargs: dict = {"model": model or SETTINGS.chat_model, "messages": messages,
                    "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    for attempt in range(MAX_ATTEMPTS):
        t0 = time.perf_counter()
        try:
            resp = _deepseek().chat.completions.create(**kwargs)
            break
        except TRANSIENT as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            wait = backoff_s(attempt)
            with _LOCK:
                USAGE.retries += 1
            print(f"  ! DeepSeek {type(e).__name__} ({kind}), retry {attempt + 1} in {wait:.0f}s",
                  file=sys.stderr)
            time.sleep(wait)
    # latency below is the successful attempt only; time spent waiting is counted in retries
    u = resp.usage
    USAGE.add(kind, time.perf_counter() - t0,
              u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
    return resp.choices[0].message.content or ""


# --- rerank (DeepSeek, listwise) --------------------------------------------------------

RERANK_SYSTEM = """你是检索结果排序器。给定一个问题和若干编号的候选段落，按"能否直接回答问题"从高到低排序。
包含问题所需具体数字或事实的段落排最前；只是主题相关但没有答案的排后面；无关的排最后。
只输出 JSON：{"ranking": [段落编号, ...]}，包含所有编号。"""


def parse_ranking(text: str, n: int) -> list[int]:
    """Turn the model's JSON into a full permutation of range(n). Bad, missing or duplicate
    ids are dropped and any candidate left out is appended in its original order, so a
    sloppy reply degrades to the hybrid order instead of losing candidates."""
    try:
        raw = json.loads(text[text.find("{") : text.rfind("}") + 1]).get("ranking", [])
    except (json.JSONDecodeError, AttributeError):
        raw = []
    seen: list[int] = []
    for x in raw:
        try:
            i = int(x) - 1  # the prompt numbers candidates from 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < n and i not in seen:
            seen.append(i)
    return seen + [i for i in range(n) if i not in seen]


def rerank(query: str, docs: list[str], top_n: int, max_chars: int = 600) -> list[tuple[int, float]]:
    """Returns (doc index, score), best first; score is 1/rank since an LLM gives no logits."""
    cands = "\n\n".join(f"[{i}] {d[:max_chars]}" for i, d in enumerate(docs, start=1))
    out = chat([{"role": "system", "content": RERANK_SYSTEM},
                {"role": "user", "content": f"【问题】{query}\n\n【候选段落】\n{cands}"}],
               model=SETTINGS.rerank_model, json_mode=True, kind="rerank")
    order = parse_ranking(out, len(docs))[:top_n]
    return [(i, 1.0 / r) for r, i in enumerate(order, start=1)]
