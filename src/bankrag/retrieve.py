"""Index building and the four retrievers under test: bm25, dense, hybrid (RRF), rerank.

rerank = hybrid top-`pool` candidates, reordered by DeepSeek as a listwise LLM reranker."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import llm
from .bm25 import BM25, tokenize
from .chunking import CHUNKERS, Chunk, load_chunks, save_chunks
from .config import SETTINGS
from .ingest import load_pages

MODES = ("bm25", "dense", "hybrid", "rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float


# --- building ---------------------------------------------------------------------------

def _key(text: str) -> str:
    return hashlib.sha1(f"{SETTINGS.embed_model}|{text}".encode()).hexdigest()


def embed_cached(texts: list[str], cache_path: Path) -> np.ndarray:
    """Embed with an on-disk cache keyed by text hash: re-chunking only pays for new chunks."""
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        z = np.load(cache_path)
        cache = dict(zip(z["keys"].tolist(), z["vecs"], strict=True))
    keys = [_key(t) for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        print(f"  embedding {len(todo)} new chunks ({len(texts) - len(todo)} cached)")
        vecs = llm.embed([texts[i] for i in todo])
        for i, v in zip(todo, vecs, strict=True):
            cache[keys[i]] = v
        np.savez(cache_path, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))
    return np.stack([cache[k] for k in keys]).astype(np.float32)


def build_index(chunker: str, **kw) -> Path:
    pages = load_pages(SETTINGS.index_dir / "pages.jsonl")
    chunks = CHUNKERS[chunker](pages, **kw)
    out = SETTINGS.index_dir / chunker
    save_chunks(chunks, out / "chunks.jsonl")
    lens = [len(c.text) for c in chunks]
    print(f"  {len(chunks)} chunks, chars mean {np.mean(lens):.0f} / max {max(lens)}")
    toks, limit = llm.token_lengths([c.text for c in chunks]), llm.max_tokens()
    over = sum(t > limit for t in toks)
    # the encoder silently drops everything past its limit; report it instead of hiding it
    print(f"  tokens mean {np.mean(toks):.0f}, {over} chunks ({over / len(toks):.1%}) "
          f"over the {limit}-token limit and truncated for the dense index")
    vecs = embed_cached([c.text for c in chunks], SETTINGS.index_dir / "embed_cache.npz")
    np.save(out / "vecs.npy", vecs)
    (out / "meta.json").write_text(json.dumps({"chunker": chunker, "params": kw,
                                               "embed_model": SETTINGS.embed_model}))
    return out


# --- searching --------------------------------------------------------------------------

def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: sum of 1/(k + rank). Uses ranks only, so BM25 scores and
    cosine similarities never need to be put on the same scale."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(self, chunker: str = "section") -> None:
        d = SETTINGS.index_dir / chunker
        if not (d / "chunks.jsonl").exists():
            raise SystemExit(f"No index for '{chunker}'. Run: bankrag index --chunker {chunker}")
        self.chunks = load_chunks(d / "chunks.jsonl")
        self.vecs = np.load(d / "vecs.npy")
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self._qvec_cache: dict[str, np.ndarray] = {}

    def _allowed(self, doc_filter: str | None) -> np.ndarray:
        if not doc_filter:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([doc_filter in c.doc for c in self.chunks])

    def _rank(self, scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [int(i) for i in top if np.isfinite(scores[i])]

    def _qvec(self, q: str) -> np.ndarray:
        if q not in self._qvec_cache:
            self._qvec_cache[q] = llm.embed([q], is_query=True)[0]
        return self._qvec_cache[q]

    def search(self, query: str, mode: str = "rerank", k: int = 10,
               doc_filter: str | None = None, pool: int = 20) -> list[Hit]:
        mask = self._allowed(doc_filter)
        if mode == "bm25":
            s = np.asarray(self.bm25.scores(tokenize(query)))
            return [Hit(self.chunks[i], float(s[i])) for i in self._rank(s, mask, k)]
        if mode == "dense":
            s = self.vecs @ self._qvec(query)
            return [Hit(self.chunks[i], float(s[i])) for i in self._rank(s, mask, k)]

        # hybrid: fuse the top-`pool` of each retriever
        sb = np.asarray(self.bm25.scores(tokenize(query)))
        sd = self.vecs @ self._qvec(query)
        fused = rrf([self._rank(sb, mask, pool), self._rank(sd, mask, pool)])
        order = sorted(fused, key=fused.get, reverse=True)
        if mode == "hybrid":
            return [Hit(self.chunks[i], fused[i]) for i in order[:k]]
        if mode == "rerank":
            cand = order[:pool]
            ranked = llm.rerank(query, [self.chunks[i].display for i in cand], top_n=k)
            return [Hit(self.chunks[cand[j]], s) for j, s in ranked]
        raise ValueError(f"mode must be one of {MODES}")
