"""Hybrid retrieval: BM25 + TF-IDF (+ optional dense vectors), fused with reciprocal rank
fusion and diversified with maximal marginal relevance."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .ingest import Chunk
from .text import tokenize

MODES = {
    "hybrid": "Hybrid (recommended)",
    "bm25": "Keyword (BM25)",
    "tfidf": "Phrase statistics (TF-IDF)",
    "semantic": "Semantic (dense vectors)",
}


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    cited: bool = False


class HybridIndex:
    RRF_K = 60

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._dirty = True
        self._embedder: Callable[[list[str]], np.ndarray] | None = None
        self._tokens: list[list[str]] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avgdl = 0.0
        self._tfidf = None
        self._matrix = None
        self._dense: np.ndarray | None = None

    # ---- corpus management -------------------------------------------------
    def next_cid(self) -> int:
        return max((c.cid for c in self.chunks), default=-1) + 1

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._dirty = True

    def remove_document(self, doc_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._dirty = True

    def clear(self) -> None:
        self.chunks = []
        self._dirty = True

    def set_embedder(self, embedder: Callable[[list[str]], np.ndarray] | None) -> None:
        if embedder is not self._embedder:
            self._embedder = embedder
            self._dirty = True

    @property
    def has_dense(self) -> bool:
        return self._embedder is not None

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- index construction ------------------------------------------------
    def _build(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tokens = [tokenize(c.index_text) for c in self.chunks]
        self._tf = [Counter(t) for t in self._tokens]
        self._df = Counter()
        for tf in self._tf:
            self._df.update(tf.keys())
        total = sum(len(t) for t in self._tokens)
        self._avgdl = total / len(self._tokens) if self._tokens else 0.0

        self._tfidf, self._matrix = None, None
        if any(self._tokens):
            self._tfidf = TfidfVectorizer(
                analyzer=lambda s: self._ngrams(tokenize(s)), sublinear_tf=True, norm="l2"
            )
            try:
                self._matrix = self._tfidf.fit_transform([c.index_text for c in self.chunks])
            except ValueError:
                self._tfidf, self._matrix = None, None

        self._dense = None
        if self._embedder is not None and self.chunks:
            self._dense = np.asarray(self._embedder([c.index_text for c in self.chunks]), dtype=np.float32)
        self._dirty = False

    @staticmethod
    def _ngrams(tokens: list[str]) -> list[str]:
        return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]

    # ---- individual rankers ------------------------------------------------
    def _bm25(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self.chunks)
        scores = np.zeros(n, dtype=np.float64)
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._tf):
                f = tf.get(term)
                if f:
                    dl = len(self._tokens[i])
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / (self._avgdl or 1)))
        return scores

    def _tfidf_scores(self, query: str) -> np.ndarray:
        if self._tfidf is None or self._matrix is None:
            return np.zeros(len(self.chunks))
        vec = self._tfidf.transform([query])
        return np.asarray((self._matrix @ vec.T).todense()).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._dense is None or self._embedder is None:
            return np.zeros(len(self.chunks))
        q = np.asarray(self._embedder([query]), dtype=np.float32)[0]
        return self._dense @ q

    # ---- public search -----------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid", diversity: float = 0.0) -> list[Hit]:
        if not self.chunks or not query.strip():
            return []
        if self._dirty:
            self._build()

        q_tokens = tokenize(query)
        raw: dict[str, np.ndarray] = {}
        if mode in ("hybrid", "bm25"):
            raw["bm25"] = self._bm25(q_tokens)
        if mode in ("hybrid", "tfidf"):
            raw["tfidf"] = self._tfidf_scores(query)
        if mode in ("hybrid", "semantic") and self._dense is not None:
            raw["semantic"] = self._dense_scores(query)

        pool = max(k * 4, 20)
        ranks: dict[str, dict[int, int]] = {}
        for name, scores in raw.items():
            floor = 0.0 if name != "semantic" else 0.15
            order = [int(i) for i in np.argsort(-scores)[:pool] if scores[i] > floor]
            ranks[name] = {idx: r + 1 for r, idx in enumerate(order)}

        fused: Counter = Counter()
        for rank_map in ranks.values():
            for idx, r in rank_map.items():
                fused[idx] += 1.0 / (self.RRF_K + r)
        if not fused:
            return []

        candidates = [idx for idx, _ in fused.most_common(pool)]
        selected = self._mmr(candidates, fused, k, diversity) if diversity > 0 else candidates[:k]

        hits = []
        for idx in selected:
            hits.append(
                Hit(
                    chunk=self.chunks[idx],
                    score=fused[idx],
                    ranks={n: m[idx] for n, m in ranks.items() if idx in m},
                    scores={n: float(s[idx]) for n, s in raw.items()},
                )
            )
        return hits

    def max_fused(self, mode: str) -> float:
        rankers = 3 if (mode == "hybrid" and self.has_dense) else 2 if mode == "hybrid" else 1
        return rankers / (self.RRF_K + 1)

    def _mmr(self, candidates: list[int], fused: Counter, k: int, diversity: float) -> list[int]:
        """Maximal marginal relevance: trade relevance against similarity to already chosen passages."""
        lam = 1.0 - min(max(diversity, 0.0), 1.0)
        top = max(fused[i] for i in candidates) or 1.0
        if self._dense is not None:
            vectors = self._dense[candidates]
        elif self._matrix is not None:
            vectors = self._matrix[candidates].toarray()
        else:
            return candidates[:k]
        sim = vectors @ vectors.T
        remaining = list(range(len(candidates)))
        chosen: list[int] = []
        while remaining and len(chosen) < k:
            best, best_val = None, -1e9
            for r in remaining:
                redundancy = max((sim[r][c] for c in chosen), default=0.0)
                val = lam * (fused[candidates[r]] / top) - (1 - lam) * redundancy
                if val > best_val:
                    best, best_val = r, val
            chosen.append(best)
            remaining.remove(best)
        return [candidates[c] for c in chosen]
