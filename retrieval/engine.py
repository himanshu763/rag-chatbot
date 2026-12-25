"""
Hybrid retrieval engine combining:
  1. Vector search (cosine similarity via ChromaDB)
  2. BM25 keyword search (exact term matching)
  3. Reciprocal Rank Fusion to merge both
  4. Cross-encoder reranking for final precision

Every function takes a `brand`; each brand has its own collection and BM25 index.
Final results carry `relevance`: the absolute cosine similarity between the query
and the chunk, used by the orchestrator to judge confidence.
"""
from __future__ import annotations
import logging
import math
import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from config import settings
from ingestion.pipeline import get_embeddings, get_collection, normalize_brand

logger = logging.getLogger(__name__)

WORD_RE = re.compile(r"\w+")


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    parent_text: str | None = None
    relevance: float | None = None   # cosine similarity query↔chunk (0-1), absolute


# ── Vector search ────────────────────────────────────────────────────────────
def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def vector_search(
    query: str,
    top_k: int = 10,
    where: dict | None = None,
    brand: str | None = None,
    qvec: list[float] | None = None,
) -> list[SearchResult]:
    if qvec is None:
        qvec = get_embeddings([query])[0]
    col = get_collection(brand)

    kwargs = {"query_embeddings": [qvec], "n_results": top_k,
              "include": ["documents", "metadatas", "distances"]}
    if where:
        kwargs["where"] = where

    try:
        res = col.query(**kwargs)
    except Exception as e:
        logger.error("Vector search failed: %s", e)
        return []

    results = []
    if res and res["ids"] and res["ids"][0]:
        for i in range(len(res["ids"][0])):
            meta = dict(res["metadatas"][0][i]) if res["metadatas"] else {}
            parent = meta.pop("parent_text", None)
            sim = 1.0 - res["distances"][0][i]
            results.append(SearchResult(
                chunk_id=res["ids"][0][i],
                text=res["documents"][0][i],
                score=sim,
                metadata=meta,
                parent_text=parent or None,
                relevance=sim,
            ))
    return results


# ── BM25 keyword search ──────────────────────────────────────────────────────
# brand → {"count": int, "corpus": list, "bm25": BM25Okapi}
_bm25_cache: dict[str, dict] = {}


def _get_bm25_index(brand: str | None = None) -> tuple[list, BM25Okapi | None]:
    key = normalize_brand(brand)
    col = get_collection(key)
    count = col.count()

    cached = _bm25_cache.get(key)
    if cached is not None and cached["count"] == count and count > 0:
        logger.debug("BM25 cache hit (brand=%s count=%d)", key, count)
        return cached["corpus"], cached["bm25"]

    data = col.get(include=["documents", "metadatas"])
    if not data["ids"]:
        _bm25_cache[key] = {"count": 0, "corpus": [], "bm25": None}
        return [], None

    corpus = []
    tokenized = []
    for i, cid in enumerate(data["ids"]):
        meta = dict(data["metadatas"][i]) if data["metadatas"] else {}
        parent = meta.pop("parent_text", None)
        corpus.append({
            "chunk_id": cid,
            "text": data["documents"][i],
            "metadata": meta,
            "parent_text": parent,
        })
        # Index the section heading too, so short answers ("No limit.") are found
        # by the words of their question heading ("COD limit").
        heading = meta.get("section_title", "") or ""
        tokenized.append(WORD_RE.findall(f"{heading} {data['documents'][i]}".lower()))

    bm25 = BM25Okapi(tokenized)
    _bm25_cache[key] = {"count": count, "corpus": corpus, "bm25": bm25}
    logger.info("BM25 index rebuilt (brand=%s, %d docs)", key, len(corpus))
    return corpus, bm25


def keyword_search(query: str, top_k: int = 10, brand: str | None = None) -> list[SearchResult]:
    corpus, bm25 = _get_bm25_index(brand)
    if not corpus or bm25 is None:
        return []

    qtokens = WORD_RE.findall(query.lower())
    scores = bm25.get_scores(qtokens)
    mx = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0

    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for idx in top_idx:
        if scores[idx] <= 0:
            continue
        d = corpus[idx]
        results.append(SearchResult(
            chunk_id=d["chunk_id"],
            text=d["text"],
            score=scores[idx] / mx,
            metadata=d["metadata"],
            parent_text=d.get("parent_text"),
        ))
    return results


# ── Reciprocal Rank Fusion ───────────────────────────────────────────────────
def rrf_fuse(lists: list[list[SearchResult]], k: int = 60) -> list[SearchResult]:
    scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}
    for lst in lists:
        for rank, r in enumerate(lst):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            prev = best.get(r.chunk_id)
            if prev is None or r.score > prev.score:
                if prev is not None and r.relevance is None:
                    r.relevance = prev.relevance   # keep the vector similarity
                best[r.chunk_id] = r
            elif prev.relevance is None and r.relevance is not None:
                prev.relevance = r.relevance
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    # Normalize to 0-1: max possible score = n_lists / (k+1)
    max_possible = len(lists) / (k + 1)
    merged = []
    for cid in ordered:
        r = best[cid]
        r.score = scores[cid] / max_possible if max_possible > 0 else scores[cid]
        merged.append(r)
    return merged


# ── Cross-encoder reranker (local HuggingFace) ───────────────────────────────
_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            logger.warning("Cross-encoder reranker failed to load — reranking disabled", exc_info=True)
            _reranker = False
    return _reranker if _reranker is not False else None


def _crossencoder_rerank(query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
    model = _get_reranker()
    if not model:
        return results[:top_k]
    pairs = [(query, r.text) for r in results]
    sc = model.predict(pairs)
    for r, s in zip(results, sc):
        r.score = 1.0 / (1.0 + math.exp(-float(s)))  # sigmoid → 0-1
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]


# ── LLM reranker (uses configured provider) ──────────────────────────────────
_llm_rerank_client = None


def _get_llm_rerank_client():
    global _llm_rerank_client
    if _llm_rerank_client is None:
        try:
            from llm_client import LLMClient
            _llm_rerank_client = LLMClient()
        except Exception:
            logger.warning("LLM rerank client init failed — reranking disabled", exc_info=True)
            _llm_rerank_client = False
    return _llm_rerank_client if _llm_rerank_client is not False else None


def _llm_rerank(query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
    llm = _get_llm_rerank_client()
    if not llm:
        return results[:top_k]

    passages = "\n\n".join(f"[{i+1}] {r.text[:400]}" for i, r in enumerate(results))
    prompt = (
        f"Query: {query}\n\n"
        f"Passages:\n{passages}\n\n"
        f"Rank these {len(results)} passages from most to least relevant to the query. "
        f"Return ONLY a comma-separated list of passage numbers. Example: 3,1,4,2"
    )
    try:
        resp = llm.generate(
            prompt,
            system="You are a relevance ranking assistant. Return only comma-separated passage numbers.",
            max_tokens=60,
        ).strip()
        indices = [int(x.strip()) - 1 for x in resp.split(",") if x.strip().isdigit()]
        # Validate and fill any missing indices
        valid = [i for i in indices if 0 <= i < len(results)]
        seen = set(valid)
        for i in range(len(results)):
            if i not in seen:
                valid.append(i)
        return [results[i] for i in valid[:top_k]]
    except Exception:
        logger.warning("LLM rerank failed — using RRF order", exc_info=True)
        return results[:top_k]


def rerank(query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
    if settings.reranker_type == "llm":
        return _llm_rerank(query, results, top_k)
    return _crossencoder_rerank(query, results, top_k)


# ── Absolute relevance ───────────────────────────────────────────────────────
def _fill_relevance(results: list[SearchResult], qvec: list[float], brand: str | None) -> None:
    """Give every result an absolute cosine similarity to the query.
    Vector hits already have it; keyword-only hits get it from their stored embedding."""
    missing = [r.chunk_id for r in results if r.relevance is None]
    if not missing:
        return
    try:
        data = get_collection(brand).get(ids=missing, include=["embeddings"])
        emb = {cid: e for cid, e in zip(data["ids"], data["embeddings"])}
    except Exception:
        logger.warning("Could not fetch embeddings for relevance — treating as 0", exc_info=True)
        emb = {}
    for r in results:
        if r.relevance is None:
            e = emb.get(r.chunk_id)
            r.relevance = _cosine(qvec, list(e)) if e is not None else 0.0


# ── Main entry point ─────────────────────────────────────────────────────────
def hybrid_retrieve(
    query: str,
    top_k: int | None = None,
    final_k: int | None = None,
    use_reranker: bool = True,
    brand: str | None = None,
) -> list[SearchResult]:
    """Full pipeline: vector + BM25 → RRF → rerank → top results (for one brand).

    `score` is the RRF score (rank-based, used only for ordering);
    `relevance` is the absolute query↔chunk cosine similarity (used for confidence).
    """
    k = top_k or settings.top_k
    fk = final_k or settings.final_k

    qvec = get_embeddings([query])[0]
    vec = vector_search(query, top_k=k, brand=brand, qvec=qvec)
    kw = keyword_search(query, top_k=k, brand=brand)
    fused = rrf_fuse([vec, kw], k=settings.rrf_k)

    if use_reranker and len(fused) > fk:
        # Keep RRF scores for ordering/debugging; reranker only changes the order.
        rrf_scores = {r.chunk_id: r.score for r in fused}
        reranked = rerank(query, fused, top_k=fk)
        for r in reranked:
            r.score = rrf_scores.get(r.chunk_id, r.score)
        final = reranked
    else:
        final = fused[:fk]
    _fill_relevance(final, qvec, brand)
    return final
