"""
Offline checks for the confidence, chunking and per-brand fixes.

Runs with no API key, no network and no ChromaDB: OpenAI, ChromaDB and BM25 are
replaced with small in-memory fakes, and embeddings with a bag-of-words hash.
    python tests/test_fixes.py
"""
from __future__ import annotations
import hashlib
import math
import os
import re
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OPENAI_API_KEY", "test")

# ── fakes ────────────────────────────────────────────────────────────────────
DIM = 512
WORD = re.compile(r"\w+")


def fake_embed(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in WORD.findall(text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _match(meta: dict, where: dict | None) -> bool:
    if not where:
        return True
    for k, cond in where.items():
        if isinstance(cond, dict) and "$eq" in cond:
            if meta.get(k) != cond["$eq"]:
                return False
        elif meta.get(k) != cond:
            return False
    return True


class FakeCollection:
    def __init__(self, name):
        self.name, self.rows = name, {}

    def add(self, ids, embeddings, documents, metadatas):
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            self.rows[i] = (e, d, m)

    def count(self):
        return len(self.rows)

    def get(self, ids=None, where=None, include=None):
        keys = [k for k in (ids or list(self.rows)) if k in self.rows and _match(self.rows[k][2], where)]
        return {"ids": keys,
                "embeddings": [self.rows[k][0] for k in keys],
                "documents": [self.rows[k][1] for k in keys],
                "metadatas": [dict(self.rows[k][2]) for k in keys]}

    def delete(self, ids):
        for k in ids:
            self.rows.pop(k, None)

    def query(self, query_embeddings, n_results, include=None, where=None):
        q = query_embeddings[0]
        scored = sorted(((1 - sum(a * b for a, b in zip(q, e)), k) for k, (e, _, m) in self.rows.items()
                         if _match(m, where)))[:n_results]
        return {"ids": [[k for _, k in scored]],
                "documents": [[self.rows[k][1] for _, k in scored]],
                "metadatas": [[dict(self.rows[k][2]) for _, k in scored]],
                "distances": [[d for d, _ in scored]]}


class FakeClient:
    collections: dict = {}

    def __init__(self, path=None):
        pass

    def get_or_create_collection(self, name, metadata=None):
        return FakeClient.collections.setdefault(name, FakeCollection(name))


class FakeBM25:
    def __init__(self, corpus):
        self.corpus = corpus
        self.n = len(corpus)
        self.df = {}
        for doc in corpus:
            for w in set(doc):
                self.df[w] = self.df.get(w, 0) + 1

    def get_scores(self, q):
        out = []
        for doc in self.corpus:
            s = 0.0
            for w in q:
                if w in doc:
                    s += math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5)) * doc.count(w)
            out.append(s)
        return out


sys.modules["chromadb"] = types.SimpleNamespace(PersistentClient=FakeClient, Collection=FakeCollection)
sys.modules["rank_bm25"] = types.SimpleNamespace(BM25Okapi=FakeBM25)
sys.modules["openai"] = types.SimpleNamespace(OpenAI=object, AzureOpenAI=object)
sys.modules.setdefault("fitz", types.SimpleNamespace())

from config import settings  # noqa: E402
settings.reranker_type = "none"          # no LLM rerank call in tests
settings.chroma_dir = "/tmp/rag-test-unused"

import ingestion.pipeline as pipeline_mod  # noqa: E402
pipeline_mod.get_embeddings = lambda texts: [fake_embed(t) for t in texts]
import retrieval.engine as engine  # noqa: E402
engine.get_embeddings = pipeline_mod.get_embeddings
engine.rerank = lambda q, r, top_k: r[:top_k]

from ingestion.chunker import Chunker  # noqa: E402
from ingestion.loaders import RawDocument  # noqa: E402
from ingestion.pipeline import IngestionPipeline, collection_name_for, normalize_brand  # noqa: E402
from orchestrator import Orchestrator, Confidence  # noqa: E402
from retrieval.engine import hybrid_retrieve, SearchResult  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


# ── 1. chunker keeps short sections and short tails ─────────────────────────
doc = RawDocument(text="x", metadata={"source": "faq", "source_type": "web", "title": "FAQ"}, sections=[
    {"heading": "Is there a COD limit?", "text": "No limit."},
    {"heading": "Long section", "text": " ".join(f"Sentence number {i} talks about delivery times." for i in range(80))
     + " Final short tail about the warehouse."},
])
chunks = Chunker().chunk(doc)
check("short FAQ answer becomes a chunk", any(c.text == "No limit." for c in chunks))
check("short tail after long section is kept",
      any("Final short tail about the warehouse." in c.text for c in chunks))
long_text = " ".join(c.text for c in chunks if c.metadata["section_title"] == "Long section")
check("no sentence of the long section is lost",
      all(f"Sentence number {i} " in long_text for i in range(80)))

# ── 2. per-brand collections ────────────────────────────────────────────────
check("default brand keeps original collection", collection_name_for("default") == settings.collection_name)
check("brand names are normalised", normalize_brand(" Shy Away! ") == "shy-away")
check("brands get separate collections", collection_name_for("shyaway") != collection_name_for("acme"))

shy = IngestionPipeline(brand="shyaway")
acme = IngestionPipeline(brand="acme")
shy.ingest_text("Returns are accepted within 15 days of delivery for bras and nightwear sets.\n\n"
                "Refunds after a return are credited to the Shyaway wallet.", title="Shyaway returns")
acme.ingest_text("Acme hiking boots can be returned within 30 days if unworn.\n\n"
                 "Acme refunds go back to the original card.", title="Acme returns")
check("each brand stores only its own chunks", shy.total_chunks() > 0 and acme.total_chunks() > 0
      and {s["title"] for s in shy.list_sources()} == {"Shyaway returns"})

res = hybrid_retrieve("how do refunds work after a return", brand="shyaway")
check("retrieval only returns the asked brand's chunks",
      res and all(r.metadata.get("brand") == "shyaway" for r in res),
      ", ".join(r.metadata.get("brand", "?") for r in res))
res_acme = hybrid_retrieve("how do refunds work after a return", brand="acme")
check("other brand sees its own answer", res_acme and all("Acme" in r.text for r in res_acme))

# ── 3. BM25 indexes headings ────────────────────────────────────────────────
shy._process(RawDocument(text="No limit.", metadata={"source": "faq-cod", "source_type": "web", "title": "FAQ"},
                         sections=[{"heading": "Is there a COD limit?", "text": "No limit."}]), "faq-cod")
kw = engine.keyword_search("COD limit", brand="shyaway")
check("keyword search finds a short answer by its heading", kw and kw[0].text == "No limit.")

# ── 4. confidence uses absolute relevance ───────────────────────────────────
for r in res:
    check("results carry a relevance score", r.relevance is not None, f"{r.relevance:.2f}")
    break
far = hybrid_retrieve("what is the capital of mongolia population census", brand="shyaway")
check("unrelated question → NONE confidence", Orchestrator._assess_confidence(far) == Confidence.NONE,
      f"top relevance {max(r.relevance for r in far):.2f}")
near = hybrid_retrieve("Are returns accepted within 15 days of delivery for bras?", brand="shyaway")
check("on-topic question → not NONE", Orchestrator._assess_confidence(near) != Confidence.NONE,
      f"top relevance {max(r.relevance for r in near):.2f}")


def sr(rel):
    return SearchResult(chunk_id=str(rel), text="", score=0.5, relevance=rel)


check("confidence ladder", [Orchestrator._assess_confidence([sr(a), sr(b)]) for a, b in
                            [(0.1, 0.1), (0.35, 0.2), (0.45, 0.3), (0.6, 0.45)]]
      == [Confidence.NONE, Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH])


# ── 5. orchestrator skips the LLM when nothing relevant is found ────────────
class FakeLLM:
    model = "fake"
    answered = False

    def generate(self, *a, **k):
        return "FACTUAL"

    def generate_with_history(self, *a, **k):
        FakeLLM.answered = True
        return "made up"


out = Orchestrator(FakeLLM(), brand="shyaway").process("what is the capital of mongolia population census")
check("unanswerable question gets the fallback, no LLM answer", out.fallback and not FakeLLM.answered)
out2 = Orchestrator(FakeLLM(), brand="acme").process("Can Acme hiking boots be returned within 30 days?")
check("answerable question reaches the LLM", FakeLLM.answered and not out2.fallback, out2.confidence.value)

print()
print("All checks passed." if not failures else f"{len(failures)} check(s) failed: {failures}")
sys.exit(1 if failures else 0)
