"""Retrieval: hybrid search (BM25 + vectors) fused with Reciprocal Rank Fusion, then optional reranking.

Why hybrid: BM25 catches exact terms (course codes, product names, fees); embeddings catch
paraphrases ("how much does it cost" vs "tuition fees"). RRF merges the two ranked lists
without having to calibrate their very different score scales.
"""
from .store import Chunk


class Embedder:
    """Local sentence-transformers embeddings (no API key). Install: pip install sentence-transformers"""

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def embed(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


class Reranker:
    """Cross-encoder reranker: scores (query, chunk) pairs jointly. Slower, more precise."""

    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)

    def rerank(self, query, chunks, top_k):
        if not chunks:
            return []
        scores = self.model.predict([(query, c.text) for c in chunks])
        for c, s in zip(chunks, scores):
            c.score = float(s)
        return sorted(chunks, key=lambda c: -c.score)[:top_k]


def try_embedder():
    try:
        return Embedder()
    except ImportError:
        return None


def rrf(ranked_lists, k: int = 60):
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores, items = {}, {}
    for lst in ranked_lists:
        for rank, c in enumerate(lst, start=1):
            scores[c.id] = scores.get(c.id, 0.0) + 1.0 / (k + rank)
            items.setdefault(c.id, c)
    fused = sorted(items.values(), key=lambda c: -scores[c.id])
    for c in fused:
        c.score = scores[c.id]
    return fused


def dedupe_by_source(chunks, per_source: int = 2):
    """Keep at most `per_source` chunks per page so one long page can't crowd out the rest."""
    counts, out = {}, []
    for c in chunks:
        if counts.get(c.source, 0) < per_source:
            counts[c.source] = counts.get(c.source, 0) + 1
            out.append(c)
    return out


class Retriever:
    def __init__(self, store, embedder=None, reranker=None, candidates=30, per_source=2):
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.candidates, self.per_source = candidates, per_source

    def search(self, query: str, top_k: int = 6) -> list[Chunk]:
        lists = [self.store.bm25(query, self.candidates)]
        if self.embedder is not None:
            qv = self.embedder.embed([query])[0]
            lists.append(self.store.vector_search(qv, self.candidates))
        fused = rrf([l for l in lists if l])
        fused = dedupe_by_source(fused, self.per_source)
        if self.reranker is not None:
            return self.reranker.rerank(query, fused[: self.candidates], top_k)
        return fused[:top_k]
