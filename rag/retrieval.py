"""Hybrid retrieval in plain Python: BM25 + dense vectors, fused with RRF, then reranked."""
import math, re
from collections import Counter, defaultdict
import numpy as np

STOP = set("a an and are as at be by did do does for from how in is it its of on or "
           "s the their this to was were what which with".split())

def tokenize(text):
    return [t for t in re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower()) if t not in STOP]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.lengths, self.postings = [], defaultdict(list)
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.avg = sum(self.lengths) / max(len(self.lengths), 1)

    def search(self, query, k=30, allowed=None):
        scores, n = defaultdict(float), len(self.lengths)
        for term in set(tokenize(query)):
            posts = self.postings.get(term, [])
            idf = math.log(1 + (n - len(posts) + 0.5) / (len(posts) + 0.5))
            for i, tf in posts:
                if allowed is None or i in allowed:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                    scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores, key=scores.get, reverse=True)[:k]

def rrf(rankings, k=60):
    """Reciprocal rank fusion: combines rankings without comparing raw scores."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

SYNONYMS = {
    "headcount": "employees full-time",
    "staff count": "employees full-time",
    "workforce": "employees full-time",
}

class Retriever:
    def __init__(self, chunks, mode="hybrid"):
        """mode: bm25 | dense | hybrid | rerank"""
        self.chunks, self.mode = chunks, mode
        texts = [f"{c.company} {c.year} 10-K {c.section}\n{c.text}" for c in chunks]
        self.texts = texts
        self.bm25 = BM25(texts)
        if mode != "bm25":
            from sentence_transformers import SentenceTransformer, CrossEncoder
            self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
            self.vectors = self.embedder.encode(texts, normalize_embeddings=True,
                                                show_progress_bar=True)
        if mode == "rerank":
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def _dense(self, query, k, allowed):
        q = self.embedder.encode(
            "Represent this sentence for searching relevant passages: " + query,
            normalize_embeddings=True)
        order = np.argsort(-(self.vectors @ q))
        return [int(i) for i in order if int(i) in allowed][:k]

    def search(self, query, top_k=6):
        for term, extra in SYNONYMS.items():
            if term in query.lower():
                query = f"{query} {extra}"
        named = {c.company for c in self.chunks if c.company.lower() in query.lower()}
        allowed = {i for i, c in enumerate(self.chunks) if not named or c.company in named}
        # With several companies, retrieve for each so one cannot crowd out the rest.
        groups = [{i for i in allowed if self.chunks[i].company == n} for n in sorted(named)] or [allowed]
        results = []
        for group in groups:
            rankings = []
            if self.mode != "dense":
                rankings.append(self.bm25.search(query, 30, group))
            if self.mode != "bm25":
                rankings.append(self._dense(query, 30, group))
            fused = rrf(rankings)[:30]
            if self.mode == "rerank" and fused:
                scores = self.reranker.predict([(query, self.texts[i]) for i in fused])
                fused = [i for _, i in sorted(zip(scores, fused), reverse=True)]
            results += fused[:max(3, top_k // len(groups))]
        return [self.chunks[i] for i in results]
