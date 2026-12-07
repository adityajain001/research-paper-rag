"""BM25 candidate search followed by question–passage reranking."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class BM25Index:
    def __init__(self, chunks):
        self.texts = [chunk["text"] for chunk in chunks]
        self.vectorizer = CountVectorizer()
        self.weights = None
        tokenize = self.vectorizer.build_analyzer()
        if not any(tokenize(text) for text in self.texts):
            return

        documents = self.vectorizer.fit_transform(self.texts).astype(float)
        length = np.asarray(documents.sum(axis=1)).ravel()
        frequency = np.asarray((documents > 0).sum(axis=0)).ravel()
        idf = np.log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
        weights = documents.tocoo()
        k1, b = 1.2, 0.75
        weights.data *= (k1 + 1) * idf[weights.col] / (
            weights.data + k1 * (1 - b + b * length[weights.row] / length.mean())
        )
        self.weights = weights.tocsr()

    def candidates(self, query, limit=20):
        if self.weights is None or limit <= 0:
            return []
        query_terms = self.vectorizer.transform([query]).sign()
        scores = (query_terms @ self.weights.T).toarray()[0]
        ranked = np.argsort(-scores, kind="stable")
        return [i for i in ranked[:limit].tolist() if scores[i] > 0]

    def rerank(self, query, candidates, reranker, k=3):
        if not candidates or k <= 0:
            return []
        scores = reranker.predict(
            [(query, self.texts[i]) for i in candidates],
            show_progress_bar=False,
        )
        return sorted(candidates, key=dict(zip(candidates, scores)).__getitem__, reverse=True)[:k]


def load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, max_length=256, device="cpu")
