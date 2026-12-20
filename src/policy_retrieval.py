"""Persistent cosine collection, BM25, reciprocal rank fusion and optional re-ranking."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import chromadb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.semantic_models import encoder, cross_encoder, EMBEDDING_ID, RERANK_ID

STORE = Path("chroma_store")
COLLECTION = "zomato_policies"
METHODS = ("dense", "bm25", "hybrid", "reranked")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def recursive_chunks(text, size=300, separators=("\n\n", "\n", " ", "")):
    """Recursively split oversized text at progressively smaller boundaries."""
    if len(text) <= size:
        return [text]
    sep = separators[0]
    if not sep:
        return [text[i:i + size] for i in range(0, len(text), size)]
    pieces, current = [], ""
    for piece in text.split(sep):
        trial = current + sep + piece if current else piece
        if len(trial) <= size:
            current = trial
        else:
            if current:
                pieces.append(current)
            if len(piece) > size:
                pieces.extend(recursive_chunks(piece, size, separators[1:]))
                current = ""
            else:
                current = piece
    if current:
        pieces.append(current)
    return pieces


class PolicyIndex:
    """The persisted index and query vectorizer use the same indexed strings."""

    def __init__(self, store=STORE, rebuild=False, use_models=False):
        corpus = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
        self.docs = {row["doc_id"]: row["text"] for row in corpus}
        self.ids = list(self.docs)
        self.texts = [f"{key}: {self.docs[key]}" for key in self.ids]
        assert len(self.ids) == 18
        assert all(len(recursive_chunks(text)) == 1 for text in self.docs.values())
        assert all(len(recursive_chunks(text)) == 1 for text in self.texts)
        signature = hashlib.sha256(json.dumps(self.texts).encode()).hexdigest()
        self.client = chromadb.PersistentClient(path=str(store))
        self.embedding_name = "tfidf_v1"
        self.reranker_name = "hybrid_fallback"
        self.embedding_reason = "Lexical fallback explicitly selected."
        self.reranker_reason = "Hybrid fallback explicitly selected."
        self.embedding_model = None
        self.reranker = None
        self.vectorizer = None
        if not rebuild:
            self.collection = self.client.get_collection(COLLECTION, embedding_function=None)
            metadata = self.collection.metadata
            self.embedding_name = metadata["embedding"]
            self.reranker_name = metadata["reranker"]
            self.embedding_reason = metadata["embedding_reason"]
            self.reranker_reason = metadata["reranker_reason"]
            # Evaluation/serving must use the same cached model or fail clearly.
            if self.embedding_name == EMBEDDING_ID:
                self.embedding_model = encoder(local_only=True)
            if self.reranker_name == RERANK_ID:
                self.reranker = cross_encoder(local_only=True)
        elif use_models:
            try:
                self.embedding_model = encoder(local_only=False)
                self.embedding_name = EMBEDDING_ID
                self.embedding_reason = "Local CPU sentence embedding model loaded."
            except Exception as exc:
                self.embedding_reason = f"Sentence embedding load failed ({type(exc).__name__}); TF-IDF fallback."
                print(self.embedding_reason, flush=True)
            try:
                self.reranker = cross_encoder(local_only=False)
                self.reranker_name = RERANK_ID
                self.reranker_reason = "Local CPU cross-encoder loaded."
            except Exception as exc:
                self.reranker_reason = f"Cross-encoder load failed ({type(exc).__name__}); hybrid ranking retained."
                print(self.reranker_reason, flush=True)

        if self.embedding_model is not None:
            vectors = self.embedding_model.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
            self.dimension = 384
        else:
            # An extra orthogonal coordinate handles entirely unseen query words.
            self.vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, norm="l2",
                                              stop_words="english")
            dense = self.vectorizer.fit_transform(self.texts).toarray()
            vectors = np.pad(dense, ((0, 0), (0, 1)))
            self.dimension = len(self.vectorizer.vocabulary_) + 1
        assert vectors.shape == (18, self.dimension)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
        if rebuild:
            if COLLECTION in [c.name if hasattr(c, "name") else c for c in self.client.list_collections()]:
                self.client.delete_collection(COLLECTION)
            self.collection = self.client.create_collection(
                name=COLLECTION, configuration={"hnsw": {"space": "cosine"}},
                metadata={"corpus_sha256": signature, "embedding": self.embedding_name, "dimension": self.dimension,
                          "reranker": self.reranker_name, "embedding_reason": self.embedding_reason,
                          "reranker_reason": self.reranker_reason}, embedding_function=None)
            self.collection.add(ids=self.ids, embeddings=vectors.tolist(), documents=self.texts,
                                metadatas=[{"category": key.split("-")[1]} for key in self.ids])
        assert self.collection.configuration["hnsw"]["space"] == "cosine"
        assert self.collection.count() == len(self.ids)
        assert self.collection.metadata["corpus_sha256"] == signature
        assert self.collection.metadata["dimension"] == self.dimension
        stored = np.asarray(self.collection.get(include=["embeddings"])["embeddings"])
        assert stored.shape == vectors.shape
        assert np.allclose(np.linalg.norm(stored, axis=1), 1, atol=1e-6, rtol=0)
        self.tokenized = [tokens(text) for text in self.texts]
        self.lengths = [len(row) for row in self.tokenized]
        self.avg_length = sum(self.lengths) / len(self.lengths)

    @lru_cache(maxsize=256)
    def query_vector(self, question):
        if self.embedding_model is not None:
            vector = self.embedding_model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
        else:
            vector = np.append(self.vectorizer.transform([question]).toarray()[0], 0.0)
            if not np.any(vector):
                vector[-1] = 1.0
        assert len(vector) == self.dimension
        assert abs(np.linalg.norm(vector) - 1.0) < 1e-6
        return vector.tolist()

    def dense(self, question, category=None):
        query = {"query_embeddings": [self.query_vector(question)], "n_results": 18,
                 "include": ["distances"]}
        if category:
            query["where"] = {"category": category}
            query["n_results"] = sum(key.split("-")[1] == category for key in self.ids)
        result = self.collection.query(**query)
        scores = [(key, max(-1.0, min(1.0, 1.0 - float(distance))))
                  for key, distance in zip(result["ids"][0], result["distances"][0])]
        return sorted(scores, key=lambda row: (-round(row[1], 7), row[0]))[:10]

    def bm25(self, question, k1=1.5, b=0.75):
        scores = []
        for key, document, length in zip(self.ids, self.tokenized, self.lengths):
            tf = Counter(document)
            score = 0.0
            for term in sorted(set(tokens(question))):
                df = sum(term in row for row in self.tokenized)
                idf = math.log(1 + (len(self.ids) - df + .5) / (df + .5))
                if tf[term]:
                    score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * length / self.avg_length))
            if score > 0:
                scores.append((key, score))
        return sorted(scores, key=lambda row: (-round(row[1], 12), row[0]))[:10]

    @lru_cache(maxsize=128)
    def rankings(self, question):
        dense, bm25 = self.dense(question), self.bm25(question)
        scores = Counter()
        for ranking in (dense, bm25):
            for rank, (key, _) in enumerate(ranking, 1):
                scores[key] += 1 / (60 + rank)
        hybrid = sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:10]
        reranked = list(hybrid)
        if self.reranker is not None:
            pairs = [(question, f"{key}: {self.docs[key]}") for key, _ in hybrid]
            reranked = sorted(zip([key for key, _ in hybrid],
                                  map(float, self.reranker.predict(pairs, show_progress_bar=False))),
                              key=lambda row: (-row[1], row[0]))
        return {"dense": dense, "bm25": bm25, "hybrid": hybrid, "reranked": reranked}
