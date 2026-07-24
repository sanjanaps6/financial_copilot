"""
rag_store.py  ·  GenAI Financial Analyst Copilot
================================================
Retrieval-Augmented Generation (RAG) layer.

Replaces the old "stuff the last 15 transactions into the prompt" approach with
a real retrieval step:

  1. every transaction is rendered as a short natural-language document,
  2. optional uploaded notes / statements / policy PDFs are chunked,
  3. all documents are embedded with a LOCAL Ollama embedding model
     (nomic-embed-text) — no data leaves the machine,
  4. embeddings are stored in a vector store (ChromaDB, with a dependency-free
     NumPy fallback),
  5. at query time only the top-k most relevant documents are retrieved and
     injected into the LLM prompt.

This scales to thousands of transactions (context-stuffing does not) and lets
the assistant answer over supporting documents, not just the transaction table.

The embedding function is pluggable (see set_embed_fn) so the retrieval logic
can be unit-tested without a running Ollama instance.
"""

from __future__ import annotations

import hashlib
import os
from typing import Callable, Optional

import numpy as np
import pandas as pd
import requests

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "nomic-embed-text")
DB_DIR      = os.path.join(os.path.dirname(__file__), os.pardir, ".rag_db")

# Overridable embedding hook (tests inject a deterministic function here).
_EMBED_FN: Optional[Callable[[list[str]], np.ndarray]] = None


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def set_embed_fn(fn: Optional[Callable[[list[str]], np.ndarray]]) -> None:
    """Override the embedding backend (used by tests / alternate providers)."""
    global _EMBED_FN
    _EMBED_FN = fn


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts -> (n, d) float32 array of L2-normalised vectors."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    vecs = _EMBED_FN(texts) if _EMBED_FN is not None else _ollama_embed(texts)
    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _ollama_embed(texts: list[str]) -> np.ndarray:
    """Embed via local Ollama. Tries the batch /api/embed endpoint, then falls
    back to per-item /api/embeddings for older Ollama versions."""
    # Newer Ollama: batch endpoint
    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
            timeout=120,
        )
        if r.status_code == 200:
            embs = r.json().get("embeddings")
            if embs:
                return np.asarray(embs, dtype=np.float32)
    except requests.RequestException:
        pass

    # Older Ollama: one prompt at a time
    out = []
    for t in texts:
        r = requests.post(
            f"{OLLAMA_BASE}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": t},
            timeout=120,
        )
        r.raise_for_status()
        out.append(r.json()["embedding"])
    return np.asarray(out, dtype=np.float32)


def embeddings_available() -> bool:
    """True if a custom embed fn is set or Ollama has the embedding model."""
    if _EMBED_FN is not None:
        return True
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        names = [m["name"] for m in r.json().get("models", [])]
        return any(EMBED_MODEL in n for n in names)
    except requests.RequestException:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Document construction
# ─────────────────────────────────────────────────────────────────────────────

def _txn_to_text(row: pd.Series) -> str:
    """Render one transaction as a compact natural-language document."""
    date = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
    parts = [
        f"On {date},",
        f"{row['transaction_type'].lower()} of Rs {abs(float(row['amount'])):,.0f}",
        f"in category '{row['category']}'.",
    ]
    if row.get("is_anomaly", False):
        reason = str(row.get("anomaly_reason", "")).strip()
        parts.append(f"Flagged as an anomaly{f' ({reason})' if reason else ''}.")
    return " ".join(parts)


def _chunk_document(text: str, source: str, size: int = 700, overlap: int = 100):
    """Split a long document into overlapping character chunks."""
    text = " ".join(text.split())
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i : i + size]
        chunks.append({"text": chunk, "source": source})
        i += size - overlap
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Vector-store backends
# ─────────────────────────────────────────────────────────────────────────────

class _NumpyBackend:
    """Dependency-free cosine-similarity store (fallback / test backend)."""
    def __init__(self):
        self._emb: Optional[np.ndarray] = None
        self._docs: list[str] = []
        self._meta: list[dict] = []

    def add(self, embeddings, documents, metadatas, ids=None):
        self._emb = embeddings if self._emb is None else np.vstack([self._emb, embeddings])
        self._docs.extend(documents)
        self._meta.extend(metadatas)

    def query(self, query_embedding, k):
        if self._emb is None or len(self._docs) == 0:
            return []
        sims = self._emb @ np.asarray(query_embedding, dtype=np.float32)
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [
            {"text": self._docs[i], "metadata": self._meta[i], "score": float(sims[i])}
            for i in top
        ]

    def count(self):
        return len(self._docs)


class _ChromaBackend:
    """Persistent ChromaDB store (primary backend)."""
    def __init__(self, collection: str):
        import chromadb
        os.makedirs(DB_DIR, exist_ok=True)
        self._client = chromadb.PersistentClient(path=DB_DIR)
        # fresh collection per dataset key
        try:
            self._client.delete_collection(collection)
        except Exception:
            pass
        self._col = self._client.create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )
        self._n = 0

    def add(self, embeddings, documents, metadatas, ids=None):
        ids = ids or [str(self._n + i) for i in range(len(documents))]
        self._col.add(
            ids=ids,
            embeddings=[e.tolist() for e in embeddings],
            documents=documents,
            metadatas=metadatas,
        )
        self._n += len(documents)

    def query(self, query_embedding, k):
        res = self._col.query(
            query_embeddings=[np.asarray(query_embedding, dtype=np.float32).tolist()],
            n_results=min(k, max(self._n, 1)),
        )
        out = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append({"text": doc, "metadata": meta, "score": 1.0 - float(dist)})
        return out

    def count(self):
        return self._n


def _make_backend(kind: str, collection: str):
    if kind == "numpy":
        return _NumpyBackend()
    if kind == "chroma":
        return _ChromaBackend(collection)
    # auto
    try:
        return _ChromaBackend(collection)
    except Exception:
        return _NumpyBackend()


# ─────────────────────────────────────────────────────────────────────────────
# Public RAG index
# ─────────────────────────────────────────────────────────────────────────────

class TransactionRAG:
    """Builds and queries a retrieval index over transactions + documents."""

    def __init__(self, backend: str = "auto"):
        self._backend_kind = backend
        self._store = None
        self._ready = False

    # -- build --------------------------------------------------------------
    def build(self, df: pd.DataFrame, documents: Optional[list[dict]] = None) -> "TransactionRAG":
        """
        documents: optional list of {"text": str, "source": str} (e.g. notes/PDFs).
        """
        texts, metas = [], []

        for _, row in df.iterrows():
            texts.append(_txn_to_text(row))
            metas.append({
                "kind": "transaction",
                "date": pd.to_datetime(row["date"]).strftime("%Y-%m-%d"),
                "category": str(row["category"]),
                "amount": float(abs(row["amount"])),
                "type": str(row["transaction_type"]),
                "is_anomaly": bool(row.get("is_anomaly", False)),
            })

        for doc in (documents or []):
            for ch in _chunk_document(doc["text"], doc.get("source", "document")):
                texts.append(ch["text"])
                metas.append({"kind": "document", "source": ch["source"]})

        if not texts:
            self._ready = False
            return self

        key = hashlib.sha1(("|".join(texts)).encode()).hexdigest()[:16]
        self._store = _make_backend(self._backend_kind, f"rag_{key}")

        embeddings = embed_texts(texts)
        # add in batches to keep memory/HTTP payloads reasonable
        B = 256
        for i in range(0, len(texts), B):
            self._store.add(
                embeddings=embeddings[i : i + B],
                documents=texts[i : i + B],
                metadatas=metas[i : i + B],
            )
        self._ready = True
        return self

    # -- query --------------------------------------------------------------
    def retrieve(self, query: str, k: int = 8) -> list[dict]:
        if not self._ready or self._store is None:
            return []
        qv = embed_texts([query])[0]
        return self._store.query(qv, k)

    def retrieve_context(self, query: str, k: int = 8) -> str:
        """Retrieved documents formatted for prompt injection."""
        hits = self.retrieve(query, k)
        if not hits:
            return ""
        lines = []
        for h in hits:
            tag = "NOTE" if h["metadata"].get("kind") == "document" else "TXN"
            lines.append(f"[{tag}] {h['text']}")
        return "\n".join(lines)

    def is_ready(self) -> bool:
        return self._ready

    def count(self) -> int:
        return self._store.count() if self._store else 0
