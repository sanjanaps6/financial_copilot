"""RAG retrieval-layer tests.

Uses a deterministic hashing embedding so the retrieval logic is validated
without a running Ollama instance. Runs against the dependency-free NumPy
backend; a parallel check against ChromaDB is included but skipped if chromadb
is not installed.
"""

import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from modules import rag_store


# ── deterministic bag-of-words embedding ─────────────────────────────────────
def _hashing_embed(texts, dim=256):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            b = int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim
            out[i, b] += 1.0
    return out


@pytest.fixture(autouse=True)
def deterministic_embeddings():
    rag_store.set_embed_fn(_hashing_embed)
    yield
    rag_store.set_embed_fn(None)


def _synthetic_df(n=200):
    cats = ["Food", "Rent", "Groceries", "Transport", "Utilities"]
    rows = []
    for i in range(n):
        rows.append({
            "date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=i),
            "category": cats[i % len(cats)],
            "amount": 100 + (i % 7) * 50,
            "transaction_type": "Expense",
            "is_anomaly": False,
        })
    return pd.DataFrame(rows)


def test_retrieves_the_needle_numpy():
    """A distinctive transaction must be retrieved for a matching query even
    when buried among hundreds of unrelated rows."""
    df = _synthetic_df(200)
    # plant a unique 'needle'
    df.loc[len(df)] = {
        "date": pd.Timestamp("2021-06-15"),
        "category": "Spacecraft",
        "amount": 999999,
        "transaction_type": "Expense",
        "is_anomaly": True,
    }
    rag = rag_store.TransactionRAG(backend="numpy").build(df)
    assert rag.is_ready()
    assert rag.count() == 201

    hits = rag.retrieve("tell me about the spacecraft purchase", k=5)
    assert hits, "no results returned"
    assert hits[0]["metadata"]["category"] == "Spacecraft"
    assert hits[0]["metadata"]["kind"] == "transaction"


def test_scales_to_thousands():
    df = _synthetic_df(2000)
    rag = rag_store.TransactionRAG(backend="numpy").build(df)
    assert rag.count() == 2000
    assert len(rag.retrieve("groceries spending", k=8)) == 8


def test_document_chunks_are_retrievable():
    df = _synthetic_df(50)
    docs = [{
        "source": "policy.txt",
        "text": ("Corporate travel reimbursement policy. Employees may claim up "
                 "to five thousand rupees per domestic trip for lodging. "
                 "International travel requires prior approval."),
    }]
    rag = rag_store.TransactionRAG(backend="numpy").build(df, documents=docs)
    hits = rag.retrieve("what is the travel reimbursement policy", k=5)
    kinds = {h["metadata"]["kind"] for h in hits}
    assert "document" in kinds
    doc_hit = next(h for h in hits if h["metadata"]["kind"] == "document")
    assert doc_hit["metadata"]["source"] == "policy.txt"


def test_retrieve_context_formats_tags():
    df = _synthetic_df(30)
    rag = rag_store.TransactionRAG(backend="numpy").build(df)
    ctx = rag.retrieve_context("food spending", k=3)
    assert "[TXN]" in ctx


def test_chroma_backend_if_available():
    pytest.importorskip("chromadb")
    df = _synthetic_df(60)
    df.loc[len(df)] = {
        "date": pd.Timestamp("2021-06-15"), "category": "Spacecraft",
        "amount": 999999, "transaction_type": "Expense", "is_anomaly": True,
    }
    rag = rag_store.TransactionRAG(backend="chroma").build(df)
    hits = rag.retrieve("spacecraft purchase", k=5)
    assert hits[0]["metadata"]["category"] == "Spacecraft"
