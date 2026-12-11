"""Patient memory store: LangGraph `BaseStore` with a vector index.

* `DATABASE_URL` set -> `PostgresStore` (pgvector, cosine) on a shared connection pool.
* otherwise          -> `InMemoryStore` with the same index configuration.

Embeddings come from `HashingEmbedder`, a deterministic signed feature-hashing embedder (word
unigrams + bigrams + character trigrams, sublinear tf, L2-normalised). It needs no API key or
model download, is stable across processes (blake2b, not Python's salted `hash`), and is good
enough for near-duplicate detection and recall over short patient notes.

Isolation: every read/write goes through `patient_ns(patient_id, kind)` which validates the id
and produces `("patient", <id>, <kind>)`. Search results are additionally re-checked against the
requested patient id, so a store bug can never surface another patient's memory.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

log = logging.getLogger(__name__)

_PATIENT_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MEMORY_KINDS = (
    "buffer", "longterm", "goals", "heartbeat", "playbooks", "outbox", "subagents", "settings", "conversations", "agents",
)


class IsolationError(ValueError):
    """Raised for patient ids that could escape their namespace."""


def validate_patient_id(patient_id: str) -> str:
    if not isinstance(patient_id, str) or not _PATIENT_ID.match(patient_id):
        raise IsolationError(f"invalid patient id {patient_id!r}: expected [A-Za-z0-9_-]{{1,128}}")
    return patient_id


def patient_ns(patient_id: str, kind: str) -> tuple[str, str, str]:
    if kind not in MEMORY_KINDS:
        raise ValueError(f"unknown memory namespace kind {kind!r}")
    return ("patient", validate_patient_id(patient_id), kind)


# ----------------------------------------------------------------------------- embeddings
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


class HashingEmbedder:
    """Deterministic feature-hashing embedder (callable compatible with LangGraph `embed`)."""

    def __init__(self, dims: int = 256):
        self.dims = dims

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        n = int.from_bytes(digest, "little")
        return n % self.dims, (1.0 if (n >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        words = _TOKEN.findall((text or "").lower())
        feats: Counter[str] = Counter()
        for w in words:
            feats[f"w:{w}"] += 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                feats[f"c:{padded[i:i + 3]}"] += 0.35
        for a, b in zip(words, words[1:], strict=False):
            feats[f"b:{a}_{b}"] += 0.7
        vec = [0.0] * self.dims
        for feat, tf in feats.items():
            idx, sign = self._bucket(feat)
            vec[idx] += sign * (1.0 + math.log(tf)) if tf >= 1 else sign * tf
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def index_config(dims: int = 256, embedder: HashingEmbedder | None = None) -> dict[str, Any]:
    return {"dims": dims, "embed": embedder or HashingEmbedder(dims), "fields": ["text"]}


# ----------------------------------------------------------------------------- construction
@dataclass
class StoreHandle:
    store: BaseStore
    backend: str
    embedder: HashingEmbedder
    _closers: list = field(default_factory=list)

    def close(self) -> None:
        for closer in reversed(self._closers):
            try:
                closer()
            except Exception:  # pragma: no cover - best-effort shutdown
                log.exception("error while closing store resources")
        self._closers.clear()


def create_store(database_url: str | None = None, *, dims: int = 256, pool=None) -> StoreHandle:
    """Build the memory store. Pass an existing `pool` to share connections with other components."""
    embedder = HashingEmbedder(dims)
    if not database_url and pool is None:
        return StoreHandle(InMemoryStore(index=index_config(dims, embedder)), "memory", embedder)

    from langgraph.store.postgres import PostgresStore

    from careloop.db import connect_pool

    closers = []
    if pool is None:
        pool = connect_pool(database_url)
        closers.append(pool.close)
    store = PostgresStore(conn=pool, index=index_config(dims, embedder))
    store.setup()
    return StoreHandle(store, "postgres", embedder, closers)


# ----------------------------------------------------------------------------- recall
def search_memory(
    store: BaseStore, patient_id: str, query: str | None, *, limit: int = 8, kinds: Sequence[str] = ("longterm", "buffer"),
) -> list[dict[str, Any]]:
    """Semantic recall over one patient's active memory. Never crosses the patient boundary."""
    validate_patient_id(patient_id)
    results: list[dict[str, Any]] = []
    for kind in kinds:
        ns = patient_ns(patient_id, kind)
        flt = {"status": "active"} if kind == "longterm" else {"consolidated": False} if kind == "buffer" else None
        for item in store.search(ns, query=query or None, filter=flt, limit=limit):
            value = item.value
            if tuple(item.namespace)[:2] != ("patient", patient_id) or value.get("patient_id") != patient_id:
                log.error("memory isolation violation blocked (namespace=%s)", item.namespace)
                continue
            if kind == "longterm" and value.get("status", "active") != "active":
                continue
            if kind == "buffer" and value.get("consolidated"):
                continue  # already represented by a long-term fact
            results.append({**value, "key": item.key, "namespace": kind, "score": getattr(item, "score", None)})
    results.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.0)))
    return results[:limit]
