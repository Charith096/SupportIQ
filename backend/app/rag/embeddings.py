"""Embedding providers and multi-tenant vector store adapters.

Supports:
- SentenceTransformers local embeddings (`all-MiniLM-L6-v2`) when installed
- Explicit zero-download deterministic local embedding fallback (`local-hashed-tfidf`)
- ChromaDB persistent vector store when installed
- Persistent per-tenant NumPy cosine vector store fallback (`local-cosine`)

Tenant isolation (`organization_id`) and `visibility` filtering are enforced strictly
inside every vector query.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingValidationError(ValueError):
    """Raised when an embedding vector has invalid shape, NaN/Inf values, or bad dimensionality."""


class VectorStoreError(RuntimeError):
    """Raised when a vector store persistence or query operation fails."""


class VectorDimensionMismatchError(VectorStoreError):
    """Raised when vector dimensions do not match the configured or indexed collection dimension."""


def make_vector_id(organization_id: str, document_id: str, version: int, chunk_index: int) -> str:
    """Build a stable deterministic vector ID so duplicate ingestion never creates duplicate records."""
    return f"{organization_id}:{document_id}:v{int(version)}:{int(chunk_index)}"


def validate_and_normalize_embedding(
    vector: Any,
    *,
    expected_dim: Optional[int] = None,
    allow_zero: bool = False,
) -> list[float]:
    """Validate dimensionality & finiteness, and consistently L2-normalize an embedding vector."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise EmbeddingValidationError(f"Embedding must be a non-empty 1D vector, got shape {arr.shape}.")
    if expected_dim is not None and arr.size != expected_dim:
        raise EmbeddingValidationError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {arr.size}."
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingValidationError("Embedding contains NaN or Inf values.")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        if allow_zero:
            return [0.0] * int(arr.size)
        raise EmbeddingValidationError("Embedding vector has zero norm.")
    normalized = arr / norm
    return [float(x) for x in normalized]


def _resolve_device(requested_device: str) -> str:
    dev = (requested_device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return dev
            logger.warning("CUDA device '%s' requested but unavailable; falling back to CPU.", dev)
            return "cpu"
        except Exception:
            logger.warning("PyTorch CUDA probe failed for '%s'; falling back to CPU.", dev)
            return "cpu"
    return "cpu" if dev not in ("mps",) else dev


@dataclass
class VectorRecord:
    chunk_id: str
    organization_id: str
    document_id: str
    document_name: str
    content: str
    embedding: list[float]
    metadata: dict[str, Any]
    vector_id: Optional[str] = None

    @property
    def resolved_vector_id(self) -> str:
        if self.vector_id:
            return self.vector_id
        version = self.metadata.get("document_version", self.metadata.get("version"))
        chunk_index = self.metadata.get("chunk_index")
        if version is not None and chunk_index is not None:
            return make_vector_id(self.organization_id, self.document_id, int(version), int(chunk_index))
        return self.chunk_id


@dataclass
class VectorHit:
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    score: float
    metadata: dict[str, Any]


class EmbeddingProvider(ABC):
    backend_name: str
    model_name: str
    device: str
    embedding_dim: int
    is_fallback: bool
    init_latency_ms: int

    @abstractmethod
    def embed_documents(self, texts: list[str], batch_size: Optional[int] = None) -> list[list[float]]:
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        ...

    async def aembed_documents(
        self, texts: list[str], batch_size: Optional[int] = None
    ) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts, batch_size)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Production semantic embedding provider backed by official sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        expected_dim: Optional[int] = None,
        model_override: Any = None,
    ) -> None:
        started = time.perf_counter()
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.is_fallback = False

        if model_override is not None:
            self._model = model_override
        else:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(model_name, device=self.device)

        dim = None
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        if callable(get_dim):
            dim = int(get_dim())
        if dim is None:
            probe = self._model.encode(["dimension probe"], normalize_embeddings=True, show_progress_bar=False)[0]
            dim = int(len(probe))
        if expected_dim is not None and dim != expected_dim:
            raise EmbeddingValidationError(
                f"Model '{model_name}' produced dimension {dim}, expected {expected_dim}."
            )
        self.embedding_dim = dim
        self.backend_name = f"sentence_transformers:{model_name}"
        self.init_latency_ms = int((time.perf_counter() - started) * 1000)

    def embed_documents(self, texts: list[str], batch_size: Optional[int] = None) -> list[list[float]]:
        if not texts:
            return []
        effective_batch = max(1, int(batch_size or self.batch_size))
        results: list[Optional[list[float]]] = [None] * len(texts)
        non_empty_idx: list[int] = []
        non_empty_texts: list[str] = []

        for idx, text in enumerate(texts):
            cleaned = (text or "").strip()
            if not cleaned:
                results[idx] = [0.0] * self.embedding_dim
            else:
                non_empty_idx.append(idx)
                non_empty_texts.append(cleaned)

        if non_empty_texts:
            encoded = self._model.encode(
                non_empty_texts,
                batch_size=effective_batch,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            if len(encoded) != len(non_empty_texts):
                raise EmbeddingValidationError(
                    f"Batch encoding count mismatch: sent {len(non_empty_texts)}, received {len(encoded)}."
                )
            for idx, vec in zip(non_empty_idx, encoded):
                results[idx] = validate_and_normalize_embedding(vec, expected_dim=self.embedding_dim)

        return [v if v is not None else [0.0] * self.embedding_dim for v in results]

    def embed_query(self, text: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            return [0.0] * self.embedding_dim
        vec = self._model.encode(
            [cleaned],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return validate_and_normalize_embedding(vec, expected_dim=self.embedding_dim)


class LocalHashedEmbeddingProvider(EmbeddingProvider):
    """Deterministic L2-normalized signed feature-hashing dense embedder (word + bigram + char trigram).

    Produces semantically stable vectors locally with zero network downloads. Explicitly labeled
    as a local fallback provider so deployments never confuse it with SentenceTransformers.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.embedding_dim = dim
        self.device = "cpu"
        self.model_name = "local-hashed-tfidf"
        self.backend_name = "local-hashed-tfidf"
        self.is_fallback = True
        self.init_latency_ms = 0

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall((text or "").lower())
        if not tokens:
            return vec.tolist()

        # Unigrams (highest weight)
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            # Light stemming prefix for morphological matching (refund/refunds/refunded)
            if len(tok) > 5:
                s_idx, s_sign = self._hash_feature(f"s:{tok[:5]}")
                vec[s_idx] += s_sign * 1.1
            # Char trigrams for typo/SKU/order resilience
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    c_idx, c_sign = self._hash_feature(f"c:{tok[i:i+3]}")
                    vec[c_idx] += c_sign * 0.35

        # Bigrams for phrase capture
        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[b_idx] += b_sign * 1.25

        # Sublinear TF damping + L2 normalization
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        return validate_and_normalize_embedding(vec, expected_dim=self.dim, allow_zero=True)

    def embed_documents(self, texts: list[str], batch_size: Optional[int] = None) -> list[list[float]]:
        if not texts:
            return []
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


class VectorStore(ABC):
    backend_name: str
    is_fallback: bool
    collection_name: str

    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> None:
        ...

    @abstractmethod
    def delete_by_document(self, organization_id: str, document_id: str) -> None:
        ...

    @abstractmethod
    def delete_by_ids(self, ids: list[str]) -> None:
        ...

    @abstractmethod
    def get_ids_by_document(self, organization_id: str, document_id: str) -> list[str]:
        ...

    @abstractmethod
    def delete_organization(self, organization_id: str) -> None:
        ...

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def stats(self, organization_id: Optional[str] = None) -> dict[str, Any]:
        ...

    @abstractmethod
    def query(
        self,
        *,
        organization_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        ...


def _sanitize_chroma_metadata(rec: VectorRecord) -> dict[str, Any]:
    """Build Chroma-compatible metadata preserving tenant, document, chunk, and visibility fields."""
    raw: dict[str, Any] = {}
    for k, v in (rec.metadata or {}).items():
        if v is None:
            continue
        if isinstance(v, (dict, list)):
            raw[k] = json.dumps(v)
        elif isinstance(v, (str, int, float, bool)):
            raw[k] = v
        else:
            raw[k] = str(v)

    version_val = rec.metadata.get("document_version", rec.metadata.get("version"))
    if version_val is not None:
        try:
            raw["document_version"] = int(version_val)
            raw["version"] = int(version_val)
        except (TypeError, ValueError):
            raw["document_version"] = str(version_val)

    raw["tenant_id"] = str(rec.organization_id)
    raw["organization_id"] = str(rec.organization_id)
    raw["document_id"] = str(rec.document_id)
    raw["document_name"] = str(rec.document_name)
    raw["chunk_id"] = str(rec.chunk_id)
    raw.setdefault("visibility", "public")
    return raw


def _build_chroma_where(organization_id: str, filters: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"organization_id": str(organization_id)}]
    if filters:
        for key, val in filters.items():
            if val is None:
                continue
            if isinstance(val, list):
                clauses.append({key: {"$in": val}})
            else:
                clauses.append({key: val})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store using cosine similarity and a dedicated semantic collection."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str = "supportiq_chunks",
        *,
        expected_dim: Optional[int] = None,
    ) -> None:
        import chromadb  # type: ignore
        from chromadb.config import Settings as ChromaSettings  # type: ignore

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.persist_dir = str(Path(persist_dir).resolve())
        self.collection_name = collection_name.strip() or "supportiq_chunks"
        self.expected_dim = expected_dim
        self.backend_name = "chromadb"
        self.is_fallback = False
        self._lock = threading.Lock()
        try:
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB at '{self.persist_dir}': {exc}") from exc

    def _get_collection(self):  # type: ignore[no-untyped-def]
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _probe_existing_dimension_and_model(self) -> tuple[Optional[int], Optional[str]]:
        try:
            if self._collection.count() == 0:
                return None, None
            sample = self._collection.get(limit=1, include=["embeddings", "metadatas"])
            embs = sample.get("embeddings")
            dim = len(embs[0]) if embs is not None and len(embs) > 0 else None
            metas = sample.get("metadatas") or []
            model = str(metas[0].get("embedding_model")) if metas and metas[0] and metas[0].get("embedding_model") else None
            return dim, model
        except Exception:
            return None, None

    def _is_dim_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return "dimension" in msg or "expected embedding" in msg or "embedding shape" in msg

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        with self._lock:
            existing_dim, existing_model = self._probe_existing_dimension_and_model()
            target_dim = self.expected_dim or existing_dim
            ids: list[str] = []
            embeddings: list[list[float]] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []

            for rec in records:
                meta = _sanitize_chroma_metadata(rec)
                rec_model = meta.get("embedding_model")
                if existing_model and rec_model and str(rec_model) != existing_model:
                    raise VectorStoreError(
                        f"Refusing to mix embedding models in collection '{self.collection_name}': "
                        f"existing='{existing_model}', incoming='{rec_model}'."
                    )
                if existing_model is None and rec_model:
                    existing_model = str(rec_model)
                try:
                    vec = validate_and_normalize_embedding(rec.embedding, expected_dim=target_dim)
                except EmbeddingValidationError as exc:
                    raise VectorDimensionMismatchError(str(exc)) from exc
                if target_dim is None:
                    target_dim = len(vec)
                ids.append(rec.resolved_vector_id)
                embeddings.append(vec)
                documents.append(rec.content)
                metadatas.append(meta)

            try:
                self._collection = self._get_collection()
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
            except VectorStoreError:
                raise
            except Exception as exc:
                if self._is_dim_error(exc):
                    raise VectorDimensionMismatchError(f"ChromaDB dimension mismatch: {exc}") from exc
                raise VectorStoreError(f"ChromaDB upsert failed: {exc}") from exc

    def get_ids_by_document(self, organization_id: str, document_id: str) -> list[str]:
        with self._lock:
            try:
                self._collection = self._get_collection()
                if self._collection.count() == 0:
                    return []
                res = self._collection.get(
                    where={"$and": [{"organization_id": str(organization_id)}, {"document_id": str(document_id)}]},
                    include=[],
                )
                return list(res.get("ids") or [])
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB get_ids_by_document failed: {exc}") from exc

    def delete_by_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        with self._lock:
            try:
                self._collection = self._get_collection()
                self._collection.delete(ids=list(ids))
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB delete_by_ids failed: {exc}") from exc

    def delete_by_document(self, organization_id: str, document_id: str) -> None:
        with self._lock:
            try:
                self._collection = self._get_collection()
                if self._collection.count() == 0:
                    return
                self._collection.delete(
                    where={"$and": [{"organization_id": str(organization_id)}, {"document_id": str(document_id)}]}
                )
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB delete_by_document failed: {exc}") from exc

    def delete_organization(self, organization_id: str) -> None:
        with self._lock:
            try:
                self._collection = self._get_collection()
                if self._collection.count() == 0:
                    return
                self._collection.delete(where={"organization_id": str(organization_id)})
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB delete_organization failed: {exc}") from exc

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            try:
                self._collection = self._get_collection()
                count = int(self._collection.count())
                dim, model = self._probe_existing_dimension_and_model()
                return {
                    "ok": True,
                    "backend": self.backend_name,
                    "is_fallback": self.is_fallback,
                    "collection_name": self.collection_name,
                    "persist_dir": self.persist_dir,
                    "vector_count": count,
                    "embedding_dim": dim,
                    "embedding_model": model,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "backend": self.backend_name,
                    "is_fallback": self.is_fallback,
                    "collection_name": self.collection_name,
                    "persist_dir": self.persist_dir,
                    "error": str(exc),
                }

    def stats(self, organization_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            try:
                self._collection = self._get_collection()
                total = int(self._collection.count())
                dim, model = self._probe_existing_dimension_and_model()
                if organization_id and total > 0:
                    res = self._collection.get(
                        where={"organization_id": str(organization_id)},
                        include=["metadatas"],
                    )
                    metas = res.get("metadatas") or []
                    org_count = len(res.get("ids") or [])
                    doc_ids = {str(m.get("document_id")) for m in metas if m and m.get("document_id")}
                    public_count = sum(1 for m in metas if m and m.get("visibility") == "public")
                    internal_count = sum(1 for m in metas if m and m.get("visibility") == "internal")
                else:
                    res = self._collection.get(include=["metadatas"]) if total > 0 else {"ids": [], "metadatas": []}
                    metas = res.get("metadatas") or []
                    org_count = total
                    doc_ids = {str(m.get("document_id")) for m in metas if m and m.get("document_id")}
                    public_count = sum(1 for m in metas if m and m.get("visibility") == "public")
                    internal_count = sum(1 for m in metas if m and m.get("visibility") == "internal")
                return {
                    "backend": self.backend_name,
                    "collection_name": self.collection_name,
                    "total_vectors": total,
                    "scoped_vectors": org_count,
                    "distinct_documents": len(doc_ids),
                    "public_vectors": public_count,
                    "internal_vectors": internal_count,
                    "embedding_dim": dim,
                    "embedding_model": model,
                }
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB stats failed: {exc}") from exc

    def query(
        self,
        *,
        organization_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        if top_k <= 0 or not query_embedding:
            return []
        try:
            q_vec = validate_and_normalize_embedding(query_embedding, expected_dim=self.expected_dim)
        except EmbeddingValidationError as exc:
            raise VectorDimensionMismatchError(str(exc)) from exc

        with self._lock:
            try:
                self._collection = self._get_collection()
                total = int(self._collection.count())
                if total == 0:
                    return []
                existing_dim, _ = self._probe_existing_dimension_and_model()
                if existing_dim is not None and len(q_vec) != existing_dim:
                    raise VectorDimensionMismatchError(
                        f"Query embedding dimension {len(q_vec)} does not match collection dimension {existing_dim}."
                    )
                where = _build_chroma_where(organization_id, filters)
                res = self._collection.query(
                    query_embeddings=[q_vec],
                    n_results=min(int(top_k), total),
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
            except VectorStoreError:
                raise
            except Exception as exc:
                if self._is_dim_error(exc):
                    raise VectorDimensionMismatchError(f"ChromaDB dimension mismatch: {exc}") from exc
                raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[VectorHit] = []
        for vid, content, meta, dist in zip(ids, docs, metas, dists):
            m = dict(meta or {})
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                VectorHit(
                    chunk_id=str(m.get("chunk_id") or vid),
                    document_id=str(m.get("document_id", "")),
                    document_name=str(m.get("document_name", "")),
                    content=content or "",
                    score=round(score, 4),
                    metadata=m,
                )
            )
        return hits


class LocalCosineVectorStore(VectorStore):
    """Persistent per-tenant JSON + NumPy cosine similarity store (explicit ChromaDB fallback)."""

    def __init__(self, persist_dir: str, collection_name: str = "local_cosine") -> None:
        self._dir = Path(persist_dir) / "local_cosine"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.backend_name = "local-cosine"
        self.collection_name = collection_name
        self.is_fallback = True

    def _org_file(self, organization_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", organization_id)
        return self._dir / f"{safe}.json"

    def _load(self, organization_id: str) -> dict[str, dict[str, Any]]:
        path = self._org_file(organization_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self, organization_id: str, data: dict[str, dict[str, Any]]) -> None:
        path = self._org_file(organization_id)
        path.write_text(json.dumps(data), encoding="utf-8")

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        with self._lock:
            by_org: dict[str, list[VectorRecord]] = {}
            for rec in records:
                by_org.setdefault(rec.organization_id, []).append(rec)
            for org_id, org_recs in by_org.items():
                store = self._load(org_id)
                for rec in org_recs:
                    key = rec.resolved_vector_id
                    store[key] = {
                        "chunk_id": rec.chunk_id,
                        "organization_id": org_id,
                        "document_id": rec.document_id,
                        "document_name": rec.document_name,
                        "content": rec.content,
                        "embedding": rec.embedding,
                        "metadata": {**rec.metadata, "organization_id": org_id, "tenant_id": org_id, "chunk_id": rec.chunk_id},
                    }
                self._save(org_id, store)

    def get_ids_by_document(self, organization_id: str, document_id: str) -> list[str]:
        with self._lock:
            store = self._load(organization_id)
            return [k for k, v in store.items() if v.get("document_id") == document_id]

    def delete_by_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        id_set = set(ids)
        with self._lock:
            for path in self._dir.glob("*.json"):
                try:
                    store = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                filtered = {k: v for k, v in store.items() if k not in id_set and v.get("chunk_id") not in id_set}
                if len(filtered) != len(store):
                    path.write_text(json.dumps(filtered), encoding="utf-8")

    def delete_by_document(self, organization_id: str, document_id: str) -> None:
        with self._lock:
            store = self._load(organization_id)
            filtered = {k: v for k, v in store.items() if v.get("document_id") != document_id}
            self._save(organization_id, filtered)

    def delete_organization(self, organization_id: str) -> None:
        with self._lock:
            path = self._org_file(organization_id)
            if path.exists():
                path.unlink()

    def health_check(self) -> dict[str, Any]:
        total = 0
        for path in self._dir.glob("*.json"):
            try:
                total += len(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return {
            "ok": True,
            "backend": self.backend_name,
            "is_fallback": self.is_fallback,
            "collection_name": self.collection_name,
            "persist_dir": str(self._dir.resolve()),
            "vector_count": total,
        }

    def stats(self, organization_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            files = [self._org_file(organization_id)] if organization_id else list(self._dir.glob("*.json"))
            total = 0
            docs: set[str] = set()
            pub = 0
            internal = 0
            for path in files:
                if not path.exists():
                    continue
                try:
                    store = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                total += len(store)
                for entry in store.values():
                    if entry.get("document_id"):
                        docs.add(str(entry["document_id"]))
                    vis = (entry.get("metadata") or {}).get("visibility")
                    if vis == "public":
                        pub += 1
                    elif vis == "internal":
                        internal += 1
        return {
            "backend": self.backend_name,
            "collection_name": self.collection_name,
            "total_vectors": total,
            "scoped_vectors": total,
            "distinct_documents": len(docs),
            "public_vectors": pub,
            "internal_vectors": internal,
        }

    def query(
        self,
        *,
        organization_id: str,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[VectorHit]:
        with self._lock:
            store = self._load(organization_id)
        if not store or not query_embedding:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0 or math.isnan(q_norm):
            return []
        q = q / q_norm

        hits: list[VectorHit] = []
        for entry in store.values():
            if entry.get("organization_id") != organization_id:
                continue
            meta = entry.get("metadata") or {}
            if filters:
                skip = False
                for key, val in filters.items():
                    if val is None:
                        continue
                    candidate = entry.get(key) if key in ("document_id", "document_name") else meta.get(key)
                    if isinstance(val, list):
                        if candidate not in val:
                            skip = True
                            break
                    elif candidate != val:
                        skip = True
                        break
                if skip:
                    continue

            emb = entry.get("embedding") or []
            if len(emb) != len(query_embedding):
                continue
            v = np.asarray(emb, dtype=np.float32)
            v_norm = float(np.linalg.norm(v))
            if v_norm == 0:
                continue
            cosine = float(np.dot(q, v / v_norm))
            score = max(0.0, min(1.0, cosine))
            hits.append(
                VectorHit(
                    chunk_id=entry["chunk_id"],
                    document_id=entry["document_id"],
                    document_name=entry["document_name"],
                    content=entry["content"],
                    score=round(score, 4),
                    metadata=meta,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


_embedder_singleton: Optional[EmbeddingProvider] = None
_vector_store_singleton: Optional[VectorStore] = None
_init_lock = threading.Lock()


def get_embedding_provider(force_provider: Optional[str] = None) -> EmbeddingProvider:
    """Return a cached singleton embedding provider; never silently masks TF-IDF as semantic."""
    global _embedder_singleton
    with _init_lock:
        if _embedder_singleton is not None and not force_provider:
            return _embedder_singleton
        settings = get_settings()
        raw_desired = (force_provider or settings.resolved_embedding_backend).strip().lower()
        is_st = raw_desired in ("sentence_transformers", "sentence-transformers", "st", "minilm")
        if is_st:
            try:
                provider = SentenceTransformerEmbeddingProvider(
                    model_name=settings.embedding_model,
                    device=settings.embedding_device,
                    batch_size=settings.embedding_batch_size,
                )
                if not force_provider:
                    _embedder_singleton = provider
                logger.info(
                    "Embedding provider initialized.",
                    extra={
                        "embedding_backend": provider.backend_name,
                        "embedding_device": provider.device,
                        "embedding_dim": provider.embedding_dim,
                        "init_latency_ms": provider.init_latency_ms,
                        "is_fallback": False,
                    },
                )
                return provider
            except Exception as exc:
                logger.warning(
                    "SentenceTransformers unavailable (%s); falling back explicitly to local-hashed-tfidf.",
                    exc,
                )
        fallback = LocalHashedEmbeddingProvider()
        if not force_provider:
            _embedder_singleton = fallback
        return fallback


def get_vector_store() -> VectorStore:
    global _vector_store_singleton
    with _init_lock:
        if _vector_store_singleton is not None:
            return _vector_store_singleton
        settings = get_settings()
        desired = settings.resolved_vector_store_backend
        persist_dir = settings.resolved_chroma_persist_dir
        collection_name = settings.chroma_collection_name
        if desired == "local-cosine":
            store = LocalCosineVectorStore(persist_dir, collection_name="local_cosine")
            logger.info("Using vector store: %s (explicit configuration).", store.backend_name)
            _vector_store_singleton = store
            return store
        try:
            store = ChromaVectorStore(persist_dir=persist_dir, collection_name=collection_name)
            logger.info(
                "Using vector store: %s (collection=%s, persist_dir=%s).",
                store.backend_name,
                store.collection_name,
                store.persist_dir,
            )
            _vector_store_singleton = store
            return store
        except Exception as exc:
            logger.warning(
                "ChromaDB unavailable (%s); falling back explicitly to local-cosine store.",
                exc,
            )
            _vector_store_singleton = LocalCosineVectorStore(persist_dir, collection_name="local_cosine")
            return _vector_store_singleton


def reset_rag_singletons() -> None:
    """Test helper to reset cached providers."""
    global _embedder_singleton, _vector_store_singleton
    with _init_lock:
        _embedder_singleton = None
        _vector_store_singleton = None
