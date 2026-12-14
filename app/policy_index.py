from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import CONFIG, ROOT
from app.db import connect, utc_now


def load_policy_chunks() -> tuple[list[dict[str, str]], str]:
    policy_dir = ROOT / CONFIG["retrieval"]["policies_dir"]
    files = sorted(policy_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No markdown policies found in {policy_dir}")
    fingerprint = hashlib.sha256()
    chunks: list[dict[str, str]] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        fingerprint.update(path.name.encode("utf-8"))
        fingerprint.update(content.encode("utf-8"))
        lines = content.splitlines()
        policy_id = "UNKNOWN"
        title = path.stem
        for line in lines:
            match = re.match(r"^#\s+([A-Z]{2,3}-\d+)\s+[—-]\s+(.+)$", line)
            if match:
                policy_id, title = match.groups()
                break
        current_section = title
        body: list[str] = []
        for line in lines[1:]:
            section_match = re.match(r"^##\s+(.+)$", line)
            if section_match:
                if body:
                    chunks.append(
                        _chunk(path.name, policy_id, current_section, "\n".join(body))
                    )
                current_section = section_match.group(1).strip()
                body = [line]
            else:
                body.append(line)
        if body:
            chunks.append(_chunk(path.name, policy_id, current_section, "\n".join(body)))
    return chunks, fingerprint.hexdigest()


def _chunk(source: str, policy_id: str, section: str, body: str) -> dict[str, str]:
    return {
        "source": source,
        "policy_id": policy_id,
        "section": section,
        "text": f"{policy_id} — {section}\n{body.strip()}",
    }


@dataclass(frozen=True)
class SearchResult:
    chunks: list[dict[str, Any]]
    query_embedding: list[float]
    embedding_ms: float
    retrieval_ms: float
    rerank_ms: float


class PolicyIndex:
    def __init__(self) -> None:
        self.encoder = TextEmbedding(
            model_name=CONFIG["retrieval"]["embedding_model"],
            cache_dir=str(ROOT / "data" / "embedding_models"),
        )
        chroma_path = ROOT / CONFIG["retrieval"]["chroma_dir"]
        chroma_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(chroma_path))
        chunks, self.policy_version = load_policy_chunks()
        self.collection = self.client.get_or_create_collection(
            name=f"policies_{self.policy_version[:16]}",
            metadata={"hnsw:space": "cosine"},
        )
        self.chunks = chunks
        self.chunk_ids_by_index = [self._chunk_id(chunk) for chunk in self.chunks]
        self.chunk_ids = dict(zip(self.chunk_ids_by_index, self.chunks))
        self.tokenized_chunks = [self._tokenize(chunk["text"]) for chunk in self.chunks]
        self.document_lengths = [len(tokens) for tokens in self.tokenized_chunks]
        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.tokenized_chunks:
            self.document_frequency.update(set(tokens))
        self.reranker: TextCrossEncoder | None = None
        self.ingestion_duration_ms = self._ensure_index()

    @staticmethod
    def _chunk_id(chunk: dict[str, str]) -> str:
        return hashlib.sha256(
            f"{chunk['source']}:{chunk['policy_id']}:{chunk['section']}".encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _cached_reranker_path(model_name: str, cache_dir: Path) -> Path | None:
        repository = "models--" + model_name.replace("/", "--")
        snapshots = cache_dir / repository / "snapshots"
        required_files = ("onnx/model.onnx", "tokenizer.json", "tokenizer_config.json")
        candidates: list[Path] = []
        if snapshots.is_dir():
            candidates = [
                snapshot
                for snapshot in snapshots.iterdir()
                if snapshot.is_dir()
                and all(
                    (snapshot / filename).is_file()
                    and (snapshot / filename).stat().st_size > 0
                    for filename in required_files
                )
            ]
        return (
            max(candidates, key=lambda path: path.stat().st_mtime)
            if candidates
            else None
        )

    def _ensure_index(self) -> float:
        if self.collection.count() > 0:
            return 0.0
        started = time.perf_counter()
        vectors = list(self.encoder.embed([chunk["text"] for chunk in self.chunks]))
        self.collection.add(
            ids=self.chunk_ids_by_index,
            embeddings=[vector.tolist() for vector in vectors],
            documents=[chunk["text"] for chunk in self.chunks],
            metadatas=[
                {key: chunk[key] for key in ("source", "policy_id", "section")}
                for chunk in self.chunks
            ],
        )
        duration_ms = (time.perf_counter() - started) * 1000
        assumed_volume = CONFIG["cost_assumptions"][
            "assumed_query_volume_for_ingestion_amortization"
        ]
        with connect() as connection:
            connection.execute(
                """INSERT INTO ingestion_runs
                   (policy_version, chunk_count, duration_ms,
                    amortization_query_volume, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    self.policy_version,
                    len(self.chunks),
                    duration_ms,
                    assumed_volume,
                    utc_now(),
                ),
            )
        return duration_ms

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.casefold())

    def embed_query(self, query: str) -> tuple[list[float], float]:
        started = time.perf_counter()
        vector = next(self.encoder.embed([query]))
        embedding_ms = (time.perf_counter() - started) * 1000
        return vector.tolist(), embedding_ms

    def _bm25(self, query: str, top_k: int) -> list[tuple[int, float]]:
        query_terms = set(self._tokenize(query))
        document_count = len(self.tokenized_chunks)
        k1 = CONFIG["retrieval"]["bm25_k1"]
        b = CONFIG["retrieval"]["bm25_b"]
        scored: list[tuple[int, float]] = []
        for index, tokens in enumerate(self.tokenized_chunks):
            term_counts = Counter(tokens)
            score = 0.0
            for term in query_terms:
                frequency = term_counts[term]
                if frequency == 0:
                    continue
                df = self.document_frequency[term]
                inverse_frequency = log(
                    1 + (document_count - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + k1 * (
                    1 - b + b * self.document_lengths[index] / self.average_document_length
                )
                score += inverse_frequency * frequency * (k1 + 1) / denominator
            scored.append((index, score))
        return sorted(scored, key=lambda item: (-item[1], item[0]))[:top_k]

    def search(
        self,
        query: str,
        top_k: int,
        hybrid: bool = False,
        query_embedding: list[float] | None = None,
        embedding_ms: float | None = None,
    ) -> SearchResult:
        if query_embedding is None:
            query_embedding, measured_embedding_ms = self.embed_query(query)
            embedding_ms = measured_embedding_ms
        elif embedding_ms is None:
            embedding_ms = 0.0
        started = time.perf_counter()
        dense_k = (
            min(CONFIG["retrieval"]["hybrid_candidates"], self.collection.count())
            if hybrid
            else min(top_k, self.collection.count())
        )
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=dense_k,
            include=["documents", "metadatas", "distances"],
        )
        dense: dict[str, tuple[int, dict[str, Any]]] = {}
        if result["documents"] and result["documents"][0]:
            for rank, (text, metadata, distance, chunk_id) in enumerate(
                zip(
                    result["documents"][0],
                    result["metadatas"][0],
                    result["distances"][0],
                    result["ids"][0],
                ),
                start=1,
            ):
                dense[chunk_id] = (
                    rank,
                    {
                        "text": text,
                        "source": metadata["source"],
                        "policy_id": metadata["policy_id"],
                        "section": metadata["section"],
                        "distance": float(distance),
                    },
                )
        if not hybrid:
            chunks = [item[1] for item in dense.values()]
            retrieval_ms = (time.perf_counter() - started) * 1000
            return SearchResult(
                chunks=chunks,
                query_embedding=query_embedding,
                embedding_ms=embedding_ms,
                retrieval_ms=retrieval_ms,
                rerank_ms=0.0,
            )

        sparse_hits = self._bm25(
            query,
            min(CONFIG["retrieval"]["hybrid_candidates"], len(self.chunks)),
        )
        sparse = {
            self.chunk_ids_by_index[chunk_index]: (rank, score)
            for rank, (chunk_index, score) in enumerate(sparse_hits, start=1)
        }
        rrf_constant = CONFIG["retrieval"]["rrf_constant"]
        candidate_ids = set(dense) | set(sparse)
        fused = sorted(
            candidate_ids,
            key=lambda chunk_id: (
                -(
                    (1 / (rrf_constant + dense[chunk_id][0]) if chunk_id in dense else 0)
                    + (1 / (rrf_constant + sparse[chunk_id][0]) if chunk_id in sparse else 0)
                ),
                chunk_id,
            ),
        )[: CONFIG["retrieval"]["rerank_candidates"]]
        candidates: list[dict[str, Any]] = []
        for chunk_id in fused:
            if chunk_id in dense:
                candidates.append(dense[chunk_id][1])
            else:
                candidates.append({**self.chunk_ids[chunk_id], "distance": None})
        retrieval_ms = (time.perf_counter() - started) * 1000

        rerank_started = time.perf_counter()
        if self.reranker is None:
            model_name = CONFIG["retrieval"]["reranker_model"]
            cache_dir = ROOT / "data" / "embedding_models"
            cached_model = self._cached_reranker_path(model_name, cache_dir)
            self.reranker = TextCrossEncoder(
                model_name=model_name,
                cache_dir=str(cache_dir),
                specific_model_path=str(cached_model) if cached_model else None,
            )
        rerank_scores = list(
            self.reranker.rerank(query, [chunk["text"] for chunk in candidates])
        )
        if len(rerank_scores) != len(candidates):
            raise RuntimeError("Cross-encoder returned a different number of scores than candidates.")
        reranked = [
            chunk
            for _, chunk in sorted(
                zip(rerank_scores, candidates), key=lambda item: item[0], reverse=True
            )
        ][:top_k]
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        return SearchResult(
            chunks=reranked,
            query_embedding=query_embedding,
            embedding_ms=embedding_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )
