from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Callable, Iterable, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from .constants import (
    EXCLUDED_SECTIONS,
    METRIC_ALIASES,
    NARRATIVE_CORE_SECTIONS,
)
from .schemas import (
    Chunk,
    DocType,
    Document,
    Evidence,
    QuerySpec,
    RetrievalStrategy,
    RouteDecision,
    RouteType,
    SubqueryPlan,
)


EmbeddingFn = Callable[[list[str]], list[list[float]]]


class EvidenceRetriever:
    def __init__(
        self,
        documents: list[Document],
        embedding_fn: Optional[EmbeddingFn] = None,
        chunk_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        keyword_weight: float = 0.6,
        vector_weight: float = 0.4,
    ) -> None:
        self.documents = documents
        self.embedding_fn = embedding_fn
        self.chunk_path = Path(chunk_path) if chunk_path else None
        self.embedding_path = Path(embedding_path) if embedding_path else None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.keyword_weight = keyword_weight
        self.vector_weight = vector_weight

        self.financial_documents = [
            doc for doc in documents if doc.doc_type == DocType.FINANCIAL_STATEMENT
        ]
        self.narrative_documents = [
            doc
            for doc in documents
            if doc.doc_type == DocType.NARRATIVE
            and doc.section_title in NARRATIVE_CORE_SECTIONS
        ]

        self.narrative_chunks = (
            self._load_chunks(self.chunk_path)
            if self.chunk_path and self.chunk_path.exists()
            else self._chunk_narrative_documents(self.narrative_documents)
        )
        self._chunk_vectors: Optional[list[list[float]]] = (
            self._load_embeddings(self.embedding_path)
            if self.embedding_path and self.embedding_path.exists()
            else None
        )

    def retrieve(self, route: RouteDecision, query_spec: QuerySpec) -> list[Evidence]:
        if route.requires_subqueries:
            return self._retrieve_subqueries(route, query_spec)

        if route.retrieval_strategy == RetrievalStrategy.DIRECT_LOOKUP:
            return self._retrieve_direct_lookup(
                years=route.year_filter,
                target_sections=route.target_sections,
                metric=route.metric,
            )

        if route.retrieval_strategy == RetrievalStrategy.PER_YEAR_DIRECT_LOOKUP:
            return self._retrieve_per_year_direct_lookup(
                years=route.year_filter,
                target_sections=route.target_sections,
                metric=route.metric,
            )

        if route.retrieval_strategy == RetrievalStrategy.SECTION_FILTERED_RETRIEVAL:
            return self._retrieve_section_filtered(route, query_spec)

        return []

    def _retrieve_subqueries(
        self,
        route: RouteDecision,
        query_spec: QuerySpec,
    ) -> list[Evidence]:
        merged: list[Evidence] = []
        for subquery in route.subqueries:
            sub_route = RouteDecision(
                answer_mode=route.answer_mode,
                route_type=subquery.route_type,
                target_sections=subquery.target_sections,
                retrieval_strategy=subquery.retrieval_strategy,
                year_filter=subquery.year_filter,
                metric=subquery.metric,
                statement_type=subquery.statement_type,
                requires_subqueries=False,
                debug_info={"subquery_name": subquery.name, "intent": subquery.intent},
            )
            evidences = self.retrieve(sub_route, query_spec)
            for evidence in evidences:
                evidence.metadata["subquery_name"] = subquery.name
            merged.extend(evidences)
        return self._deduplicate_evidences(merged)

    def _retrieve_direct_lookup(
        self,
        *,
        years: list[int],
        target_sections: list[str],
        metric: str | None,
    ) -> list[Evidence]:
        evidences: list[Evidence] = []
        for doc in self.financial_documents:
            if years and doc.year not in years:
                continue
            if target_sections and doc.section_title not in target_sections:
                continue
            evidences.append(
                self._document_to_evidence(
                    doc,
                    score=1.0,
                    snippet=self._extract_metric_snippet(doc.text, metric),
                )
            )
        return evidences

    def _retrieve_per_year_direct_lookup(
        self,
        *,
        years: list[int],
        target_sections: list[str],
        metric: str | None,
    ) -> list[Evidence]:
        ordered_years = years or sorted({doc.year for doc in self.financial_documents}, reverse=True)
        evidences: list[Evidence] = []
        for year in ordered_years:
            matches = self._retrieve_direct_lookup(
                years=[year],
                target_sections=target_sections,
                metric=metric,
            )
            evidences.extend(matches)
        return evidences

    def _retrieve_section_filtered(
        self,
        route: RouteDecision,
        query_spec: QuerySpec,
        top_k: int = 6,
    ) -> list[Evidence]:
        candidate_chunks = self._filter_chunks(
            self.narrative_chunks,
            years=route.year_filter,
            sections=route.target_sections,
        )
        if not candidate_chunks:
            return []

        keyword_evidences = self._keyword_retrieve(candidate_chunks, query_spec, top_k=top_k)
        vector_evidences = self._vector_retrieve(candidate_chunks, query_spec, top_k=top_k)
        fused = self._fuse_evidences(keyword_evidences, vector_evidences, top_k=top_k)
        return fused

    def _chunk_narrative_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            raw_chunks = self._split_text_to_chunks(doc.text)
            for idx, text in enumerate(raw_chunks):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.year}:{doc.section_id}:{idx}",
                        symbol=doc.symbol,
                        year=doc.year,
                        section_title=doc.section_title,
                        section_id=doc.section_id,
                        text=text,
                        chunk_index=idx,
                        metadata={
                            "form_type": doc.form_type,
                            "doc_type": doc.doc_type,
                        },
                    )
                )
        return chunks

    def _split_text_to_chunks(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", cleaned) if part.strip()]
        if len(paragraphs) <= 1:
            paragraphs = [part.strip() for part in cleaned.split("\n") if part.strip()]

        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            if len(paragraph) > self.chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(self._split_large_paragraph(paragraph))
                continue

            candidate = paragraph if not current else f"{current}\n\n{paragraph}"
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                chunks.append(current.strip())
                current = self._with_overlap(current, paragraph)

        if current:
            chunks.append(current.strip())

        return [chunk for chunk in chunks if chunk]

    def _split_large_paragraph(self, paragraph: str) -> list[str]:
        step = max(self.chunk_size - self.chunk_overlap, 1)
        return [
            paragraph[start : start + self.chunk_size].strip()
            for start in range(0, len(paragraph), step)
            if paragraph[start : start + self.chunk_size].strip()
        ]

    def _with_overlap(self, previous_chunk: str, paragraph: str) -> str:
        overlap = previous_chunk[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
        return f"{overlap}\n\n{paragraph}".strip()

    def _filter_chunks(
        self,
        chunks: list[Chunk],
        *,
        years: list[int],
        sections: list[str],
    ) -> list[Chunk]:
        filtered: list[Chunk] = []
        for chunk in chunks:
            if years and chunk.year not in years:
                continue
            if sections and chunk.section_title not in sections:
                continue
            if chunk.section_title in EXCLUDED_SECTIONS:
                continue
            filtered.append(chunk)
        return filtered

    def _keyword_retrieve(
        self,
        chunks: list[Chunk],
        query_spec: QuerySpec,
        *,
        top_k: int,
    ) -> list[Evidence]:
        weighted_terms = self._build_query_terms(query_spec)
        scored: list[Evidence] = []

        for chunk in chunks:
            score = self._score_chunk_keyword(chunk.text, weighted_terms)
            if score <= 0:
                continue
            scored.append(
                Evidence(
                    year=chunk.year,
                    section_title=chunk.section_title,
                    snippet=chunk.text,
                    score=score,
                    metadata={
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "source": "keyword",
                    },
                )
            )

        scored.sort(key=lambda evidence: evidence.score, reverse=True)
        return scored[:top_k]

    def _vector_retrieve(
        self,
        chunks: list[Chunk],
        query_spec: QuerySpec,
        *,
        top_k: int,
    ) -> list[Evidence]:
        if self.embedding_fn is None or not chunks:
            return []

        chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
        self._ensure_chunk_vectors()
        if self._chunk_vectors is None:
            return []

        all_chunk_ids = [chunk.chunk_id for chunk in self.narrative_chunks]
        allowed_indices = [
            idx for idx, chunk_id in enumerate(all_chunk_ids) if chunk_id in chunk_map
        ]
        if not allowed_indices:
            return []

        query_vector = self.embedding_fn([query_spec.normalized_query])[0]
        scored: list[Evidence] = []

        for idx in allowed_indices:
            chunk = self.narrative_chunks[idx]
            vector = self._chunk_vectors[idx]
            score = self._cosine_similarity(query_vector, vector)
            scored.append(
                Evidence(
                    year=chunk.year,
                    section_title=chunk.section_title,
                    snippet=chunk.text,
                    score=score,
                    metadata={
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "source": "vector",
                    },
                )
            )

        scored.sort(key=lambda evidence: evidence.score, reverse=True)
        return scored[:top_k]

    def _fuse_evidences(
        self,
        keyword_evidences: list[Evidence],
        vector_evidences: list[Evidence],
        *,
        top_k: int,
    ) -> list[Evidence]:
        merged: dict[str, Evidence] = {}

        for evidence in keyword_evidences:
            key = self._evidence_key(evidence)
            merged[key] = Evidence(
                year=evidence.year,
                section_title=evidence.section_title,
                snippet=evidence.snippet,
                score=evidence.score * self.keyword_weight,
                metadata={**evidence.metadata, "sources": ["keyword"]},
            )

        for evidence in vector_evidences:
            key = self._evidence_key(evidence)
            if key in merged:
                merged[key].score += evidence.score * self.vector_weight
                merged[key].metadata.setdefault("sources", []).append("vector")
            else:
                merged[key] = Evidence(
                    year=evidence.year,
                    section_title=evidence.section_title,
                    snippet=evidence.snippet,
                    score=evidence.score * self.vector_weight,
                    metadata={**evidence.metadata, "sources": ["vector"]},
                )

        fused = sorted(merged.values(), key=lambda evidence: evidence.score, reverse=True)
        return fused[:top_k]

    def _build_query_terms(self, query_spec: QuerySpec) -> dict[str, float]:
        terms: dict[str, float] = {}

        for token in self._tokenize(query_spec.normalized_query):
            if len(token) >= 2:
                terms[token] = max(terms.get(token, 0.0), 1.0)

        for keyword_group in query_spec.matched_keywords.values():
            for keyword in keyword_group:
                keyword_norm = keyword.lower().strip()
                if keyword_norm:
                    terms[keyword_norm] = max(terms.get(keyword_norm, 0.0), 1.5)

        for topic in query_spec.matched_topics:
            terms[topic] = max(terms.get(topic, 0.0), 1.2)

        if query_spec.metric:
            terms[query_spec.metric] = max(terms.get(query_spec.metric, 0.0), 1.4)

        return terms

    def _score_chunk_keyword(self, text: str, weighted_terms: dict[str, float]) -> float:
        lowered = text.lower()
        score = 0.0
        for term, weight in weighted_terms.items():
            count = lowered.count(term)
            if count:
                score += min(count, 3) * weight
        return score

    def _ensure_chunk_vectors(self) -> None:
        if self.embedding_fn is None or self._chunk_vectors is not None:
            return
        texts = [chunk.text for chunk in self.narrative_chunks]
        self._chunk_vectors = self.embedding_fn(texts)

    def _load_chunks(self, path: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                payload = json.loads(line)
                chunks.append(
                    Chunk(
                        chunk_id=payload["chunk_id"],
                        symbol=payload["symbol"],
                        year=int(payload["year"]),
                        section_title=payload["section_title"],
                        section_id=int(payload["section_id"]),
                        text=payload["text"],
                        chunk_index=int(payload["chunk_index"]),
                        metadata=payload.get("metadata", {}),
                    )
                )
        return chunks

    def _load_embeddings(self, path: Path) -> list[list[float]]:
        if np is None:
            raise ImportError("读取 embedding 需要安装 numpy。")
        array = np.load(path)
        return array.tolist()

    def _document_to_evidence(
        self,
        doc: Document,
        *,
        score: float,
        snippet: str,
    ) -> Evidence:
        return Evidence(
            year=doc.year,
            section_title=doc.section_title,
            snippet=snippet,
            score=score,
            metadata={
                "section_id": doc.section_id,
                "doc_type": doc.doc_type,
                "source": "direct_lookup",
            },
        )

    def _extract_metric_snippet(self, text: str, metric: str | None) -> str:
        if metric is None:
            return text
        lines = [line for line in text.splitlines() if line.strip()]
        aliases = METRIC_ALIASES.get(metric, [metric])
        matched = [
            line
            for line in lines
            if any(alias.lower() in line.lower() for alias in aliases)
        ]
        if matched:
            return "\n".join(matched[:5])
        return text

    def _deduplicate_evidences(self, evidences: list[Evidence]) -> list[Evidence]:
        best: dict[str, Evidence] = {}
        for evidence in evidences:
            key = self._evidence_key(evidence)
            if key not in best or evidence.score > best[key].score:
                best[key] = evidence
        return sorted(best.values(), key=lambda evidence: evidence.score, reverse=True)

    def _evidence_key(self, evidence: Evidence) -> str:
        chunk_id = evidence.metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)
        return f"{evidence.year}:{evidence.section_title}:{hash(evidence.snippet)}"

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z_]+|\d+|[\u4e00-\u9fff]{2,}", text.lower())

    def _cosine_similarity(self, vec_a: Iterable[float], vec_b: Iterable[float]) -> float:
        a = list(vec_a)
        b = list(vec_b)
        if not a or not b or len(a) != len(b):
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
