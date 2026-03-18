from __future__ import annotations

from pathlib import Path
from typing import Optional

from .answerer import DeterministicAnswerer
from .data_loader import DataLoader
from .llm_answerer import LLMAnswerer
from .llm_client import OpenAICompatibleClient
from .parser import QueryParser
from .retriever import EmbeddingFn, EvidenceRetriever
from .router import QueryRouter
from .schemas import AnswerMode, AnswerResult


class QAEngine:
    def __init__(
        self,
        retriever: EvidenceRetriever,
        *,
        parser: Optional[QueryParser] = None,
        router: Optional[QueryRouter] = None,
        answerer: Optional[DeterministicAnswerer] = None,
        llm_answerer: Optional[LLMAnswerer] = None,
        answer_mode: AnswerMode = AnswerMode.DETERMINISTIC,
    ) -> None:
        self.retriever = retriever
        self.parser = parser or QueryParser()
        self.router = router or QueryRouter()
        self.answerer = answerer or DeterministicAnswerer()
        self.llm_answerer = llm_answerer
        self.answer_mode = answer_mode

    @classmethod
    def from_data_path(
        cls,
        data_path: str | Path,
        *,
        chunk_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
        embedding_fn: EmbeddingFn | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        llm_api_key: str | None = None,
        llm_timeout: float = 15.0,
        answer_mode: AnswerMode = AnswerMode.DETERMINISTIC,
    ) -> "QAEngine":
        documents = DataLoader(data_path).load()
        parser = QueryParser(available_years=sorted({doc.year for doc in documents}))
        retriever = EvidenceRetriever(
            documents=documents,
            embedding_fn=embedding_fn,
            chunk_path=chunk_path,
            embedding_path=embedding_path,
        )
        deterministic_answerer = DeterministicAnswerer()
        llm_answerer = None
        if llm_base_url:
            llm_client = OpenAICompatibleClient(
                base_url=llm_base_url,
                model=llm_model,
                api_key=llm_api_key,
                timeout=llm_timeout,
            )
            llm_answerer = LLMAnswerer(
                llm_client,
                fallback_answerer=deterministic_answerer,
            )
        return cls(
            retriever,
            parser=parser,
            router=QueryRouter(),
            answerer=deterministic_answerer,
            llm_answerer=llm_answerer,
            answer_mode=answer_mode,
        )

    def ask(self, query: str, answer_mode: AnswerMode | None = None) -> AnswerResult:
        selected_mode = answer_mode or self.answer_mode
        query_spec = self.parser.parse(query)
        route = self.router.route(query_spec, answer_mode=selected_mode)
        evidences = self.retriever.retrieve(route, query_spec)
        if selected_mode == AnswerMode.LLM_ENHANCED and self.llm_answerer is not None:
            result = self.llm_answerer.answer(query_spec, route, evidences)
        else:
            result = self.answerer.answer(query_spec, route, evidences)
        result.debug_info.update(
            {
                "requested_mode": str(selected_mode),
                "configured_default_mode": str(self.answer_mode),
                "actual_mode": str(result.mode),
                "query_spec": self._serialize_query_spec(query_spec),
                "route": self._serialize_route(route),
                "evidence_count": len(evidences),
            }
        )
        return result

    def _serialize_query_spec(self, query_spec) -> dict:
        return {
            "raw_query": query_spec.raw_query,
            "normalized_query": query_spec.normalized_query,
            "intent": str(query_spec.intent),
            "year": query_spec.year,
            "year_range": query_spec.year_range,
            "statement_type": str(query_spec.statement_type) if query_spec.statement_type else None,
            "metric": query_spec.metric,
            "needs_comparison": query_spec.needs_comparison,
            "needs_explanation": query_spec.needs_explanation,
            "matched_topics": query_spec.matched_topics,
            "matched_keywords": query_spec.matched_keywords,
        }

    def _serialize_route(self, route) -> dict:
        return {
            "answer_mode": str(route.answer_mode),
            "route_type": str(route.route_type),
            "target_sections": route.target_sections,
            "retrieval_strategy": str(route.retrieval_strategy),
            "year_filter": route.year_filter,
            "metric": route.metric,
            "statement_type": str(route.statement_type) if route.statement_type else None,
            "requires_subqueries": route.requires_subqueries,
            "subqueries": [
                {
                    "name": subquery.name,
                    "intent": str(subquery.intent),
                    "route_type": str(subquery.route_type),
                    "target_sections": subquery.target_sections,
                    "retrieval_strategy": str(subquery.retrieval_strategy),
                    "year_filter": subquery.year_filter,
                    "metric": subquery.metric,
                    "statement_type": (
                        str(subquery.statement_type) if subquery.statement_type else None
                    ),
                }
                for subquery in route.subqueries
            ],
            "debug_info": route.debug_info,
        }
