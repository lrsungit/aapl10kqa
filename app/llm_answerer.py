from __future__ import annotations

import json

from .answerer import DeterministicAnswerer
from .llm_client import OpenAICompatibleClient
from .schemas import AnswerMode, AnswerResult, Evidence, QuerySpec, RouteDecision


class LLMAnswerer:
    def __init__(
        self,
        client: OpenAICompatibleClient,
        *,
        fallback_answerer: DeterministicAnswerer | None = None,
        max_citations: int = 5,
    ) -> None:
        self.client = client
        self.fallback_answerer = fallback_answerer or DeterministicAnswerer(
            max_citations=max_citations
        )
        self.max_citations = max_citations

    def answer(
        self,
        query_spec: QuerySpec,
        route: RouteDecision,
        evidences: list[Evidence],
    ) -> AnswerResult:
        if not evidences:
            return self.fallback_answerer.answer(query_spec, route, evidences)

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query_spec, route, evidences)

        try:
            answer = self.client.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            fallback = self.fallback_answerer.answer(query_spec, route, evidences)
            fallback.debug_info.update(
                {
                    "requested_mode": str(AnswerMode.LLM_ENHANCED),
                    "actual_mode": str(fallback.mode),
                    "fallback_reason": str(exc),
                }
            )
            return fallback

        return AnswerResult(
            mode=AnswerMode.LLM_ENHANCED,
            answer=answer,
            citations=self._build_citations(evidences),
            debug_info={
                "requested_mode": str(AnswerMode.LLM_ENHANCED),
                "actual_mode": str(AnswerMode.LLM_ENHANCED),
                "llm_endpoint": self.client.base_url,
                "llm_model": self.client.model,
            },
        )

    def _build_system_prompt(self) -> str:
        return (
            "你是一个严格基于 10-K 证据回答问题的金融问答助手。"
            "你只能使用给定证据作答，不要引入证据之外的信息。"
            "如果证据不足，请明确说明“证据不足以支持明确结论”。"
            "请使用简洁中文回答，并在关键结论后附上证据编号，例如 [1][2]。"
        )

    def _build_user_prompt(
        self,
        query_spec: QuerySpec,
        route: RouteDecision,
        evidences: list[Evidence],
    ) -> str:
        evidence_blocks = []
        for idx, evidence in enumerate(evidences[: self.max_citations], start=1):
            evidence_blocks.append(
                f"[{idx}] year={evidence.year}, section={evidence.section_title}, "
                f"score={round(evidence.score, 4)}\n{evidence.snippet}"
            )
        evidence_text = "\n\n".join(evidence_blocks)

        return (
            f"问题：\n{query_spec.raw_query}\n\n"
            f"结构化理解：\n{json.dumps(self._serialize_query_spec(query_spec), ensure_ascii=False, indent=2)}\n\n"
            f"检索计划：\n{json.dumps(self._serialize_route(route), ensure_ascii=False, indent=2)}\n\n"
            f"证据：\n{evidence_text}\n\n"
            "输出要求：\n"
            "1. 只基于证据回答\n"
            "2. 使用中文\n"
            "3. 回答尽量简洁\n"
            "4. 在关键结论后使用 [1] [2] 这种形式引用证据\n"
            "5. 若证据不足，直接说明证据不足\n"
        )

    def _serialize_query_spec(self, query_spec: QuerySpec) -> dict:
        return {
            "intent": str(query_spec.intent),
            "year": query_spec.year,
            "year_range": query_spec.year_range,
            "statement_type": (
                str(query_spec.statement_type) if query_spec.statement_type else None
            ),
            "metric": query_spec.metric,
            "needs_comparison": query_spec.needs_comparison,
            "needs_explanation": query_spec.needs_explanation,
            "matched_topics": query_spec.matched_topics,
        }

    def _serialize_route(self, route: RouteDecision) -> dict:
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
        }

    def _build_citations(self, evidences: list[Evidence]) -> list[dict]:
        citations = []
        for evidence in evidences[: self.max_citations]:
            citations.append(
                {
                    "year": evidence.year,
                    "section_title": evidence.section_title,
                    "snippet": evidence.snippet[:280],
                    "score": round(evidence.score, 4),
                    "source": evidence.metadata.get("source"),
                    "subquery_name": evidence.metadata.get("subquery_name"),
                }
            )
        return citations
