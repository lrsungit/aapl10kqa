from __future__ import annotations

from .constants import FINANCIAL_STATEMENT_SECTIONS, INTENT_TO_SECTIONS
from .schemas import (
    AnswerMode,
    Intent,
    QuerySpec,
    RetrievalStrategy,
    RouteDecision,
    RouteType,
    StatementType,
    SubqueryPlan,
)


class QueryRouter:
    def route(
        self,
        query_spec: QuerySpec,
        answer_mode: AnswerMode = AnswerMode.DETERMINISTIC,
    ) -> RouteDecision:
        if self._needs_multi_step(query_spec):
            return self._build_multi_step_plan(query_spec, answer_mode)

        if query_spec.intent == Intent.FINANCIAL_NUMERIC:
            return self._build_financial_numeric_plan(query_spec, answer_mode)

        if query_spec.intent == Intent.FINANCIAL_TREND:
            return self._build_financial_trend_plan(query_spec, answer_mode)

        return self._build_narrative_plan(query_spec, answer_mode)

    def _needs_multi_step(self, query_spec: QuerySpec) -> bool:
        return (
            query_spec.intent == Intent.FINANCIAL_TREND
            and query_spec.needs_explanation
            and query_spec.statement_type is not None
        )

    def _build_multi_step_plan(
        self,
        query_spec: QuerySpec,
        answer_mode: AnswerMode,
    ) -> RouteDecision:
        years = self._resolve_year_filter(query_spec)
        financial_section = self._resolve_financial_section(query_spec.statement_type)

        subqueries = [
            SubqueryPlan(
                name="financial_trend_lookup",
                intent=Intent.FINANCIAL_TREND,
                route_type=RouteType.FINANCIAL_DIRECT,
                target_sections=[financial_section] if financial_section else [],
                retrieval_strategy=RetrievalStrategy.PER_YEAR_DIRECT_LOOKUP,
                year_filter=years,
                metric=query_spec.metric,
                statement_type=query_spec.statement_type,
            ),
            SubqueryPlan(
                name="management_explanation_lookup",
                intent=Intent.MANAGEMENT_EXPLANATION,
                route_type=RouteType.NARRATIVE_RETRIEVAL,
                target_sections=INTENT_TO_SECTIONS[Intent.MANAGEMENT_EXPLANATION],
                retrieval_strategy=RetrievalStrategy.SECTION_FILTERED_RETRIEVAL,
                year_filter=years,
                metric=query_spec.metric,
            ),
        ]

        return RouteDecision(
            answer_mode=answer_mode,
            route_type=RouteType.MULTI_STEP,
            target_sections=[],
            retrieval_strategy=RetrievalStrategy.SECTION_FILTERED_RETRIEVAL,
            year_filter=years,
            metric=query_spec.metric,
            statement_type=query_spec.statement_type,
            requires_subqueries=True,
            subqueries=subqueries,
            debug_info={
                "reason": "financial_trend_with_explanation",
                "intent": query_spec.intent,
            },
        )

    def _build_financial_numeric_plan(
        self,
        query_spec: QuerySpec,
        answer_mode: AnswerMode,
    ) -> RouteDecision:
        section = self._resolve_financial_section(query_spec.statement_type)
        return RouteDecision(
            answer_mode=answer_mode,
            route_type=RouteType.FINANCIAL_DIRECT,
            target_sections=[section] if section else [],
            retrieval_strategy=RetrievalStrategy.DIRECT_LOOKUP,
            year_filter=self._resolve_year_filter(query_spec),
            metric=query_spec.metric,
            statement_type=query_spec.statement_type,
            debug_info={"intent": query_spec.intent},
        )

    def _build_financial_trend_plan(
        self,
        query_spec: QuerySpec,
        answer_mode: AnswerMode,
    ) -> RouteDecision:
        section = self._resolve_financial_section(query_spec.statement_type)
        return RouteDecision(
            answer_mode=answer_mode,
            route_type=RouteType.FINANCIAL_DIRECT,
            target_sections=[section] if section else [],
            retrieval_strategy=RetrievalStrategy.PER_YEAR_DIRECT_LOOKUP,
            year_filter=self._resolve_year_filter(query_spec),
            metric=query_spec.metric,
            statement_type=query_spec.statement_type,
            debug_info={"intent": query_spec.intent},
        )

    def _build_narrative_plan(
        self,
        query_spec: QuerySpec,
        answer_mode: AnswerMode,
    ) -> RouteDecision:
        return RouteDecision(
            answer_mode=answer_mode,
            route_type=RouteType.NARRATIVE_RETRIEVAL,
            target_sections=INTENT_TO_SECTIONS.get(
                query_spec.intent,
                INTENT_TO_SECTIONS[Intent.OTHER],
            ),
            retrieval_strategy=RetrievalStrategy.SECTION_FILTERED_RETRIEVAL,
            year_filter=self._resolve_year_filter(query_spec),
            metric=query_spec.metric,
            statement_type=query_spec.statement_type,
            debug_info={
                "intent": query_spec.intent,
                "topics": query_spec.matched_topics,
            },
        )

    def _resolve_year_filter(self, query_spec: QuerySpec) -> list[int]:
        if query_spec.year_range:
            return query_spec.year_range
        if query_spec.year is not None:
            return [query_spec.year]
        return []

    def _resolve_financial_section(
        self,
        statement_type: StatementType | None,
    ) -> str | None:
        if statement_type is None:
            return None
        return FINANCIAL_STATEMENT_SECTIONS.get(statement_type)
