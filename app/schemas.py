from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional


class DocType(StrEnum):
    NARRATIVE = "narrative"
    FINANCIAL_STATEMENT = "financial_statement"
    EXCLUDED = "excluded"


class Intent(StrEnum):
    FINANCIAL_NUMERIC = "financial_numeric"
    FINANCIAL_TREND = "financial_trend"
    BUSINESS_OVERVIEW = "business_overview"
    RISK_ANALYSIS = "risk_analysis"
    MANAGEMENT_EXPLANATION = "management_explanation"
    LEGAL_PROCEEDINGS = "legal_proceedings"
    OTHER = "other"


class StatementType(StrEnum):
    INCOME_STATEMENT = "income_statement"
    BALANCE_SHEET = "balance_sheet"
    CASH_FLOW_STATEMENT = "cash_flow_statement"


class AnswerMode(StrEnum):
    DETERMINISTIC = "deterministic"
    LLM_ENHANCED = "llm_enhanced"


class RouteType(StrEnum):
    FINANCIAL_DIRECT = "financial_direct"
    NARRATIVE_RETRIEVAL = "narrative_retrieval"
    MULTI_STEP = "multi_step"


class RetrievalStrategy(StrEnum):
    DIRECT_LOOKUP = "direct_lookup"
    PER_YEAR_DIRECT_LOOKUP = "per_year_direct_lookup"
    SECTION_FILTERED_RETRIEVAL = "section_filtered_retrieval"


@dataclass(slots=True)
class Document:
    symbol: str
    year: int
    form_type: str
    section_title: str
    section_id: int
    text: str
    doc_type: DocType
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    symbol: str
    year: int
    section_title: str
    section_id: int
    text: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QuerySpec:
    raw_query: str
    normalized_query: str
    intent: Intent
    year: Optional[int] = None
    year_range: list[int] = field(default_factory=list)
    statement_type: Optional[StatementType] = None
    metric: Optional[str] = None
    needs_comparison: bool = False
    needs_explanation: bool = False
    matched_topics: list[str] = field(default_factory=list)
    matched_keywords: dict[str, list[str]] = field(default_factory=dict)


@dataclass(slots=True)
class Evidence:
    year: int
    section_title: str
    snippet: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SubqueryPlan:
    name: str
    intent: Intent
    route_type: RouteType
    target_sections: list[str]
    retrieval_strategy: RetrievalStrategy
    year_filter: list[int] = field(default_factory=list)
    metric: Optional[str] = None
    statement_type: Optional[StatementType] = None


@dataclass(slots=True)
class RouteDecision:
    answer_mode: AnswerMode
    route_type: RouteType
    target_sections: list[str]
    retrieval_strategy: RetrievalStrategy
    year_filter: list[int] = field(default_factory=list)
    metric: Optional[str] = None
    statement_type: Optional[StatementType] = None
    requires_subqueries: bool = False
    subqueries: list[SubqueryPlan] = field(default_factory=list)
    debug_info: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnswerResult:
    mode: AnswerMode
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    debug_info: dict[str, Any] = field(default_factory=dict)
