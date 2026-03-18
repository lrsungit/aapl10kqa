from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

from .constants import (
    AVAILABLE_YEARS,
    COMPARISON_KEYWORDS,
    EXPLANATION_KEYWORDS,
    METRIC_ALIASES,
    METRIC_TO_STATEMENT,
    RELATIVE_YEAR_PATTERNS,
    STATEMENT_ALIASES,
    TOPIC_KEYWORDS,
)
from .schemas import Intent, QuerySpec, StatementType


class QueryParser:
    def __init__(self, available_years: Optional[list[int]] = None) -> None:
        self.available_years = sorted(available_years or AVAILABLE_YEARS)

    def parse(self, query: str) -> QuerySpec:
        normalized_query = self._normalize_query(query)
        matched_keywords: dict[str, list[str]] = defaultdict(list)

        year, year_range = self._extract_years(normalized_query, matched_keywords)
        metric = self._extract_metric(normalized_query, matched_keywords)
        statement_type = self._extract_statement_type(
            normalized_query,
            metric,
            matched_keywords,
        )
        needs_comparison = self._contains_keywords(
            normalized_query,
            COMPARISON_KEYWORDS,
            matched_keywords,
            "comparison",
        )
        needs_explanation = self._contains_keywords(
            normalized_query,
            EXPLANATION_KEYWORDS,
            matched_keywords,
            "explanation",
        )
        matched_topics = self._extract_topics(normalized_query, matched_keywords)
        intent = self._resolve_intent(
            metric=metric,
            statement_type=statement_type,
            needs_comparison=needs_comparison,
            needs_explanation=needs_explanation,
            matched_topics=matched_topics,
        )

        if year is None and len(year_range) == 1:
            year = year_range[0]

        return QuerySpec(
            raw_query=query,
            normalized_query=normalized_query,
            intent=intent,
            year=year,
            year_range=year_range,
            statement_type=statement_type,
            metric=metric,
            needs_comparison=needs_comparison,
            needs_explanation=needs_explanation,
            matched_topics=matched_topics,
            matched_keywords=dict(matched_keywords),
        )

    def _normalize_query(self, query: str) -> str:
        normalized = query.strip().lower()
        normalized = normalized.replace("（", "(").replace("）", ")")
        normalized = normalized.replace("，", ",").replace("。", ".")
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _extract_years(
        self,
        query: str,
        matched_keywords: dict[str, list[str]],
    ) -> tuple[Optional[int], list[int]]:
        years = sorted({int(match) for match in re.findall(r"20\d{2}", query)})
        valid_years = [year for year in years if year in self.available_years]
        if valid_years:
            matched_keywords["year"].extend(str(year) for year in valid_years)
            if len(valid_years) == 1:
                return valid_years[0], valid_years
            return None, self._expand_year_range(valid_years)

        for phrase, count in RELATIVE_YEAR_PATTERNS.items():
            if phrase in query:
                year_range = self.available_years[-count:]
                matched_keywords["year"].append(phrase)
                return None, year_range

        return None, []

    def _expand_year_range(self, years: list[int]) -> list[int]:
        if len(years) < 2:
            return years
        if years[-1] - years[0] == len(years) - 1:
            return list(range(years[0], years[-1] + 1))
        return years

    def _extract_metric(
        self,
        query: str,
        matched_keywords: dict[str, list[str]],
    ) -> Optional[str]:
        for metric, aliases in METRIC_ALIASES.items():
            for alias in aliases:
                if alias.lower() in query:
                    matched_keywords["metric"].append(alias)
                    return metric
        return None

    def _extract_statement_type(
        self,
        query: str,
        metric: Optional[str],
        matched_keywords: dict[str, list[str]],
    ) -> Optional[StatementType]:
        for statement_type, aliases in STATEMENT_ALIASES.items():
            for alias in aliases:
                if alias.lower() in query:
                    matched_keywords["statement_type"].append(alias)
                    return statement_type

        if metric and metric in METRIC_TO_STATEMENT:
            inferred = METRIC_TO_STATEMENT[metric]
            matched_keywords["statement_type"].append(f"inferred:{inferred}")
            return inferred

        return None

    def _contains_keywords(
        self,
        query: str,
        keywords: list[str],
        matched_keywords: dict[str, list[str]],
        bucket: str,
    ) -> bool:
        found = [keyword for keyword in keywords if keyword.lower() in query]
        if found:
            matched_keywords[bucket].extend(found)
            return True
        return False

    def _extract_topics(
        self,
        query: str,
        matched_keywords: dict[str, list[str]],
    ) -> list[str]:
        topic_scores: list[tuple[str, int]] = []
        for topic, keywords in TOPIC_KEYWORDS.items():
            hits = [keyword for keyword in keywords if keyword.lower() in query]
            if hits:
                matched_keywords[f"topic:{topic}"].extend(hits)
                topic_scores.append((topic, len(hits)))

        topic_scores.sort(key=lambda item: item[1], reverse=True)
        return [topic for topic, _ in topic_scores]

    def _resolve_intent(
        self,
        *,
        metric: Optional[str],
        statement_type: Optional[StatementType],
        needs_comparison: bool,
        needs_explanation: bool,
        matched_topics: list[str],
    ) -> Intent:
        if metric or statement_type:
            if needs_comparison:
                return Intent.FINANCIAL_TREND
            if needs_explanation and "mda" in matched_topics:
                return Intent.MANAGEMENT_EXPLANATION
            return Intent.FINANCIAL_NUMERIC

        if matched_topics:
            primary_topic = matched_topics[0]
            if primary_topic == "risk":
                return Intent.RISK_ANALYSIS
            if primary_topic == "business":
                return Intent.BUSINESS_OVERVIEW
            if primary_topic == "mda":
                return Intent.MANAGEMENT_EXPLANATION
            if primary_topic == "legal":
                return Intent.LEGAL_PROCEEDINGS

        if needs_explanation:
            return Intent.MANAGEMENT_EXPLANATION

        return Intent.OTHER
