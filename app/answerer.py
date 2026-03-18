from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

from .constants import METRIC_ALIASES
from .schemas import AnswerMode, AnswerResult, Evidence, Intent, QuerySpec, RouteDecision


METRIC_LABELS = {
    "revenue": "营收",
    "gross_profit": "毛利润",
    "operating_income": "营业利润",
    "net_income": "净利润",
    "eps": "每股收益",
    "total_assets": "总资产",
    "total_liabilities": "总负债",
    "cash_and_cash_equivalents": "现金及现金等价物",
    "shareholders_equity": "股东权益",
    "operating_cash_flow": "经营活动现金流",
    "investing_cash_flow": "投资活动现金流",
    "financing_cash_flow": "融资活动现金流",
    "stock_repurchases": "股票回购",
    "dividends": "分红",
}


class DeterministicAnswerer:
    def __init__(self, max_citations: int = 5) -> None:
        self.max_citations = max_citations

    def answer(
        self,
        query_spec: QuerySpec,
        route: RouteDecision,
        evidences: list[Evidence],
    ) -> AnswerResult:
        if not evidences:
            return self._build_result(
                "未在当前 10-K 数据中检索到足够证据回答该问题。",
                evidences=[],
                debug_info={"fallback_reason": "no_evidence"},
            )

        if route.requires_subqueries or any(
            evidence.metadata.get("subquery_name") for evidence in evidences
        ):
            answer = self._answer_multi_step(query_spec, evidences)
            return self._build_result(
                answer,
                evidences,
                debug_info={"intent": str(query_spec.intent)},
            )

        if query_spec.intent == Intent.FINANCIAL_NUMERIC:
            answer = self._answer_financial_numeric(query_spec, evidences)
        elif query_spec.intent == Intent.FINANCIAL_TREND:
            answer = self._answer_financial_trend(query_spec, evidences)
        elif query_spec.intent == Intent.BUSINESS_OVERVIEW:
            answer = self._answer_narrative_list(
                evidences,
                intro="根据检索到的 10-K 披露，Apple 的核心业务要点包括：",
            )
        elif query_spec.intent == Intent.RISK_ANALYSIS:
            answer = self._answer_narrative_list(
                evidences,
                intro="根据检索到的 10-K 披露，Apple 的主要风险点包括：",
            )
        elif query_spec.intent == Intent.LEGAL_PROCEEDINGS:
            answer = self._answer_narrative_list(
                evidences,
                intro="根据检索到的 10-K 披露，与法律诉讼和监管事项相关的要点包括：",
            )
        elif query_spec.intent == Intent.MANAGEMENT_EXPLANATION:
            answer = self._answer_management_explanation(evidences)
        else:
            answer = self._answer_narrative_list(
                evidences,
                intro="根据检索到的 10-K 证据，相关要点包括：",
            )

        return self._build_result(
            answer,
            evidences,
            debug_info={"intent": str(query_spec.intent)},
        )

    def _answer_financial_numeric(
        self,
        query_spec: QuerySpec,
        evidences: list[Evidence],
    ) -> str:
        primary = evidences[0]
        value = self._extract_primary_value(primary.snippet)
        metric_label = self._metric_label(query_spec.metric)
        if value is None:
            return (
                f"已定位到 {primary.year} 年的 `{primary.section_title}`，"
                f"但未能稳定抽取 `{metric_label}` 的数值，请查看引用片段。"
            )

        return (
            f"Apple 在 {primary.year} 年的{metric_label}为 {value}。"
            f"该结果来自 `{primary.section_title}`。"
        )

    def _answer_financial_trend(
        self,
        query_spec: QuerySpec,
        evidences: list[Evidence],
    ) -> str:
        series = self._build_year_value_series(evidences)
        metric_label = self._metric_label(query_spec.metric)
        if not series:
            first = evidences[0]
            return (
                f"已定位到相关财务报表，但未能稳定抽取 `{metric_label}` 的年度数值。"
                f"建议查看 `{first.section_title}` 的引用片段。"
            )

        values_text = "；".join(f"{year} 年为 {value}" for year, value, _ in series)
        trend_text = self._describe_trend([numeric for _, _, numeric in series])
        return f"Apple 的{metric_label}在所选年份中的表现为：{values_text}。整体来看，{trend_text}。"

    def _answer_multi_step(
        self,
        query_spec: QuerySpec,
        evidences: list[Evidence],
    ) -> str:
        grouped: dict[str, list[Evidence]] = defaultdict(list)
        for evidence in evidences:
            grouped[str(evidence.metadata.get("subquery_name", "main"))].append(evidence)

        trend_part = ""
        explanation_part = ""

        if grouped.get("financial_trend_lookup"):
            trend_part = self._answer_financial_trend(
                query_spec,
                grouped["financial_trend_lookup"],
            )
        if grouped.get("management_explanation_lookup"):
            explanation_part = self._answer_management_explanation(
                grouped["management_explanation_lookup"]
            )

        parts = [part for part in [trend_part, explanation_part] if part]
        if parts:
            return "\n\n".join(parts)

        return "已检索到相关证据，但不足以生成稳定的多步回答，请查看引用片段。"

    def _answer_management_explanation(self, evidences: list[Evidence]) -> str:
        reasons = self._select_reason_sentences(evidences, limit=3)
        if not reasons:
            return self._answer_narrative_list(
                evidences,
                intro="根据检索到的 MD&A 证据，相关解释性信息包括：",
            )

        lines = "\n".join(f"- {reason}" for reason in reasons)
        return f"根据 MD&A 披露，管理层给出的主要解释包括：\n{lines}"

    def _answer_narrative_list(self, evidences: list[Evidence], intro: str) -> str:
        points = self._select_summary_sentences(evidences, limit=3)
        if not points:
            return "已检索到相关章节，但证据不足以支持稳定归纳，请查看引用片段。"
        body = "\n".join(f"- {point}" for point in points)
        return f"{intro}\n{body}"

    def _build_year_value_series(
        self,
        evidences: list[Evidence],
    ) -> list[tuple[int, str, float]]:
        best_by_year: dict[int, tuple[str, float, float]] = {}
        for evidence in evidences:
            value = self._extract_primary_value(evidence.snippet)
            if value is None:
                continue
            numeric = self._to_float(value)
            current = best_by_year.get(evidence.year)
            if current is None or evidence.score > current[2]:
                best_by_year[evidence.year] = (value, numeric, evidence.score)

        series = [
            (year, payload[0], payload[1])
            for year, payload in sorted(best_by_year.items(), key=lambda item: item[0])
        ]
        return series

    def _describe_trend(self, values: list[float]) -> str:
        if len(values) <= 1:
            return "整体变化有限"

        directions = []
        for previous, current in zip(values, values[1:]):
            if previous == 0:
                directions.append(0)
                continue
            ratio = (current - previous) / abs(previous)
            if abs(ratio) < 0.02:
                directions.append(0)
            elif ratio > 0:
                directions.append(1)
            else:
                directions.append(-1)

        non_zero = [direction for direction in directions if direction != 0]
        if not non_zero:
            return "整体基本稳定"
        if all(direction >= 0 for direction in directions):
            return "整体呈上升趋势"
        if all(direction <= 0 for direction in directions):
            return "整体呈下降趋势"
        if len(non_zero) >= 2 and non_zero[0] == -1 and non_zero[-1] == 1:
            return "整体呈先降后升的波动趋势"
        if len(non_zero) >= 2 and non_zero[0] == 1 and non_zero[-1] == -1:
            return "整体呈先升后降的波动趋势"
        return "整体呈波动变化"

    def _select_summary_sentences(
        self,
        evidences: list[Evidence],
        *,
        limit: int,
    ) -> list[str]:
        candidates: list[tuple[float, str]] = []
        seen: set[str] = set()

        for evidence in evidences:
            for sentence in self._split_sentences(evidence.snippet):
                cleaned = self._clean_sentence(sentence)
                if len(cleaned) < 20:
                    continue
                key = cleaned.lower()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((evidence.score, cleaned))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [sentence for _, sentence in candidates[:limit]]

    def _select_reason_sentences(
        self,
        evidences: list[Evidence],
        *,
        limit: int,
    ) -> list[str]:
        reason_keywords = [
            "due to",
            "primarily",
            "because",
            "driven by",
            "impacted by",
            "reflecting",
            "原因",
            "由于",
            "主要因为",
            "主要受",
            "受...影响",
            "增长",
            "下降",
        ]
        candidates: list[tuple[float, str]] = []
        seen: set[str] = set()

        for evidence in evidences:
            for sentence in self._split_sentences(evidence.snippet):
                cleaned = self._clean_sentence(sentence)
                if len(cleaned) < 20:
                    continue
                lowered = cleaned.lower()
                if not any(keyword in lowered or keyword in cleaned for keyword in reason_keywords):
                    continue
                key = cleaned.lower()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((evidence.score, cleaned))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [sentence for _, sentence in candidates[:limit]]

    def _split_sentences(self, text: str) -> list[str]:
        normalized = text.replace("\n", " ")
        parts = re.split(r"(?<=[。！？.!?])\s+|;\s+|:\s+", normalized)
        return [part.strip(" -\t") for part in parts if part.strip()]

    def _clean_sentence(self, sentence: str) -> str:
        cleaned = re.sub(r"\s+", " ", sentence).strip()
        return cleaned[:240]

    def _extract_primary_value(self, snippet: str) -> Optional[str]:
        tokens = re.findall(r"\(?\$?\d[\d,]*(?:\.\d+)?\)?", snippet)
        filtered = [token for token in tokens if not self._looks_like_year(token)]
        candidates = filtered or tokens
        if not candidates:
            return None
        return candidates[0]

    def _looks_like_year(self, token: str) -> bool:
        normalized = token.replace("$", "").replace(",", "").strip("()")
        if not normalized.isdigit():
            return False
        value = int(normalized)
        return 2000 <= value <= 2100

    def _to_float(self, token: str) -> float:
        normalized = token.replace("$", "").replace(",", "").strip()
        negative = normalized.startswith("(") and normalized.endswith(")")
        normalized = normalized.strip("()")
        value = float(normalized)
        return -value if negative else value

    def _metric_label(self, metric: str | None) -> str:
        if metric is None:
            return "目标指标"
        return METRIC_LABELS.get(metric, METRIC_ALIASES.get(metric, [metric])[0])

    def _build_result(
        self,
        answer: str,
        evidences: list[Evidence],
        debug_info: dict,
    ) -> AnswerResult:
        return AnswerResult(
            mode=AnswerMode.DETERMINISTIC,
            answer=answer,
            citations=self._build_citations(evidences),
            debug_info=debug_info,
        )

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
