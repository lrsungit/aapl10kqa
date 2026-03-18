from __future__ import annotations

from .schemas import Intent, StatementType


AVAILABLE_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]


NARRATIVE_CORE_SECTIONS = [
    "Item 1 Business",
    "Item 1A Risk Factors",
    "Item 3 Legal Proceedings",
    "Item 7 Management’s Discussion and Analysis of Financial Condition and Results of Operations (MD&A)",
    "Item 8 Financial Statements and Supplementary Data",
]


FINANCIAL_STATEMENT_SECTIONS = {
    StatementType.INCOME_STATEMENT: "Income Statement Income Statement",
    StatementType.BALANCE_SHEET: "Balance Sheet Balance Sheet",
    StatementType.CASH_FLOW_STATEMENT: "Cash Flow Statement Cash Flow Statement",
}


EXCLUDED_SECTIONS = [
    "Item 10 Directors, Executive Officers and Corporate Governance",
    "Item 11 Executive Compensation",
    "Item 12 Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "Item 13 Certain Relationships and Related Transactions, and Director Independence",
    "Item 14 Principal Accountant Fees and Services",
    "Item 1B Unresolved Staff Comments",
    "Item 4 Mine Safety Disclosures",
    "Item 6 Selected Financial Data / Reserved",
    "Signature SIGNATURE",
]


INTENT_TO_SECTIONS = {
    Intent.FINANCIAL_NUMERIC: [
        FINANCIAL_STATEMENT_SECTIONS[StatementType.INCOME_STATEMENT],
        FINANCIAL_STATEMENT_SECTIONS[StatementType.BALANCE_SHEET],
        FINANCIAL_STATEMENT_SECTIONS[StatementType.CASH_FLOW_STATEMENT],
    ],
    Intent.FINANCIAL_TREND: [
        FINANCIAL_STATEMENT_SECTIONS[StatementType.INCOME_STATEMENT],
        FINANCIAL_STATEMENT_SECTIONS[StatementType.BALANCE_SHEET],
        FINANCIAL_STATEMENT_SECTIONS[StatementType.CASH_FLOW_STATEMENT],
        "Item 7 Management’s Discussion and Analysis of Financial Condition and Results of Operations (MD&A)",
    ],
    Intent.BUSINESS_OVERVIEW: ["Item 1 Business"],
    Intent.RISK_ANALYSIS: ["Item 1A Risk Factors"],
    Intent.MANAGEMENT_EXPLANATION: [
        "Item 7 Management’s Discussion and Analysis of Financial Condition and Results of Operations (MD&A)",
        "Item 8 Financial Statements and Supplementary Data",
    ],
    Intent.LEGAL_PROCEEDINGS: ["Item 3 Legal Proceedings"],
    Intent.OTHER: NARRATIVE_CORE_SECTIONS,
}


STATEMENT_ALIASES = {
    StatementType.INCOME_STATEMENT: [
        "income statement",
        "利润表",
        "损益表",
    ],
    StatementType.BALANCE_SHEET: [
        "balance sheet",
        "资产负债表",
    ],
    StatementType.CASH_FLOW_STATEMENT: [
        "cash flow statement",
        "现金流量表",
        "现金流表",
    ],
}


METRIC_ALIASES = {
    "revenue": ["revenue", "net sales", "营收", "收入", "销售额"],
    "gross_profit": ["gross profit", "毛利", "毛利润"],
    "operating_income": ["operating income", "营业利润", "经营利润"],
    "net_income": ["net income", "利润", "净利润"],
    "eps": ["eps", "earnings per share", "每股收益"],
    "total_assets": ["total assets", "总资产", "资产总额"],
    "total_liabilities": ["total liabilities", "总负债", "负债总额"],
    "cash_and_cash_equivalents": [
        "cash and cash equivalents",
        "现金及现金等价物",
        "现金",
    ],
    "shareholders_equity": ["shareholders' equity", "stockholders' equity", "股东权益"],
    "operating_cash_flow": [
        "operating cash flow",
        "net cash from operating activities",
        "经营活动现金流",
    ],
    "investing_cash_flow": [
        "investing cash flow",
        "net cash from investing activities",
        "投资活动现金流",
    ],
    "financing_cash_flow": [
        "financing cash flow",
        "net cash from financing activities",
        "融资活动现金流",
    ],
    "stock_repurchases": ["stock repurchases", "repurchases of common stock", "回购"],
    "dividends": ["dividends", "payments of dividends", "分红", "股息"],
}


METRIC_TO_STATEMENT = {
    "revenue": StatementType.INCOME_STATEMENT,
    "gross_profit": StatementType.INCOME_STATEMENT,
    "operating_income": StatementType.INCOME_STATEMENT,
    "net_income": StatementType.INCOME_STATEMENT,
    "eps": StatementType.INCOME_STATEMENT,
    "total_assets": StatementType.BALANCE_SHEET,
    "total_liabilities": StatementType.BALANCE_SHEET,
    "cash_and_cash_equivalents": StatementType.BALANCE_SHEET,
    "shareholders_equity": StatementType.BALANCE_SHEET,
    "operating_cash_flow": StatementType.CASH_FLOW_STATEMENT,
    "investing_cash_flow": StatementType.CASH_FLOW_STATEMENT,
    "financing_cash_flow": StatementType.CASH_FLOW_STATEMENT,
    "stock_repurchases": StatementType.CASH_FLOW_STATEMENT,
    "dividends": StatementType.CASH_FLOW_STATEMENT,
}


COMPARISON_KEYWORDS = [
    "变化",
    "趋势",
    "对比",
    "比较",
    "相比",
    "增长",
    "下降",
    "增加",
    "减少",
    "波动",
    "change",
    "trend",
    "compare",
    "increase",
    "decrease",
]


EXPLANATION_KEYWORDS = [
    "为什么",
    "原因",
    "解释",
    "怎么看",
    "怎么理解",
    "背后",
    "how",
    "why",
    "reason",
    "explain",
    "management discussion",
]


TOPIC_KEYWORDS = {
    "business": [
        "业务",
        "产品",
        "服务",
        "市场",
        "分部",
        "主营",
        "business",
        "products",
        "services",
        "segments",
    ],
    "risk": [
        "风险",
        "risk",
        "供应链",
        "关税",
        "竞争",
        "监管风险",
        "宏观经济",
        "geopolitical",
        "supply chain",
        "tariff",
    ],
    "mda": [
        "管理层",
        "md&a",
        "讨论与分析",
        "经营表现",
        "经营情况",
        "业绩",
        "management",
        "performance",
        "results of operations",
    ],
    "legal": [
        "诉讼",
        "法律",
        "监管调查",
        "proceedings",
        "litigation",
        "investigation",
        "legal",
    ],
}


RELATIVE_YEAR_PATTERNS = {
    "近三年": 3,
    "最近三年": 3,
    "过去三年": 3,
    "last 3 years": 3,
}
