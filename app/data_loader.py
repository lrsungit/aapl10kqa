from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .constants import EXCLUDED_SECTIONS, FINANCIAL_STATEMENT_SECTIONS, NARRATIVE_CORE_SECTIONS
from .schemas import DocType, Document


class DataLoader:
    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)

    def load(self) -> list[Document]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")

        suffix = self.data_path.suffix.lower()
        if suffix == ".csv":
            rows = self._load_csv()
        elif suffix == ".json":
            rows = self._load_json()
        else:
            raise ValueError(f"不支持的数据格式: {suffix}")

        return [self._row_to_document(row) for row in rows]

    def _load_csv(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self.data_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                rows.append(dict(row))
        return rows

    def _load_json(self) -> list[dict[str, Any]]:
        raw = json.loads(self.data_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw]

        if isinstance(raw, dict):
            for value in raw.values():
                if isinstance(value, list):
                    return [dict(item) for item in value]

        raise ValueError("JSON 结构不符合预期，无法解析为记录列表。")

    def _row_to_document(self, row: dict[str, Any]) -> Document:
        section_title = str(row["section_title"])
        return Document(
            symbol=str(row["symbol"]),
            year=int(row["file_fiscal_year"]),
            form_type=str(row["form_type"]),
            section_title=section_title,
            section_id=int(row["section_id"]),
            text=str(row["section_text"]),
            doc_type=self._infer_doc_type(section_title),
            metadata={
                "source_path": str(self.data_path),
            },
        )

    def _infer_doc_type(self, section_title: str) -> DocType:
        if section_title in EXCLUDED_SECTIONS:
            return DocType.EXCLUDED

        if section_title in FINANCIAL_STATEMENT_SECTIONS.values():
            return DocType.FINANCIAL_STATEMENT

        if section_title in NARRATIVE_CORE_SECTIONS:
            return DocType.NARRATIVE

        return DocType.EXCLUDED
