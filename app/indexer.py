from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from .constants import NARRATIVE_CORE_SECTIONS
from .schemas import Chunk, DocType, Document


EmbeddingFn = Callable[[list[str]], list[list[float]]]


class NarrativeIndexer:
    def __init__(
        self,
        documents: list[Document],
        output_dir: str | Path,
        embedding_fn: Optional[EmbeddingFn] = None,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
    ) -> None:
        self.documents = documents
        self.output_dir = Path(output_dir)
        self.embedding_fn = embedding_fn
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build(self) -> dict[str, str]:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        narrative_docs = self.select_narrative_documents()
        chunks = self.chunk_documents(narrative_docs)
        chunk_path = self.save_chunks(chunks)

        artifacts: dict[str, str] = {
            "chunk_path": str(chunk_path),
        }

        if self.embedding_fn is not None:
            embeddings = self.embed_chunks(chunks)
            embedding_path = self.save_embeddings(embeddings)
            artifacts["embedding_path"] = str(embedding_path)

        meta_path = self.save_meta(
            {
                "document_count": len(narrative_docs),
                "chunk_count": len(chunks),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "has_embeddings": self.embedding_fn is not None,
                "sections": sorted({doc.section_title for doc in narrative_docs}),
            }
        )
        artifacts["meta_path"] = str(meta_path)
        return artifacts

    def select_narrative_documents(self) -> list[Document]:
        return [
            doc
            for doc in self.documents
            if doc.doc_type == DocType.NARRATIVE
            and doc.section_title in NARRATIVE_CORE_SECTIONS
        ]

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            for idx, text in enumerate(self.split_text_to_chunks(doc.text)):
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

    def split_text_to_chunks(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        paragraphs = [part.strip() for part in cleaned.split("\n\n") if part.strip()]
        if len(paragraphs) <= 1:
            paragraphs = [part.strip() for part in cleaned.splitlines() if part.strip()]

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

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        if self.embedding_fn is None:
            raise ValueError("embedding_fn 未配置，无法生成向量。")
        texts = [chunk.text for chunk in chunks]
        return self.embedding_fn(texts)

    def save_chunks(self, chunks: list[Chunk]) -> Path:
        path = self.output_dir / "narrative_chunks.jsonl"
        with path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "symbol": chunk.symbol,
                    "year": chunk.year,
                    "section_title": chunk.section_title,
                    "section_id": chunk.section_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                }
                file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path

    def save_embeddings(self, embeddings: list[list[float]]) -> Path:
        if np is None:
            raise ImportError("保存 embedding 需要安装 numpy。")
        path = self.output_dir / "narrative_embeddings.npy"
        np.save(path, np.array(embeddings, dtype="float32"))
        return path

    def save_meta(self, meta: dict) -> Path:
        path = self.output_dir / "narrative_meta.json"
        path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
