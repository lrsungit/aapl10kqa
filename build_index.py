from __future__ import annotations

import argparse
from pathlib import Path

from app.data_loader import DataLoader
from app.indexer import NarrativeIndexer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 narrative 离线索引")
    parser.add_argument(
        "--data-path",
        default="aapl_10k.csv",
        help="原始数据路径，支持 csv/json，默认 aapl_10k.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/index",
        help="索引输出目录，默认 data/index",
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-m3",
        help="embedding 模型名，默认 BAAI/bge-m3",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="embedding 批大小，默认 4",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="chunk 大小，默认 1200 字符",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="chunk overlap，默认 200 字符",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="只构建 chunks，不生成 embeddings",
    )
    return parser.parse_args()


def build_embedding_fn(model_name: str, batch_size: int):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "缺少依赖 `sentence-transformers`。请先安装：pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name)

    def embedding_fn(texts: list[str]) -> list[list[float]]:
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vectors.tolist()

    return embedding_fn


def main() -> int:
    args = parse_args()

    loader = DataLoader(args.data_path)
    documents = loader.load()

    embedding_fn = None
    if not args.no_embeddings:
        embedding_fn = build_embedding_fn(args.embedding_model, args.batch_size)

    indexer = NarrativeIndexer(
        documents=documents,
        output_dir=Path(args.output_dir),
        embedding_fn=embedding_fn,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    artifacts = indexer.build()

    print("离线索引构建完成:")
    for key, value in artifacts.items():
        print(f"- {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
