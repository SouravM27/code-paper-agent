import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from ingestion.code_chunker import ASTCodeChunker
from ingestion.pdf_parser import SectionAwarePDFParser
from retrieval.hybrid_store import HybridRetriever


def prepare_code_docs(repo_path: str, max_chars: int = 2000) -> List[Dict[str, Any]]:
    chunker = ASTCodeChunker(max_chars=max_chars)
    chunks = chunker.chunk_repository(repo_path)
    docs = []
    for c in chunks:
        enriched_text = f"File: {c.file_path} | Symbol: {c.symbol_name}\n{c.content}"
        docs.append(
            {
                "id": c.chunk_id,
                "text": enriched_text,
                "metadata": {
                    "source_type": "code",
                    "file_path": c.file_path,
                    "symbol_name": c.symbol_name,
                    "node_type": c.node_type,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                },
            }
        )
    return docs


def prepare_paper_docs(pdf_path: str, max_chars: int = 1200, overlap_chars: int = 200) -> List[Dict[str, Any]]:
    parser = SectionAwarePDFParser(
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        skip_references=True,
    )
    chunks = parser.parse_pdf(pdf_path)
    docs = []
    for c in chunks:
        page_label = f"p.{c.page_start}" if c.page_start == c.page_end else f"pp.{c.page_start}-{c.page_end}"
        enriched_text = f"Paper: {c.file_path} | Section: {c.section_title} ({page_label})\n{c.content}"
        docs.append(
            {
                "id": c.chunk_id,
                "text": enriched_text,
                "metadata": {
                    "source_type": "paper",
                    "file_path": c.file_path,
                    "section_title": c.section_title,
                    "chunk_type": c.chunk_type,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                },
            }
        )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ingestion for code repository and PDF paper.")
    parser.add_argument("--repo", default="data/repo", help="Path to cloned repository")
    parser.add_argument("--pdf", default="data/paper.pdf", help="Path to research paper PDF")
    parser.add_argument("--db", default="./qdrant_db", help="Path to local Qdrant database")
    parser.add_argument("--reset", action="store_true", help="Wipe existing Qdrant DB before indexing")
    args = parser.parse_args()

    db_dir = Path(args.db)
    if args.reset and db_dir.exists():
        shutil.rmtree(db_dir)
        print(f"Cleared existing database at '{args.db}'.")

    code_docs = prepare_code_docs(args.repo) if Path(args.repo).exists() else []
    paper_docs = prepare_paper_docs(args.pdf) if Path(args.pdf).exists() else []

    print(f"Prepared {len(code_docs)} code chunks and {len(paper_docs)} paper chunks.")

    with HybridRetriever(db_path=args.db) as retriever:
        if code_docs:
            retriever.upsert_documents(code_docs)
        if paper_docs:
            retriever.upsert_documents(paper_docs)

        stats = retriever.get_stats()
        print(
            f"\nQdrant Verified Totals -> Total: {stats['total']} "
            f"(Code: {stats['code']} | Paper: {stats['paper']})"
        )


if __name__ == "__main__":
    main()