import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from ingestion.code_chunker import ASTCodeChunker
from retrieval.hybrid_store import HybridRetriever

if __name__ == "__main__":
    chunker = ASTCodeChunker(max_chars=2000)
    code_chunks = chunker.chunk_repository("data/repo")
    print(f"Extracted {len(code_chunks)} AST code chunks.")

    # Format chunks with symbol header so both BM25 and dense models see file + symbol names
    docs = []
    for c in code_chunks:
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

    query = "How is multi-head self-attention forward pass implemented?"
    with HybridRetriever(db_path="./qdrant_db") as retriever:
        retriever.upsert_documents(docs)
        results = retriever.search(query=query, top_k=3, source_filter="code")

    print(f"\nTop results for: '{query}'\n" + "-" * 60)
    for r in results:
        print(
            f"[{r['rerank_score']:.3f}] {r['file_path']}:{r['start_line']}-{r['end_line']} "
            f"({r['symbol_name']})"
        )