import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from ingestion.pdf_parser import SectionAwarePDFParser
from retrieval.hybrid_store import HybridRetriever

if __name__ == "__main__":
    parser = SectionAwarePDFParser(max_chars=1200, overlap_chars=200, skip_references=True)
    paper_chunks = parser.parse_pdf("data/paper.pdf")

    prose_count = sum(1 for c in paper_chunks if c.chunk_type == "prose")
    table_count = sum(1 for c in paper_chunks if c.chunk_type == "table")
    print(f"Extracted {len(paper_chunks)} paper chunks ({prose_count} prose, {table_count} tables).")

    # Inspect detected sections
    seen_sections = list(dict.fromkeys(c.section_title for c in paper_chunks))
    print("\nDetected sections:")
    for s in seen_sections[:15]:
        print(f"  - {s}")

    docs = []
    for c in paper_chunks:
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

    with HybridRetriever(db_path="./qdrant_db") as retriever:
        retriever.upsert_documents(docs)

        test_cases = [
            ("paper", "How does ViT flatten 2D images into patches and add position embeddings?"),
            ("code", "How is the ViT class token and patch embedding implemented in vit.py?"),
            (None, "How does Vision Transformer prepend the class token and compute classification head?"),
        ]

        for source_filter, query in test_cases:
            mode = source_filter.upper() if source_filter else "JOINT (PAPER + CODE)"
            print(f"\n[{mode}] Query: {query}\n" + "-" * 72)
            results = retriever.search(query=query, top_k=4, source_filter=source_filter)
            for r in results:
                if r["source_type"] == "paper":
                    loc = f"{r['file_path']} | {r['section_title']} (p.{r['page_start']}) [{r['chunk_type']}]"
                else:
                    loc = f"{r['file_path']}:{r['start_line']}-{r['end_line']} ({r['symbol_name']})"
                print(f"  [{r['rerank_score']:.3f}] [{r['source_type'].upper()}] {loc}")
                