# Code & Paper Research Agent (Corrective Agentic RAG)

An Agentic Retrieval-Augmented Generation system that jointly indexes source code repositories (AST-aware via Tree-sitter) and research papers (section-aware PDF parsing) to trace theoretical concepts directly into implementations.

## Architecture (In Progress)
- **Code Ingestion:** Tree-sitter AST chunking with file path, symbol, and line-range metadata
- **Retrieval:** Local Qdrant Hybrid Search (Dense `bge-small-en-v1.5` + Sparse `BM25` via RRF) + `bge-reranker-base` Cross-Encoder
- **Agent Orchestration:** LangGraph stateful corrective loop (Router → Retriever → Grader → Query Rewriter / MCP Fallback → Citation-Verified Generator)
- **Evaluation:** Ragas benchmark suite (Faithfulness, Context Precision, Answer Relevancy)

## Retrieval Ablation (ViT Paper + `vit-pytorch`, 976 Chunks, RTX 3060)

| Retrieval Mode | Hit@5 (Exact) | MRR@5 (Exact) | NDCG@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| Dense (`bge-small-en-v1.5`) | 0.80 (8/10) | 0.720 | 0.701 | 18.4 ms |
| Sparse (`BM25`) | 0.80 (8/10) | 0.800 | 0.739 | 23.3 ms |
| Hybrid (`RRF`) | 0.80 (8/10) | 0.800 | 0.772 | 43.4 ms |
| Hybrid + Reranker (`bge-reranker-base`) | **0.90 (9/10)** | 0.683 | **0.829** | 469.6 ms |

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt