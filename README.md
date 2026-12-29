# Code & Paper Research Agent (Corrective Agentic RAG)

An Agentic Retrieval-Augmented Generation system that jointly indexes source code repositories (AST-aware via Tree-sitter) and research papers (section-aware PDF parsing) to trace theoretical concepts directly into implementations.

## Architecture (In Progress)
- **Code Ingestion:** Tree-sitter AST chunking with file path, symbol, and line-range metadata
- **Retrieval:** Local Qdrant Hybrid Search (Dense `bge-small-en-v1.5` + Sparse `BM25` via RRF) + `bge-reranker-base` Cross-Encoder
- **Agent Orchestration:** LangGraph stateful corrective loop (Router → Retriever → Grader → Query Rewriter / MCP Fallback → Citation-Verified Generator)
- **Evaluation:** Ragas benchmark suite (Faithfulness, Context Precision, Answer Relevancy)

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt