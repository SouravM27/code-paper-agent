import math
import os
import time
from typing import Any, Dict, List

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from retrieval.hybrid_store import HybridRetriever, RetrievalMode

# Golden retrieval dataset for vit-pytorch (data/repo) + ViT paper (data/paper.pdf).
# Grading rule per retrieved chunk:
#   2 (Exact Match): file/section matches AND at least one primary keyword/symbol matches
#   1 (Partial Match): file/section matches OR a primary keyword/symbol matches in another chunk
#   0 (Irrelevant): neither matches
GOLDEN_QUERIES: List[Dict[str, Any]] = [
    # --- Code queries (mixing exact symbols & semantic concepts) ---
    {
        "query": "How does vit.py initialize the class token and patch embedding?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/vit.py"],
        "target_symbols": ["ViT.__init__", "to_patch_embedding", "cls_token"],
    },
    {
        "query": "How is 2D sinusoidal positional embedding computed in posemb_sincos_2d?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/simple_vit.py"],
        "target_symbols": ["posemb_sincos_2d"],
    },
    {
        "query": "How does Masked Autoencoder randomly mask image patches and reconstruct pixels?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/mae.py"],
        "target_symbols": ["MAE"],
    },
    {
        "query": "How is feed forward network with GELU implemented inside vit.py?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/vit.py"],
        "target_symbols": ["FeedForward"],
    },
    {
        "query": "How does ViViT factorize spatial and temporal attention for video inputs?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/vivit.py"],
        "target_symbols": ["ViViT"],
    },
    {
        "query": "How does DeiT or DistillableViT use a distillation token during forward pass?",
        "source_filter": "code",
        "target_files": ["vit_pytorch/distill.py"],
        "target_symbols": ["DistillableViT", "DistillWrapper"],
    },
    # --- Paper queries (matching detected ViT paper sections & content) ---
    {
        "query": "How does ViT reshape a 2D image into flattened 2D patches and linearly project them?",
        "source_filter": "paper",
        "target_sections": ["METHOD"],
        "target_keywords": ["patches", "linear projection", "position embeddings"],
    },
    {
        "query": "What is the mathematical formulation of multihead self-attention with qkv and softmax?",
        "source_filter": "paper",
        "target_sections": ["MULTIHEAD SELF-ATTENTION"],
        "target_keywords": ["qkv", "softmax", "MSA"],
    },
    {
        "query": "How does ViT perform when pre-trained on ImageNet versus ImageNet-21k and JFT-300M?",
        "source_filter": "paper",
        "target_sections": ["EXPERIMENTS", "ADDITIONAL RESULTS"],
        "target_keywords": ["JFT-300M", "ImageNet-21k"],
    },
    {
        "query": "What inductive biases do CNNs have compared to Vision Transformers?",
        "source_filter": "paper",
        "target_sections": ["METHOD", "INTRODUCTION"],
        "target_keywords": ["inductive bias", "translation equivariance", "locality"],
    },
]


def grade_chunk(chunk: Dict[str, Any], spec: Dict[str, Any]) -> int:
    text_lower = chunk.get("text", "").lower()

    if spec["source_filter"] == "code":
        file_path = chunk.get("file_path", "").lower()
        symbol = chunk.get("symbol_name", "").lower()
        file_hit = any(tf.lower() in file_path for tf in spec.get("target_files", []))
        sym_hit = any(
            ts.lower() in symbol or ts.lower() in text_lower
            for ts in spec.get("target_symbols", [])
        )
        if file_hit and sym_hit:
            return 2
        if file_hit or sym_hit:
            return 1
        return 0

    section = chunk.get("section_title", "").upper()
    sec_hit = any(ts.upper() in section for ts in spec.get("target_sections", []))
    kw_hit = any(kw.lower() in text_lower for kw in spec.get("target_keywords", []))
    if sec_hit and kw_hit:
        return 2
    if sec_hit:
        return 1
    return 0


def dcg_at_k(rels: List[int], k: int) -> float:
    return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(rels[:k]))


def main() -> None:
    modes: List[RetrievalMode] = ["dense", "sparse", "rrf", "rerank"]
    top_k = 5

    # Store per-mode, per-query results and latencies
    all_results: Dict[str, List[List[Dict[str, Any]]]] = {m: [] for m in modes}
    latencies_ms: Dict[str, List[float]] = {m: [] for m in modes}

    with HybridRetriever(db_path="./qdrant_db") as retriever:
        stats = retriever.get_stats()
        print(f"Benchmarking on Qdrant DB -> {stats}\n")

        for mode in modes:
            for spec in GOLDEN_QUERIES:
                t0 = time.perf_counter()
                hits = retriever.search(
                    query=spec["query"],
                    prefetch_limit=20,
                    top_k=top_k,
                    source_filter=spec["source_filter"],
                    mode=mode,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                all_results[mode].append(hits)
                latencies_ms[mode].append(elapsed_ms)

        # Build TREC-style pooled ideal relevance grades per query so NDCG@k is strictly in [0, 1]
        ideal_dcgs: List[float] = []
        for q_idx, spec in enumerate(GOLDEN_QUERIES):
            pool: Dict[str, int] = {}
            for mode in modes:
                for chunk in all_results[mode][q_idx]:
                    cid = chunk.get("chunk_id") or chunk.get("text", "")[:64]
                    grade = grade_chunk(chunk, spec)
                    pool[cid] = max(pool.get(cid, 0), grade)
            ideal_rels = sorted(pool.values(), reverse=True)[:top_k]
            ideal_dcgs.append(dcg_at_k(ideal_rels, top_k))

        # Print Markdown summary table
        print("| Retrieval Mode | Hit@5 (Exact) | MRR@5 (Exact) | NDCG@5 | Avg Latency (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: |")

        for mode in modes:
            exact_hits = 0
            rr_sum = 0.0
            ndcg_sum = 0.0

            for q_idx, spec in enumerate(GOLDEN_QUERIES):
                grades = [grade_chunk(c, spec) for c in all_results[mode][q_idx]]

                # Hit@5 & MRR@5 count exact matches (grade == 2)
                first_exact = next((i + 1 for i, g in enumerate(grades) if g == 2), None)
                if first_exact is not None:
                    exact_hits += 1
                    rr_sum += 1.0 / first_exact

                idcg = ideal_dcgs[q_idx]
                ndcg_sum += (dcg_at_k(grades, top_k) / idcg) if idcg > 0 else 0.0

            n = len(GOLDEN_QUERIES)
            avg_lat = sum(latencies_ms[mode]) / n
            print(
                f"| **{mode}** | {exact_hits / n:.2f} ({exact_hits}/{n}) | "
                f"{rr_sum / n:.3f} | {ndcg_sum / n:.3f} | {avg_lat:.1f} ms |"
            )

        # Quick verification of dual-branch cross-modal retrieval
        joint_q = "How does Vision Transformer prepend the class token and compute classification head?"
        dual = retriever.search_dual_branch(joint_q, top_k_paper=2, top_k_code=2)
        print(f"\nDual-Branch Verification: '{joint_q}'\n" + "-" * 72)
        for r in dual["paper"]:
            print(f"  [PAPER {r['rerank_score']:.3f}] {r['section_title']} (p.{r['page_start']})")
        for r in dual["code"]:
            print(f"  [CODE  {r['rerank_score']:.3f}] {r['file_path']}:{r['start_line']}-{r['end_line']} ({r['symbol_name']})")


if __name__ == "__main__":
    main()