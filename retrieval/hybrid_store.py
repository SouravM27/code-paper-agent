import uuid
from typing import Any, Dict, List, Literal, Optional

import torch
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

RetrievalMode = Literal["dense", "sparse", "rrf", "rerank"]


class HybridRetriever:
    def __init__(
        self,
        db_path: str = "./qdrant_db",
        collection_name: str = "code_and_papers",
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
        reranker_model_name: str = "BAAI/bge-reranker-base",
    ):
        self.collection_name = collection_name
        self.client = QdrantClient(path=db_path)

        print("Loading local embedding and reranking models...")
        self.dense_encoder = TextEmbedding(model_name=dense_model_name)
        self.sparse_encoder = SparseTextEmbedding(model_name=sparse_model_name)
        use_cuda = torch.cuda.is_available()
        self.reranker = CrossEncoder(
            reranker_model_name,
            device="cuda" if use_cuda else "cpu",
            model_kwargs={"dtype": torch.float16} if use_cuda else {},
        )

        self._ensure_collection(vector_size=384)

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            )

    @staticmethod
    def _build_filter(source_filter: Optional[str]) -> Optional[models.Filter]:
        if not source_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchValue(value=source_filter),
                )
            ]
        )

    def upsert_documents(self, docs: List[Dict[str, Any]]) -> None:
        if not docs:
            return

        texts = [d["text"] for d in docs]
        dense_embeddings = list(self.dense_encoder.embed(texts))
        sparse_embeddings = list(self.sparse_encoder.embed(texts))

        points = []
        for doc, dense_vec, sparse_vec in zip(docs, dense_embeddings, sparse_embeddings):
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc["id"]))
            payload = {"chunk_id": doc["id"], "text": doc["text"], **doc["metadata"]}

            points.append(
                models.PointStruct(
                    id=point_uuid,
                    vector={
                        "dense": dense_vec.tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        print(f"Indexed {len(points)} chunks into '{self.collection_name}'.")

    def get_stats(self) -> Dict[str, int]:
        total = self.client.count(collection_name=self.collection_name, exact=True).count
        code_count = self.client.count(
            collection_name=self.collection_name,
            count_filter=self._build_filter("code"),
            exact=True,
        ).count
        paper_count = self.client.count(
            collection_name=self.collection_name,
            count_filter=self._build_filter("paper"),
            exact=True,
        ).count
        return {"total": total, "code": code_count, "paper": paper_count}

    def search(
        self,
        query: str,
        prefetch_limit: int = 20,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        mode: RetrievalMode = "rerank",
    ) -> List[Dict[str, Any]]:
        q_filter = self._build_filter(source_filter)

        if mode == "dense":
            query_dense = list(self.dense_encoder.embed([query]))[0].tolist()
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=query_dense,
                using="dense",
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            return [
                {**dict(pt.payload), "score": float(pt.score)}
                for pt in resp.points
                if pt.payload
            ]

        if mode == "sparse":
            raw_sparse = list(self.sparse_encoder.embed([query]))[0]
            query_sparse = models.SparseVector(
                indices=raw_sparse.indices.tolist(),
                values=raw_sparse.values.tolist(),
            )
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=query_sparse,
                using="sparse",
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            return [
                {**dict(pt.payload), "score": float(pt.score)}
                for pt in resp.points
                if pt.payload
            ]

        # Hybrid Stage 1: Dense + BM25 merged via Reciprocal Rank Fusion
        query_dense = list(self.dense_encoder.embed([query]))[0].tolist()
        raw_sparse = list(self.sparse_encoder.embed([query]))[0]
        query_sparse = models.SparseVector(
            indices=raw_sparse.indices.tolist(),
            values=raw_sparse.values.tolist(),
        )

        rrf_limit = top_k if mode == "rrf" else prefetch_limit
        fused = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=query_dense, using="dense", limit=prefetch_limit, filter=q_filter),
                models.Prefetch(query=query_sparse, using="sparse", limit=prefetch_limit, filter=q_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=rrf_limit,
            with_payload=True,
        )

        candidates = [
            {**dict(pt.payload), "rrf_score": float(pt.score), "score": float(pt.score)}
            for pt in fused.points
            if pt.payload
        ]
        if not candidates or mode == "rrf":
            return candidates[:top_k]

        # Hybrid Stage 2: Cross-Encoder Reranking
        pairs = [(query, c["text"]) for c in candidates]
        rerank_scores = self.reranker.predict(pairs)

        for cand, score in zip(candidates, rerank_scores):
            cand["rerank_score"] = float(score)
            cand["score"] = float(score)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]

    def search_dual_branch(
        self,
        query: str,
        top_k_paper: int = 3,
        top_k_code: int = 3,
        prefetch_limit: int = 20,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Queries paper and code partitions separately so Cross-Encoder modality bias
        never lets natural-language prose crowd out Python implementations.
        """
        paper_hits = self.search(
            query=query,
            prefetch_limit=prefetch_limit,
            top_k=top_k_paper,
            source_filter="paper",
            mode="rerank",
        )
        code_hits = self.search(
            query=query,
            prefetch_limit=prefetch_limit,
            top_k=top_k_code,
            source_filter="code",
            mode="rerank",
        )
        return {"paper": paper_hits, "code": code_hits}

    def close(self) -> None:
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()