import uuid
from typing import Any, Dict, List, Optional
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder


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
        self.reranker = CrossEncoder(reranker_model_name)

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

    def upsert_documents(self, docs: List[Dict[str, Any]]) -> None:
        """
        Each item in `docs` must have:
          - 'id': unique string ID
          - 'text': searchable text (code or paper passage)
          - 'metadata': dict (source_type, file_path, symbol_name, start_line, end_line, etc.)
        """
        if not docs:
            return

        texts = [d["text"] for d in docs]
        dense_embeddings = list(self.dense_encoder.embed(texts))
        sparse_embeddings = list(self.sparse_encoder.embed(texts))

        points = []
        for doc, dense_vec, sparse_vec in zip(docs, dense_embeddings, sparse_embeddings):
            # Deterministic UUID from chunk_id prevents duplicate inserts on re-runs
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc["id"]))
            payload = {"text": doc["text"], **doc["metadata"]}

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

    def search(
        self,
        query: str,
        prefetch_limit: int = 20,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_dense = list(self.dense_encoder.embed([query]))[0].tolist()
        query_sparse_raw = list(self.sparse_encoder.embed([query]))[0]
        query_sparse = models.SparseVector(
            indices=query_sparse_raw.indices.tolist(),
            values=query_sparse_raw.values.tolist(),
        )

        q_filter = None
        if source_filter:
            q_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_type",
                        match=models.MatchValue(value=source_filter),
                    )
                ]
            )

        # Stage 1: Hybrid retrieval (Dense + BM25) merged via Reciprocal Rank Fusion
        fused = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=query_dense, using="dense", limit=prefetch_limit, filter=q_filter),
                models.Prefetch(query=query_sparse, using="sparse", limit=prefetch_limit, filter=q_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_limit,
            with_payload=True,
        )

        candidates = [point.payload for point in fused.points if point.payload]
        if not candidates:
            return []

        # Stage 2: Cross-Encoder Reranking for high top-k precision
        pairs = [(query, c["text"]) for c in candidates]
        rerank_scores = self.reranker.predict(pairs)

        for cand, score in zip(candidates, rerank_scores):
            cand["rerank_score"] = float(score)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]
        
    def close(self) -> None:
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()