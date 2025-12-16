# retrieval.py
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
from typing import List, Dict, Tuple

class MultiModalRetriever:
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(embedding_model)
        self.dense_index = None
        self.bm25 = None
        self.chunks = []  # List of {"content": str, "page": int, "type": str}

    def add_documents(self, elements: List[Dict[str, str]], chunk_size: int = 512):
        # Simple chunking: one element = one chunk 
        # For long text, add recursive splitter here
        self.chunks = elements

        # Prepare texts for embedding & BM25
        texts = [el["content"] for el in elements]

        # Dense vectors
        dense_vecs = self.embedder.encode(texts, convert_to_numpy=True)
        dim = dense_vecs.shape[1]
        self.dense_index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(dense_vecs)
        self.dense_index.add(dense_vecs)

        # Sparse vectors (BM25)
        tokenized = [text.split() for text in texts]
        self.bm25 = BM25Okapi(tokenized)

    def hybrid_search(self, query: str, k: int = 5) -> List[Dict]:
        texts = [el["content"] for el in self.chunks]

        # Dense retrieval for semantic similarity
        q_vec = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_vec)
        D, I = self.dense_index.search(q_vec, k * 2)
        dense_scores = D[0]

        # Sparse retrieval for key word matching
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_top_idx = np.argsort(bm25_scores)[::-1][:k * 2]

        # Combine scores (RRF: Reciprocal Rank Fusion)
        scores = {}
        for rank, idx in enumerate(I[0]):
            scores[idx] = scores.get(idx, 0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(sparse_top_idx):
            scores[idx] = scores.get(idx, 0) + 1.0 / (60 + rank)

        # Get top-k
        top_indices = sorted(scores, key=scores.get, reverse=True)[:k]
        return [self.chunks[i] for i in top_indices]