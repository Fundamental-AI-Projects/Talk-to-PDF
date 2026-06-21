"""
Step 4 — Vector Store & Similarity Search
Uses FAISS (Facebook AI Similarity Search) to index and query chunk embeddings.

Why FAISS?
  For small PDFs a brute-force scan would be fast enough, but FAISS gives
  us production-grade retrieval for free.  Its IndexFlatIP computes exact
  inner-product (= cosine similarity for normalised vectors) for every
  stored vector against the query — no approximation, perfect recall.

  For very large corpora (>100k chunks) you can swap in IndexIVFFlat for
  approximate but much faster search.
"""

import faiss
import numpy as np
from typing import List, Dict


class VectorStore:
    """FAISS inner-product index that also stores the original chunk metadata."""

    def __init__(self, embedding_dim: int):
        """
        Initialise an empty FAISS index.

        Args:
            embedding_dim: Dimension of the embedding vectors (e.g. 384).
        """
        self.embedding_dim = embedding_dim
        self.chunks: List[Dict] = []

        # IndexFlatIP  →  exact inner-product search
        # Because embeddings are L2-normalised, inner-product == cosine similarity
        self.index = faiss.IndexFlatIP(embedding_dim)

    # ------------------------------------------------------------------
    def add_chunks(self, chunks: List[Dict], embeddings: np.ndarray) -> None:
        """
        Populate the store with chunks and their corresponding embeddings.

        Args:
            chunks:     List of chunk dicts (from chunker.chunk_pages).
            embeddings: float32 array of shape (len(chunks), embedding_dim).
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings."
            )
        self.chunks = chunks
        self.index.reset()                    # clear any previous content
        self.index.add(embeddings)            # bulk-add to FAISS

    # ------------------------------------------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Retrieve the top-k most similar chunks to a query vector.

        Args:
            query_embedding: 1-D float32 array of shape (embedding_dim,).
            top_k:           Number of results to return.

        Returns:
            List of chunk dicts (copies) each augmented with:
                - similarity_score (float, range 0–1 for normalised vectors)
        """
        k = min(top_k, len(self.chunks))
        if k == 0:
            return []

        query_vec = query_embedding.reshape(1, -1)          # FAISS needs (1, dim)
        scores, indices = self.index.search(query_vec, k)

        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:                                    # FAISS sentinel
                continue
            chunk = dict(self.chunks[idx])                  # shallow copy
            chunk["similarity_score"] = float(score)
            results.append(chunk)

        return results

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.index.ntotal
