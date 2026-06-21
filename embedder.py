"""
Step 3 — Semantic Embeddings
Converts text chunks (and queries) into dense float vectors using a
pre-trained sentence-transformer model.

Why sentence-transformers instead of TF-IDF?
  TF-IDF only matches EXACT words.  If the document says "automobile"
  and the user asks about "car", TF-IDF gives a similarity of 0.

  Sentence-transformers produce *semantic* embeddings — learned
  representations where words with similar meanings land near each
  other in vector space.  "car" and "automobile" end up with very
  similar vectors, so queries match on meaning, not just spelling.

Recommended models (all free, run locally via HuggingFace):
  all-MiniLM-L6-v2          384-dim  fast, great for retrieval
  all-mpnet-base-v2          768-dim  slower, higher quality
  multi-qa-MiniLM-L6-cos-v1 384-dim  fine-tuned specifically for Q&A
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Wraps a SentenceTransformer model to embed chunks and queries."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        """
        Load the embedding model from HuggingFace (cached after first download).

        Args:
            model_name: Any sentence-transformers model name on HuggingFace Hub.
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim: int = self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------
    def embed_chunks(
        self,
        chunks: List[Dict],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of chunk dicts into a 2-D float32 array.

        Each vector is L2-normalised (unit length), so cosine similarity
        between two vectors equals their dot product — which is what
        FAISS's IndexFlatIP computes.

        Args:
            chunks:        Output of chunker.chunk_pages.
            batch_size:    Chunks encoded per forward pass.
            show_progress: Show tqdm progress bar (disable in Streamlit).

        Returns:
            np.ndarray of shape (len(chunks), embedding_dim), float32.
        """
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # ← L2 normalise
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    # ------------------------------------------------------------------
    def embed_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.

        Args:
            query: The user's question.

        Returns:
            np.ndarray of shape (embedding_dim,), float32, L2-normalised.
        """
        vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec[0].astype(np.float32)
