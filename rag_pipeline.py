"""
RAG Pipeline — Orchestrator
Wires together all five steps into a single reusable object:

  PDF bytes
      │
      ▼
  pdf_extractor  →  pages
      │
      ▼
  chunker        →  chunks
      │
      ▼
  embedder       →  float32 matrix
      │
      ▼
  vector_store   →  FAISS index
      │
      ▼  (at query time)
  embedder.embed_query  →  query vector
      │
      ▼
  vector_store.search   →  top-k chunks
      │
      ▼
  llm.stream / generate →  grounded answer
"""

from typing import Dict, Iterator, List, Optional, Tuple

from pdf_extractor import extract_text_from_bytes
from chunker import chunk_pages
from embedder import Embedder
from vector_store import VectorStore
from llm import BaseLLM


# ──────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise document assistant. Your only job is to
answer the user's question using the provided document excerpts.

Rules:
- Base every claim on the excerpts below — do NOT use outside knowledge.
- If the excerpts lack enough information, say so honestly.
- Mention the page number when it adds useful context.
- Be concise and direct.  Avoid padding."""


def _build_prompt(query: str, chunks: List[Dict]) -> str:
    """Assemble the user-turn prompt from retrieved chunks + query."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i} | Page {chunk['page_number']} "
            f"| Relevance {chunk['similarity_score']:.2f}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n---\n\n".join(parts)

    return (
        f"Document excerpts:\n\n{context}\n\n"
        f"{'─' * 60}\n\n"
        f"Question: {query}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Usage
    -----
    pipeline = RAGPipeline(llm=OllamaLLM())
    pipeline.process_pdf(pdf_bytes)          # once per document
    result = pipeline.query("What is…")      # as many times as you like
    """

    def __init__(
        self,
        llm: BaseLLM,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 300,
        chunk_overlap: int = 50,
        top_k: int = 5,
    ):
        """
        Args:
            llm:             Any BaseLLM implementation (Ollama or Groq).
            embedding_model: sentence-transformers model name.
            chunk_size:      Words per chunk.
            chunk_overlap:   Shared words between consecutive chunks.
            top_k:           Chunks to retrieve per query.
        """
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.embedder = Embedder(model_name=embedding_model)
        self.vector_store = VectorStore(embedding_dim=self.embedder.embedding_dim)
        self.chunks: List[Dict] = []
        self.is_ready = False

    # ------------------------------------------------------------------
    def process_pdf(self, pdf_bytes: bytes) -> Dict:
        """
        Ingest a PDF: extract → chunk → embed → index.

        Args:
            pdf_bytes: Raw PDF bytes from Streamlit's file_uploader.

        Returns:
            Stats dict: {num_pages, num_chunks, embedding_dim}.
        """
        # 1 — Extract
        pages = extract_text_from_bytes(pdf_bytes)

        # 2 — Chunk
        self.chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )

        # 3 — Embed
        embeddings = self.embedder.embed_chunks(self.chunks, show_progress=False)

        # 4 — Index
        self.vector_store = VectorStore(embedding_dim=self.embedder.embedding_dim)
        self.vector_store.add_chunks(self.chunks, embeddings)

        self.is_ready = True

        return {
            "num_pages": len(pages),
            "num_chunks": len(self.chunks),
            "embedding_dim": self.embedder.embedding_dim,
        }

    # ------------------------------------------------------------------
    def retrieve(self, query: str) -> List[Dict]:
        """
        Return the top-k chunks most relevant to *query*.

        Args:
            query: User's question string.

        Returns:
            List of chunk dicts each carrying a 'similarity_score' key.
        """
        if not self.is_ready:
            raise RuntimeError("Call process_pdf() before retrieve().")

        q_vec = self.embedder.embed_query(query)
        return self.vector_store.search(q_vec, top_k=self.top_k)

    # ------------------------------------------------------------------
    def query(self, question: str) -> Dict:
        """
        Full RAG query: retrieve chunks → build prompt → LLM answer.

        Returns:
            {"answer": str, "sources": List[Dict]}
        """
        sources = self.retrieve(question)
        prompt = _build_prompt(question, sources)
        answer = self.llm.generate(prompt, system_prompt=SYSTEM_PROMPT)
        return {"answer": answer, "sources": sources}

    # ------------------------------------------------------------------
    def stream_query(self, question: str) -> Iterator[Tuple[str, Optional[List[Dict]]]]:
        """
        Streaming RAG query.  Yields (token, None) for each text token,
        then yields ("", sources) as the very last item so callers can
        display sources after the answer is complete.

        Example
        -------
        full_text = ""
        for token, sources in pipeline.stream_query("What is…"):
            if sources is not None:
                display_sources(sources)
            else:
                full_text += token
                update_ui(full_text)
        """
        sources = self.retrieve(question)
        prompt = _build_prompt(question, sources)

        try:
            for token in self.llm.stream(prompt, system_prompt=SYSTEM_PROMPT):
                yield token, None
        except Exception as e:
            # Fall back to non-streaming if streaming fails
            answer = self.llm.generate(prompt, system_prompt=SYSTEM_PROMPT)
            yield answer, None

        yield "", sources   # final sentinel — carry sources to caller
