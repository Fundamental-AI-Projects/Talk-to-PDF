"""
PDF RAG Chatbot — Streamlit UI
Upload a PDF, ask questions, get answers grounded in the document.

Run with:
    streamlit run app.py
"""

import streamlit as st

from llm import GroqLLM, OllamaLLM
from rag_pipeline import RAGPipeline

# ──────────────────────────────────────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ──────────────────────────────────────────────────────────────────────────────

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history: list = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats: dict = {}
if "last_file_key" not in st.session_state:
    st.session_state.last_file_key = ""

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")

    # ── LLM backend ──────────────────────────────────────────────────────────
    st.subheader("🤖 LLM Backend")
    backend = st.selectbox(
        "Choose backend",
        ["Ollama (Local)", "Groq (Cloud — Free Tier)"],
        help="Ollama runs models on your own machine (no internet needed after pull). "
             "Groq offers very fast cloud inference with a free API key.",
    )

    if backend == "Ollama (Local)":
        ollama_url = st.text_input(
            "Ollama server URL",
            value="http://localhost:11434",
        )
        ollama_model = st.text_input(
            "Model name",
            value="llama3.2:3b",
            help="Pull first: `ollama pull llama3.2:3b`\n"
                 "Other options: llama3.1:8b · mistral:7b · phi3:mini · gemma2:2b",
        )

        # Live connectivity check
        _test = OllamaLLM(model=ollama_model, base_url=ollama_url)
        if _test.is_available():
            _models = _test.list_models()
            st.success(f"✅ Ollama connected — {len(_models)} model(s) available")
            if _models and ollama_model not in _models:
                st.warning(
                    f"⚠️ **{ollama_model}** not found locally.\n"
                    f"Run: `ollama pull {ollama_model}`"
                )
        else:
            st.error(
                "❌ Cannot reach Ollama.  "
                "Is it running?  Try: `ollama serve`"
            )

        llm = OllamaLLM(model=ollama_model, base_url=ollama_url, temperature=0.1)

    else:  # Groq
        groq_key = st.text_input(
            "Groq API key",
            type="password",
            help="Free at https://console.groq.com",
        )
        groq_model = st.selectbox(
            "Groq model",
            [
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "mixtral-8x7b-32768",
                "gemma2-9b-it",
            ],
            help="llama-3.1-8b-instant is fastest; 70b is most capable.",
        )
        if groq_key:
            st.success("✅ API key provided")
        else:
            st.warning("⚠️ Enter your Groq API key above")

        llm = GroqLLM(api_key=groq_key or "", model=groq_model)

    st.divider()

    # ── Retrieval settings ────────────────────────────────────────────────────
    st.subheader("🔍 Retrieval Settings")
    top_k = st.slider(
        "Chunks to retrieve (top-K)",
        min_value=1, max_value=10, value=5,
        help="Higher → more context for the LLM, but slower and more tokens used.",
    )

    # ── Chunking settings ─────────────────────────────────────────────────────
    st.subheader("✂️ Chunking")
    chunk_size = st.slider(
        "Chunk size (words)",
        min_value=100, max_value=600, value=300, step=50,
        help="Larger chunks give more context per result; smaller chunks give more precise retrieval.",
    )
    chunk_overlap = st.slider(
        "Overlap (words)",
        min_value=0, max_value=150, value=50, step=10,
        help="Words shared between consecutive chunks — prevents ideas from being split.",
    )

    # ── Embedding model ───────────────────────────────────────────────────────
    st.subheader("🧠 Embedding Model")
    embedding_model = st.selectbox(
        "Sentence-Transformer model",
        [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "multi-qa-MiniLM-L6-cos-v1",
        ],
        help="all-MiniLM-L6-v2 = fastest (384-d)\n"
             "all-mpnet-base-v2 = highest quality (768-d)\n"
             "multi-qa-MiniLM = tuned for Q&A (384-d)",
    )

    st.divider()

    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# Helper — render source chunks in an expander
# (defined here so it can be called both during history replay and live chat)
# ──────────────────────────────────────────────────────────────────────────────

def _show_sources(sources: list) -> None:
    with st.expander(f"📎 {len(sources)} source chunk(s) used"):
        for i, src in enumerate(sources, 1):
            st.markdown(
                f"**Excerpt {i}** — Page **{src['page_number']}** "
                f"&nbsp;|&nbsp; similarity: `{src['similarity_score']:.3f}`"
            )
            preview = src["text"]
            if len(preview) > 600:
                preview = preview[:600] + "…"
            st.caption(preview)
            if i < len(sources):
                st.divider()


# ──────────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────────

st.title("📚 PDF RAG Chatbot")
st.caption(
    "Upload a PDF · Ask questions · Get answers grounded in the document"
)

# ── PDF upload ────────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"],
    help="Any text-based PDF works.  Scanned/image PDFs may produce poor results.",
)

if uploaded_file is not None:
    # A unique key that covers every setting that affects embeddings.
    # If it changes, re-process; otherwise reuse the cached pipeline.
    file_key = (
        f"{uploaded_file.name}|{uploaded_file.size}"
        f"|{chunk_size}|{chunk_overlap}|{embedding_model}"
    )

    needs_processing = (
        not st.session_state.pdf_processed
        or st.session_state.last_file_key != file_key
    )

    if needs_processing:
        with st.status("📖 Processing PDF…", expanded=True) as status:
            st.write("🔹 Extracting text…")
            pdf_bytes = uploaded_file.read()

            st.write("🔹 Building pipeline…")
            pipeline = RAGPipeline(
                llm=llm,
                embedding_model=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                top_k=top_k,
            )

            st.write("🔹 Chunking & generating embeddings…")
            stats = pipeline.process_pdf(pdf_bytes)

            st.session_state.pipeline = pipeline
            st.session_state.pdf_processed = True
            st.session_state.last_file_key = file_key
            st.session_state.pdf_stats = stats
            st.session_state.chat_history = []      # fresh chat per new doc

            status.update(
                label=f"✅ Ready — {stats['num_chunks']} chunks indexed",
                state="complete",
            )
    else:
        # Settings that don't require re-embedding can be updated in-place
        if st.session_state.pipeline:
            st.session_state.pipeline.llm = llm
            st.session_state.pipeline.top_k = top_k

    # ── Stats bar ─────────────────────────────────────────────────────────────
    s = st.session_state.pdf_stats
    if s:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Pages", s["num_pages"])
        c2.metric("🧩 Chunks", s["num_chunks"])
        c3.metric("📐 Embed dim", s["embedding_dim"])
        c4.metric("🔍 Top-K", top_k)

    st.divider()

    # ── Chat history ──────────────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show sources for assistant messages
            if msg["role"] == "assistant" and msg.get("sources"):
                _show_sources(msg["sources"])

    # ── Chat input ────────────────────────────────────────────────────────────
    if question := st.chat_input("Ask a question about your PDF…"):
        if not st.session_state.pipeline:
            st.error("Pipeline not initialised. Re-upload your PDF.")
            st.stop()

        # User bubble
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        # Assistant bubble — streamed
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            final_sources: list = []

            try:
                for token, sources in st.session_state.pipeline.stream_query(question):
                    if sources is not None:
                        final_sources = sources
                    else:
                        full_response += token
                        placeholder.markdown(full_response + "▌")

                placeholder.markdown(full_response)

                if final_sources:
                    _show_sources(final_sources)

            except Exception as exc:
                full_response = f"❌ Error: {exc}"
                placeholder.error(full_response)
                final_sources = []

        # Save to history
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": full_response,
                "sources": final_sources,
            }
        )

else:
    # ── Welcome / how-it-works ────────────────────────────────────────────────
    st.info("👆 Upload a PDF in the box above to start.")

    with st.expander("ℹ️ How the RAG pipeline works"):
        st.markdown(
            """
            ### Five-step pipeline

            | Step | Module | What happens |
            |------|--------|-------------|
            | 1 | `pdf_extractor.py` | Extract raw text page-by-page with PyMuPDF |
            | 2 | `chunker.py` | Split text into overlapping word windows |
            | 3 | `embedder.py` | Convert each chunk to a 384-d semantic vector |
            | 4 | `vector_store.py` | Index vectors in FAISS for fast similarity search |
            | 5 | `llm.py` | Send top-K chunks to an LLM, receive a grounded answer |

            ### Why semantic embeddings beat TF-IDF
            TF-IDF matches *exact words* — if the PDF says "automobile" but you
            ask about "car", TF-IDF scores zero.  Sentence-transformers produce
            *meaning-aware* vectors, so near-synonyms score highly.

            ### Tips
            - **More chunks (↑ top-K)** → broader context, longer prompts
            - **all-mpnet-base-v2** → highest retrieval quality, slower to load
            - **Groq backend** → no local GPU needed, very fast responses
            """
        )

    with st.expander("🚀 Quickstart — Ollama setup"):
        st.code(
            """# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh     # Linux / macOS
# Windows: download installer from https://ollama.com/download

# 2. Pull a model (choose one)
ollama pull llama3.2:3b     # small, fast, good quality
ollama pull llama3.1:8b     # larger, best open-source quality
ollama pull mistral:7b      # great instruction following

# 3. Ollama starts automatically; verify with
ollama list

# 4. Run the app
streamlit run app.py""",
            language="bash",
        )

