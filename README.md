# 📚 PDF RAG Chatbot — Version 2

A **fully open-source** PDF question-answering chatbot built around a
complete **RAG (Retrieval-Augmented Generation)** pipeline.

No OpenAI. No Anthropic. No paid APIs required.

---

## 🏗️ Architecture

```
PDF bytes
    │
    ▼
pdf_extractor.py   → Extract text page-by-page   (PyMuPDF)
    │
    ▼
chunker.py         → Overlapping word windows
    │
    ▼
embedder.py        → Dense semantic vectors       (sentence-transformers)
    │
    ▼
vector_store.py    → FAISS nearest-neighbour index
    │
    ▼  (at query time)
embedder            → Embed user question
    │
    ▼
vector_store        → Top-K most similar chunks
    │
    ▼
llm.py             → Prompt + stream answer       (Ollama or Groq)
    │
    ▼
app.py             → Streamlit chat UI
```

---

## 📁 File Structure

```
pdf_rag_chatbot/
├── app.py              # Streamlit UI — entry point
├── pdf_extractor.py    # Step 1: PDF → pages of text
├── chunker.py          # Step 2: pages → overlapping chunks
├── embedder.py         # Step 3: chunks → float32 vectors
├── vector_store.py     # Step 4: FAISS index + search
├── llm.py              # Step 5: Ollama / Groq LLM backends
├── rag_pipeline.py     # Orchestrates steps 1–5
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🚀 Quick Start

### 1 — Install dependencies

```bash
# (Optional but recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note on PyTorch:** the line `torch>=2.1.0` in requirements.txt installs the
> CPU version by default.  For GPU acceleration visit https://pytorch.org to get
> the right CUDA-enabled wheel for your system.

---

### 2 — Choose an LLM backend

#### Option A — Ollama (local, no internet after setup)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh    # Linux / macOS
# Windows: https://ollama.com/download

# Pull a model (one-time download)
ollama pull llama3.2:3b     # ~2 GB  — fast, runs on CPU
ollama pull llama3.1:8b     # ~5 GB  — best open-source quality
ollama pull mistral:7b      # ~4 GB  — great instruction following
ollama pull phi3:mini       # ~2 GB  — Microsoft, very efficient
ollama pull gemma2:2b       # ~1.6 GB — Google, lightest option

# Start the server (may already be running)
ollama serve
```

#### Option B — Groq (cloud, free tier)

1. Sign up at https://console.groq.com
2. Create a free API key
3. Paste it into the sidebar when the app is running

Groq supports **llama-3.1-8b-instant**, **llama-3.3-70b-versatile**, and
**mixtral-8x7b-32768** — all running on Groq's own hardware at very high speed.

---

### 3 — Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

---

## 🧠 How It Works — Step by Step

### Step 1 — PDF Extraction (`pdf_extractor.py`)
PyMuPDF (`fitz`) reads the PDF and returns each page's text.  It handles a
much wider range of PDF encodings than PyPDF2, including PDFs with embedded
fonts, rotated pages, and multi-column layouts.

### Step 2 — Chunking (`chunker.py`)
Each page is split into fixed-size *overlapping* word windows.

```
[word 0 … word 299]   chunk 0   (size 300, step 250)
[word 250 … word 549] chunk 1
[word 500 … word 799] chunk 2
      ↑ overlap = 50 words between consecutive chunks
```

Overlap ensures that ideas straddling a chunk boundary appear in at least one
complete chunk.

### Step 3 — Semantic Embeddings (`embedder.py`)
Each chunk is converted to a dense vector using a pre-trained
`sentence-transformers` model.  Unlike TF-IDF (which only matches exact
words), these vectors encode *meaning* — so "car" and "automobile" are near
each other in the vector space.

All vectors are L2-normalised, so cosine similarity equals dot product.

### Step 4 — FAISS Vector Store (`vector_store.py`)
All chunk vectors are added to a FAISS `IndexFlatIP` (inner-product) index.
At query time, the user's question is embedded and the index returns the
`top-K` closest chunk vectors — these are the most semantically relevant
passages.

### Step 5 — LLM Answer Generation (`llm.py` + `rag_pipeline.py`)
The top-K chunks are inserted into a prompt that instructs the LLM to answer
the question *only* from the provided evidence.  The response streams back
token-by-token into the Streamlit UI.

---

## ⚙️ Configuration

All settings are adjustable in the sidebar at runtime — no code changes needed.

| Setting | Default | Effect |
|---------|---------|--------|
| Chunk size (words) | 300 | Larger → more context per chunk, fewer chunks |
| Overlap (words) | 50 | Larger → better boundary coverage |
| Top-K | 5 | More chunks → broader context for the LLM |
| Embedding model | all-MiniLM-L6-v2 | Swap to all-mpnet-base-v2 for higher quality |

---

## 🗺️ Roadmap — Upcoming Versions

| Version | Feature |
|---------|---------|
| v3 | Persistent vector database (ChromaDB / Qdrant) for multi-PDF sessions |
| v4 | Re-ranking retrieved chunks with a cross-encoder for higher precision |
| v5 | Chat memory — multi-turn conversations referencing previous answers |
| v6 | Self-hosted Whisper for PDF-from-audio / lecture transcription |

---

## 📝 Notes

- **Scanned PDFs** (images of text) will produce poor results unless you
  pre-process them with an OCR tool like `tesseract` or `easyocr`.
- The embedding model downloads from HuggingFace on first run and is then
  cached at `~/.cache/huggingface/hub`.
- You can run the entire stack **100 % offline** with Ollama + a pulled model.
