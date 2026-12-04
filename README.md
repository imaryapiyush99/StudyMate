# StudyMate

**Ask your notes. See the source.**

StudyMate is a Streamlit-based Retrieval-Augmented Generation (RAG) study assistant that answers questions strictly from your uploaded PDF notes and displays the exact source passages, page numbers, and similarity scores alongside every reply.

---

## Screenshots

### Question Answering & Cited Sources
![StudyMate Q&A with cited sources](assets/qa-sources.jpg)

### Upload & Onboarding State
![StudyMate empty upload state](assets/empty-state.png)

---

## Features

- **Multi-PDF ingestion:** Upload one or more text-based PDFs in the sidebar (`pdfplumber`), split into overlapping chunks (`chunk_size=1500`, `overlap=150` via `langchain-text-splitters`). Scanned (image-only) PDFs are detected and flagged cleanly.
- **Local vector search:** Embeds document chunks and queries locally using `BAAI/bge-small-en-v1.5` (`sentence-transformers`) and indexes them in FAISS (`IndexFlatIP` cosine similarity).
- **Grounded answers with citations:** Instructs the LLM to answer *only* from retrieved passages, cite inline as `[Source N, p. X]`, and show source pills plus expandable passage previews.
- **Relevance cutoff & closest match:** Skips LLM generation when no chunk clears `MIN_SIMILARITY` (`0.50`), displaying `"I couldn't find this in your uploaded notes."` along with the closest matching passage and score.
- **Multi-provider streaming:** Switch models live in the sidebar between **Groq** (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) and **Gemini** (`gemini-4-hydrogen`, `gemini-3.5-flash-lite`).
- **Instant small-talk handling:** Standalone greetings and thanks (`hi`, `hello`, `thanks`) receive immediate replies without running unnecessary vector searches.
- **CLI smoke test:** Includes `smoke_test.py` to benchmark ingestion, indexing, on-topic vs. off-topic similarity scores, and LLM streaming speed from the terminal.

---

## Project Structure

```text
StudyMate/
├── app.py                     # Streamlit UI, sidebar controls, chat, and sources view
├── ingest.py                  # PDF text extraction (pdfplumber) and chunk splitting
├── index.py                   # VectorStore embedding cache and FAISS search
├── llm.py                     # Groq & Gemini streaming clients, prompt rules, quick_reply
├── smoke_test.py              # CLI pipeline check and MIN_SIMILARITY calibration helper
├── requirements.txt           # Python dependencies (CPU PyTorch index configured)
├── .streamlit/config.toml     # Warm cream/tan/rust theme configuration
├── sample_docs/               # Sample PDF for testing
├── assets/                    # App screenshots for README
└── LICENSE                    # MIT License
```

---

## Quick Start (Local)

### 1. Clone the repository

```bash
git clone https://github.com/imaryapiyush99/StudyMate.git
cd StudyMate
```

### 2. Create a virtual environment & install dependencies

Python 3.11 or 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add your API keys

Create `.streamlit/secrets.toml` (already ignored by `.gitignore`) or export environment variables:

```toml
GROQ_API_KEY = "your-groq-api-key"
GEMINI_API_KEY = "your-gemini-api-key"
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. (Optional) Run the CLI smoke test

```bash
python smoke_test.py
```

---

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (keep `.streamlit/secrets.toml` and `.env` untracked).
2. On [share.streamlit.io](https://share.streamlit.io/), click **Create app** and select `app.py` as the main file path.
3. Under **Advanced settings**:
   - Choose **Python 3.12** (recommended for `faiss-cpu` and `torch` wheels).
   - Paste your `GROQ_API_KEY` and `GEMINI_API_KEY` into **Secrets** in TOML format.

---

## Tech Stack

- **Frontend:** [Streamlit](https://streamlit.io/)
- **PDF Parsing & Chunking:** `pdfplumber`, `langchain-text-splitters`
- **Embeddings & Vector Search:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `torch` (CPU), `faiss-cpu`, `numpy`
- **LLM Providers:** `groq`, `google-genai`

---

## License

This project is licensed under the [MIT License](LICENSE).
