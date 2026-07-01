# DocuQuery — RAG-Powered PDF Assistant

DocuQuery is a Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDF documents and ask natural-language questions about their content. Instead of relying on an LLM's memorized training data (which can hallucinate), DocuQuery retrieves the most relevant chunks of your actual document and grounds every answer in that context.

## How It Works

```
PDF Upload
   │
   ▼
Text Extraction (pypdf)
   │
   ▼
Chunking (split into overlapping segments)
   │
   ▼
Embedding (sentence-transformers/all-MiniLM-L6-v2 → 384-dim vectors)
   │
   ▼
Vector Storage (Milvus)
   │
   ▼
User Question ──▶ Embed Question ──▶ Similarity Search in Milvus
                                            │
                                            ▼
                                   Top-k Relevant Chunks
                                            │
                                            ▼
                              LLM (Ollama / OpenAI-compatible)
                                            │
                                            ▼
                                   Grounded Answer
```

## Tech Stack

| Layer            | Technology                                      |
|-------------------|--------------------------------------------------|
| Frontend          | Streamlit                                        |
| Orchestration     | LangChain                                        |
| Embeddings        | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database   | Milvus (`pymilvus`, `langchain-milvus`)          |
| LLM (local)       | Ollama (e.g. Llama 3.2)                          |
| LLM (cloud, optional) | Any OpenAI-compatible API (OpenAI, Groq, Together, Mistral, etc.) |
| PDF Parsing       | pypdf                                            |

The LLM provider is swappable via a `.env` config flag (`LLM_PROVIDER=ollama` or `openai`), so the same codebase can run fully local and free, or plug into a cloud model for more power.

## Why These Choices

- **all-MiniLM-L6-v2**: a compact, fast sentence-transformer (6 transformer layers vs. 12 in BERT-base) that still ranks well on the MTEB embedding benchmark — a good quality/speed tradeoff that runs entirely on CPU, no API calls needed.
- **Milvus**: a purpose-built vector database for scalable similarity search, rather than a flat in-memory index — closer to how retrieval is done in production RAG systems.
- **Ollama**: enables the entire pipeline to run locally with zero API cost, while the OpenAI-compatible fallback keeps the option open for higher-quality generation when needed.

## Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/download) installed locally (if using the local LLM path)
- A running Milvus instance (or Milvus Lite for local development)

### Installation

```bash
git clone https://github.com/Abhishekv-22/docuquery-rag-pdf-assistant.git
cd docuquery-rag-pdf-assistant

python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and set your configuration:

```bash
cp .env.example .env
```

Set `LLM_PROVIDER=ollama` and pull a model:

```bash
ollama pull llama3.2
```

Or set `LLM_PROVIDER=openai` and add your `OPENAI_API_KEY` to use a cloud model instead.

### Run the App

```bash
streamlit run streamlit_app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`), upload a PDF, and start asking questions.

## Project Structure

```
docuquery-rag-pdf-assistant/
├── app/
│   ├── config.py              # Environment & settings management
│   ├── core/
│   │   ├── document_processor.py   # PDF loading & chunking
│   │   ├── embeddings.py           # Embedding model loader
│   │   ├── llm.py                  # LLM provider loader (Ollama / OpenAI)
│   │   ├── rag_pipeline.py         # Retrieval + generation orchestration
│   │   └── vector_store.py         # Milvus integration
│   ├── ui/                    # Streamlit UI components
│   └── utils/
│       └── helpers.py
├── streamlit_app.py           # App entry point
├── requirements.txt
└── .env.example
```

## Roadmap

- [ ] Multi-document support with source citations
- [ ] Conversational memory (multi-turn follow-up questions)
- [ ] Deployment guide (Docker / cloud hosting)

## License

This project is open source and available for learning and portfolio purposes.
