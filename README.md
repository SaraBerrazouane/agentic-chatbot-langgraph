# SaraGPT

AI assistant built with **FastAPI**, **LangGraph** and **Google Gemini**. It can search the web, do calculations and answer questions about your documents.

## Features

- **Streaming chat** with Markdown, tables and highlighted code blocks
- **Web search** through Tavily, with sources
- **Calculator** that parses expressions safely, without `eval`
- **Document chat** (RAG) for PDF, DOCX, TXT, MD, PY and CSV files
- **Chat history** with search, rename and delete
- **Model selector** listing the Flash models available to your API key
- **Voice input** in English, French and Arabic (Chrome, Edge or Safari)
- **Light and dark themes**

## Architecture

```mermaid
flowchart LR
    UI[Web interface] -->|HTTP and SSE| API[FastAPI]
    API --> Agent[LangGraph agent]
    Agent <--> LLM[Gemini]
    Agent --> Web[Tavily web search]
    Agent --> Calc[Calculator]
    Agent --> RAG[Document search]
    RAG --> Chroma[(ChromaDB)]
    API --> SQLite[(SQLite)]
```

## Project structure

| Path | Role |
|---|---|
| `app.py` | Web server, streaming, chats and uploads |
| `agent.py` | LangGraph workflow, system prompt and models |
| `tools.py` | Web search, calculator and document search |
| `rag.py` | Text extraction, chunking, embeddings and retrieval |
| `database.py` | SQLite storage for chats and document records |
| `check_key.py` | Tests your Google API key |
| `templates/index.html` | User interface |
| `requirements.txt` | Python dependencies |

The folders `data/`, `uploads/` and `chroma_db/` are created automatically.

## Requirements

- [Conda](https://docs.conda.io/)
- A [Google AI Studio API key](https://aistudio.google.com/apikey)
- A [Tavily API key](https://app.tavily.com/)
- An internet connection

## Installation

```bash
conda create -n langgraph python=3.11 -y
conda activate langgraph
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project folder and fill in your keys after the `=` signs:

```env
GOOGLE_API_KEY=
TAVILY_API_KEY=
```

Optional settings:

| Variable | Purpose |
|---|---|
| `GEMINI_MODEL` | Default chat model |
| `GEMINI_EMBED_MODEL` | Embedding model for documents |
| `LANGSMITH_TRACING` | Set to `true` to trace runs in LangSmith |
| `LANGSMITH_API_KEY` | Required for tracing |
| `LANGSMITH_PROJECT` | LangSmith project name |

## Usage

Test your Google key, then start the server:

```bash
python check_key.py
python app.py
```

Open <http://127.0.0.1:8000>.

## Troubleshooting

| Problem | Solution |
|---|---|
| `401 UNAUTHENTICATED` | Create a new key in AI Studio and update `.env` |
| `403` free tier not available | Use a key from an eligible project, or enable billing |
| `429 RESOURCE_EXHAUSTED` | Wait, or select another model |
| `503 UNAVAILABLE` | The model is busy. Retry, or select another model |
| No readable text in a PDF | The file is probably scanned. Run OCR first |
| Interface does not update | Reload with `Ctrl+F5` |

## Privacy and security

- Chats and files are stored on your computer.
- Messages and document text are sent to Google for processing. Search queries are sent to Tavily. With tracing enabled, run data is sent to LangSmith.
- The app has no login. Keep it on `127.0.0.1` and do not expose it to the internet.
- Never commit your keys or data. Add this to `.gitignore`:

```gitignore
.env
data/
uploads/
chroma_db/
__pycache__/
*.bak
```

## Limitations

- Uploads are limited to 20 MB per file.
- Scanned PDFs are not supported.
- The assistant can make mistakes. Check important information.