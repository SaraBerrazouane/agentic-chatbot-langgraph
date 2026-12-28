# SaraGPT — LangGraph-Powered AI Assistant

A conversational AI assistant built with **FastAPI**, **LangGraph**, and **Google Gemini**. SaraGPT combines tool calling, web search, document-based question answering (RAG), and persistent chat history in a single web application.

## Features

- **Conversational AI:** Stream responses with Markdown formatting, tables, and syntax-highlighted code.
- **Web Search:** Retrieve current information using Tavily and include source references in responses.
- **Tool Calling:** Use a calculator with safe expression parsing (without `eval`) and web search tools.
- **Document Q&A (RAG):** Upload PDF, DOCX, TXT, MD, PY, and CSV files and ask questions about their contents.
- **Persistent Chat History:** Search, rename, and delete conversations.
- **Model Selection:** Choose from the Gemini Flash models available to your API key.
- **Voice Input:** Dictate messages in English, French, or Arabic.
- **Interface:** Light and dark themes.

## Architecture

SaraGPT uses LangGraph to manage the assistant's interaction with the language model and its tools. The FastAPI backend handles chat requests, streaming, file uploads, and conversation storage.

```mermaid
flowchart TD
    User[User] <-->|Chat and SSE streaming| UI[Web Interface]
    UI <-->|HTTP| API[FastAPI Backend]
    API <--> Agent[LangGraph Agent]
    Agent <--> LLM[Google Gemini]
    Agent --> Tools[Tool Execution]
    Tools --> Web[Tavily Web Search]
    Tools --> Calc[Safe Calculator]
    Tools --> RAG[Document Retrieval]
    RAG <--> Chroma[(ChromaDB)]
    API <--> DB[(SQLite)]
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Agent orchestration | LangGraph |
| Language model | Google Gemini |
| Web search | Tavily |
| Document retrieval | ChromaDB |
| Embeddings | Gemini Embeddings |
| Conversation storage | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Streaming | Server-Sent Events (SSE) |

## Project Structure

| Path | Description |
|---|---|
| `app.py` | FastAPI server, streaming, chat management, and uploads |
| `agent.py` | LangGraph agent, system prompt, and model configuration |
| `tools.py` | Web search, calculator, and document search tools |
| `rag.py` | Document extraction, chunking, embeddings, and retrieval |
| `database.py` | SQLite storage for conversations and document records |
| `check_key.py` | Google API key validation |
| `templates/index.html` | Web application interface |
| `requirements.txt` | Python dependencies |

The `data/`, `uploads/`, and `chroma_db/` directories are created automatically.

## Getting Started

### Requirements

- [Conda](https://docs.conda.io/)
- [Google AI Studio API key](https://aistudio.google.com/apikey)
- [Tavily API key](https://app.tavily.com/)
- Internet connection

### Installation

```bash
git clone https://github.com/SaraBerrazouane/agentic-chatbot-langgraph.git
cd agentic-chatbot-langgraph

conda create -n langgraph python=3.11 -y
conda activate langgraph

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Optional LangSmith tracing configuration:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=saragpt
```

Other optional settings:

| Variable | Purpose |
|---|---|
| `GEMINI_MODEL` | Default chat model |
| `GEMINI_EMBED_MODEL` | Embedding model used for documents |
| `LANGSMITH_TRACING` | Enable LangSmith tracing |
| `LANGSMITH_API_KEY` | LangSmith API key |
| `LANGSMITH_PROJECT` | LangSmith project name |

### Run the Application

Validate your Google API key and launch the server:

```bash
python check_key.py
python app.py
```

Open the application at:

`http://127.0.0.1:8000`

## Privacy and Security

- Conversations and uploaded files are stored locally.
- Message and document content is sent to Google Gemini for processing.
- Search queries are sent to Tavily.
- When LangSmith tracing is enabled, run information is sent to LangSmith.
- The application has no authentication. Keep it bound to `127.0.0.1` unless proper access controls are implemented.
- API keys and private data should never be committed to the repository.

Add the following entries to `.gitignore`:

```gitignore
.env
data/
uploads/
chroma_db/
__pycache__/
*.bak
```

## Error Handling

| Error | Suggested action |
|---|---|
| `401 UNAUTHENTICATED` | Check your Google API key |
| `403` | Verify API access and billing eligibility |
| `429 RESOURCE_EXHAUSTED` | Wait or switch to another available model |
| `503 UNAVAILABLE` | Retry the request or select another model |

---

**SaraGPT** brings together conversational AI, LangGraph tool orchestration, web search, and retrieval-augmented generation in one application.
