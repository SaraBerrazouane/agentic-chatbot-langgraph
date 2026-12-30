# SaraGPT

**An AI assistant that can search the web, read your files, calculate and remember you.**

![The agent choosing web search to answer](web-search.png)
*The agent choosing web search to answer*

## What it does

- Streams answers in Markdown
- Searches the web and lists its sources
- Answers questions about PDF, DOCX, TXT, MD, PY and CSV files
- Remembers facts about you across chats
- Calculates safely (no `eval`)
- Saves chat history, with search, rename and delete
- Voice input (English, French, Arabic), model choice, light and dark themes

## Screenshots

![Home screen](home.png)
*Home screen*

## How it works

The LangGraph agent decides when to answer directly and when to use a tool.

```mermaid
flowchart LR
    U[User] <--> API[FastAPI] <--> A[LangGraph agent + Gemini]
    A <--> T[Web search · Documents · Calculator · Memory]
```

## Tech stack

Python · FastAPI · LangGraph · Google Gemini · Gemini Embeddings · ChromaDB · Tavily · SQLite · Server-Sent Events · LangSmith (optional)

## Run it

```bash
git clone https://github.com/SaraBerrazouane/agentic-chatbot-langgraph.git
cd agentic-chatbot-langgraph
conda create -n langgraph python=3.11 -y
conda activate langgraph
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_key
TAVILY_API_KEY=your_key
```

```bash
python app.py
```

Open http://127.0.0.1:8000.

## Privacy

Data is stored locally, but messages and documents are sent to Gemini, and searches to Tavily. There is no login, so keep the app on your own machine.

## License

See [LICENSE](LICENSE).
