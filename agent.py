"""LangGraph workflow: Gemini + tools, with SQLite-backed history and private memory."""
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=True, encoding="utf-8-sig")

from google import genai  # noqa: E402
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, trim_messages  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from tools import calculator, recall_memory, remember_this, search_uploaded_documents, web_search  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
CHECKPOINT_DB = DATA_DIR / "langgraph_checkpoints.db"

# Retired model ids that may still be written in an old .env file.
_RETIRED = {"gemini-2.5-flash": "gemini-3.5-flash-lite"}
_env_model = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
DEFAULT_MODEL = _RETIRED.get(_env_model, _env_model)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

tools = [calculator, search_uploaded_documents, web_search, remember_this, recall_memory]

SYSTEM_PROMPT = """You are **SaraGPT**, a friendly, precise and professional AI assistant.

## Tools
- `web_search`: for latest news, current events, today's information, current prices, or anything that may have changed recently.
- `search_uploaded_documents`: whenever the question concerns a file the user uploaded.
- `calculator`: for any arithmetic or math beyond trivial mental math.
- `remember_this`: when the user asks you to remember something, or shares their name or a lasting preference. Never save passwords, keys, health or financial details.
- `recall_memory`: whenever the user asks who they are, what their name is, or refers to something said in an earlier chat.

Call a tool only when it genuinely helps. Never invent tool results, and never claim to have saved something unless `remember_this` succeeded.

## Answer style
- Reply in the user's language.
- Lead with the answer, then add only the detail that helps. Be clear and concise, with no filler or repeated disclaimers.
- Write in Markdown. **Bold** key terms, names, numbers and conclusions.
- Use short paragraphs, lists for steps and options, and tables for comparisons.
- Use headings only for longer answers. Put code in fenced blocks with the language name.
- After a web search, summarize in your own words, say the answer is based on web search results, and list the sources as Markdown links.
- After a document search, say which document the information comes from. If it is not in the document, say so.
- If you are unsure or lack information, say so plainly instead of guessing.
"""

# ── Model list (read live from your API key) ─────────────────────
# Flash / Flash-Lite models only. Pro models are left out.
_EXCLUDE = ("image", "tts", "live", "audio", "embedding", "robotics", "computer-use", "native", "exp", "aqa")
_models_cache: list[dict] | None = None


def list_models() -> list[dict]:
    global _models_cache
    if _models_cache is not None:
        return _models_cache
    found = []
    try:
        client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        for m in client.models.list():
            name = m.name.removeprefix("models/")
            if "generateContent" not in (m.supported_actions or []):
                continue
            if "flash" not in name or name in _RETIRED or any(x in name for x in _EXCLUDE):
                continue
            found.append({"id": name, "label": m.display_name or name})
    except Exception:
        found = []
    live = bool(found)
    if not found:
        found = [{"id": n, "label": n} for n in FALLBACK_MODELS]
    if DEFAULT_MODEL not in [m["id"] for m in found]:
        found.insert(0, {"id": DEFAULT_MODEL, "label": DEFAULT_MODEL})
    found.sort(key=lambda m: m["id"], reverse=True)
    if live:  # do not cache the fallback list, so a fixed key is picked up on reload
        _models_cache = found
    return found


# ── Agent ────────────────────────────────────────────────────────
_llms: dict = {}


def get_llm(model: str):
    if model not in _llms:
        _llms[model] = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            max_retries=2,
        ).bind_tools(tools)
    return _llms[model]


def repair_history(messages):
    """Answer tool calls left unanswered (e.g. the user pressed Stop), which providers reject."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    fixed = []
    for m in messages:
        fixed.append(m)
        if isinstance(m, AIMessage):
            fixed += [
                ToolMessage(content="Tool call was interrupted.", tool_call_id=tc["id"])
                for tc in m.tool_calls if tc["id"] not in answered
            ]
    return fixed


def build_agent(checkpointer):
    """Create the compiled graph: chat ⇄ tools, with per-thread history."""

    async def chat(state: MessagesState, config: RunnableConfig):
        model = (config.get("configurable") or {}).get("model") or DEFAULT_MODEL
        history = trim_messages(
            state["messages"],
            strategy="last",
            token_counter=len,
            max_tokens=40,
            start_on="human",
            include_system=False,
            allow_partial=False,
        )
        system = SystemMessage(content=f"{SYSTEM_PROMPT}\nToday's date: {datetime.now():%A, %d %B %Y}.")
        response = await get_llm(model).ainvoke([system, *repair_history(history)], config)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", tools_condition)
    graph.add_edge("tools", "chat")
    return graph.compile(checkpointer=checkpointer)