"""FastAPI server: serves the UI, streams agent answers (SSE), manages chats and uploads."""
import os
from pathlib import Path
import base64
import secrets
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
# Must run before LangChain/LangSmith are imported. override=True makes .env win over
# old keys left in the Windows/system environment variables.
load_dotenv(BASE_DIR / ".env", override=True, encoding="utf-8-sig")
for _name in ("GOOGLE_API_KEY", "TAVILY_API_KEY"):
    if _name in os.environ:
        os.environ[_name] = os.environ[_name].strip().strip("\"'").strip()

import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import uuid  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse, Response, StreamingResponse  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import database as db  # noqa: E402
import rag  # noqa: E402
from agent import CHECKPOINT_DB, DEFAULT_MODEL, build_agent, list_models  # noqa: E402

logger = logging.getLogger("saragpt")
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_MB = 20

THREAD_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
DOC_HINT_RE = re.compile(r"\n\n\[Attached documents: .*?\]\s*$", re.S)  # hint added for the LLM, hidden in the UI


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    # The async SQLite checkpointer stores every chat's messages and tool calls.
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        app.state.checkpointer = checkpointer
        app.state.agent = build_agent(checkpointer)
        yield


app = FastAPI(title="SaraGPT", lifespan=lifespan)

@app.middleware("http")
async def require_password(request, call_next):
    password = os.getenv("APP_PASSWORD", "")
    if not password:
        if os.getenv("RENDER"):  # never run publicly without a password
            return Response("APP_PASSWORD is not set.", status_code=503)
        return await call_next(request)

    header = request.headers.get("authorization", "")
    expected = "Basic " + base64.b64encode(f"sara:{password}".encode()).decode()
    if secrets.compare_digest(header.encode(), expected.encode()):
        return await call_next(request)
    return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="SaraGPT"'})


# ── Helpers ──────────────────────────────────────────────────────
def check_thread(thread_id: str) -> str:
    if not THREAD_RE.match(thread_id or ""):
        raise HTTPException(400, "Invalid chat id.")
    return thread_id


def text_of(content) -> str:
    """Message content can be a string or a list of blocks, depending on the provider."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict)))
    return ""


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def friendly_error(exc: Exception) -> str:
    msg = str(exc)
    detail = msg[:300] or type(exc).__name__
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "This Gemini model hit its free limit. Wait a minute, or pick another model in the list at the top."
    auth_markers = ("UNAUTHENTICATED", "PERMISSION_DENIED", "API_KEY_INVALID", "API key not valid")
    if any(marker in msg for marker in auth_markers):
        return f"Google rejected the request. Run 'python check_key.py'. Details: {detail}"
    return detail


# ── Pages ────────────────────────────────────────────────────────
@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "templates" / "index.html")


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/api/info")
async def info():
    return {"model": DEFAULT_MODEL}


@app.get("/api/models")
async def models():
    return {"models": await run_in_threadpool(list_models), "default": DEFAULT_MODEL}


# ── Conversations ────────────────────────────────────────────────
@app.get("/api/conversations")
async def conversations():
    return db.list_conversations()


class RenameRequest(BaseModel):
    title: str


@app.patch("/api/conversations/{thread_id}")
async def rename(thread_id: str, body: RenameRequest):
    if not db.rename_conversation(check_thread(thread_id), body.title):
        raise HTTPException(404, "Chat not found.")
    return {"ok": True}


@app.delete("/api/conversations/{thread_id}")
async def delete(thread_id: str):
    check_thread(thread_id)
    for path in db.delete_conversation(thread_id):
        Path(path).unlink(missing_ok=True)
    await run_in_threadpool(rag.delete_thread_documents, thread_id)
    try:
        await app.state.checkpointer.adelete_thread(thread_id)
    except Exception:
        pass  # older checkpointer versions: messages stay on disk but are no longer listed
    return {"ok": True}


@app.get("/api/conversations/{thread_id}/messages")
async def messages(thread_id: str):
    """Rebuild a chat for the UI from the checkpointer (user turns, final answers, tools used)."""
    check_thread(thread_id)
    state = await app.state.agent.aget_state({"configurable": {"thread_id": thread_id}})
    raw = (state.values or {}).get("messages", []) if state else []

    out, parts, tools = [], [], []

    def flush():
        nonlocal parts, tools
        if parts or tools:
            out.append({"role": "assistant", "content": "\n\n".join(parts), "tools": tools})
        parts, tools = [], []

    for m in raw:
        if isinstance(m, HumanMessage):
            flush()
            out.append({"role": "user", "content": DOC_HINT_RE.sub("", text_of(m.content))})
        elif isinstance(m, AIMessage):
            tools += [tc["name"] for tc in m.tool_calls]
            if text_of(m.content).strip():
                parts.append(text_of(m.content).strip())
    flush()
    return {"messages": out, "documents": db.list_documents(thread_id)}


# ── Chat (streaming) ─────────────────────────────────────────────
class ChatRequest(BaseModel):
    thread_id: str
    message: str
    model: str | None = None


@app.post("/api/chat")
async def chat(req: ChatRequest):
    thread_id = check_thread(req.thread_id)
    message = req.message.strip()
    if not message:
        raise HTTPException(400, "Empty message.")

    title = db.touch_conversation(thread_id, first_message=message)

    # Tell the model which files exist in this chat so it knows to use the document tool.
    docs = db.list_documents(thread_id)
    content = message
    if docs:
        content += f"\n\n[Attached documents: {', '.join(d['filename'] for d in docs)}]"

    model = req.model if req.model and re.match(r"^[A-Za-z0-9._-]{1,80}$", req.model) else DEFAULT_MODEL
    config = {
        "configurable": {"thread_id": thread_id, "model": model},
        "run_name": "SaraGPT",
        "tags": ["saragpt"],
        "metadata": {"thread_id": thread_id, "model": model},
    }

    async def event_stream():
        yield sse("title", {"title": title})
        try:
            async for event in app.state.agent.astream_events(
                {"messages": [HumanMessage(content=content)]}, config=config, version="v2"
            ):
                kind = event["event"]
                if kind == "on_chat_model_stream" and event["metadata"].get("langgraph_node") == "chat":
                    text = text_of(event["data"]["chunk"].content)
                    if text:
                        yield sse("token", {"text": text})
                elif kind == "on_tool_start":
                    yield sse("tool_start", {"id": event["run_id"], "name": event["name"]})
                elif kind == "on_tool_end":
                    yield sse("tool_end", {"id": event["run_id"], "name": event["name"]})
            yield sse("done", {})
        except Exception as exc:  # surfaced in the UI instead of a broken stream
            logger.exception("Chat request failed")
            yield sse("error", {"message": friendly_error(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Uploads (RAG) ────────────────────────────────────────────────
@app.post("/api/upload")
async def upload(thread_id: str = Form(...), file: UploadFile = File(...)):
    check_thread(thread_id)
    name = Path(file.filename or "file").name
    if Path(name).suffix.lower() not in rag.SUPPORTED_SUFFIXES:
        raise HTTPException(400, "Unsupported file type. Upload PDF, DOCX, TXT, MD, PY, or CSV.")

    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")

    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}_{name}"
    dest.write_bytes(data)
    try:
        chunks = await run_in_threadpool(rag.ingest_document, dest, thread_id, name)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(exc))

    db.add_document(thread_id, name, str(dest), chunks)
    db.touch_conversation(thread_id)
    return {"filename": name, "chunks": chunks}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app", host="127.0.0.1", port=8000, reload=True,
        reload_includes=["*.py"], reload_excludes=["uploads/*", "chroma_db/*", "data/*"],
    )