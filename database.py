"""Local SQLite storage (via SQLAlchemy): long-term memory, chat list, uploaded-document records."""
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, String, Text, create_engine, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

# ── Setup ────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)  # create data/ if it doesn't exist
DB_PATH = DATA_DIR / "chatbot_memory.db"  # the file is created automatically on first connection

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

DEFAULT_TITLE = "New chat"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC


def _iso(dt: datetime) -> str:
    return dt.isoformat() + "Z"


# ── Schema ───────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


class Memory(Base):
    """A fact the user asked the assistant to remember (shared across all chats)."""
    __tablename__ = "memories"
    id: Mapped[int] = mapped_column(primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)  # chat where it was saved
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Conversation(Base):
    """One entry of the sidebar history. Messages themselves live in the LangGraph checkpointer."""
    __tablename__ = "conversations"
    thread_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default=DEFAULT_TITLE)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Document(Base):
    """A file uploaded to a chat and indexed in ChromaDB."""
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    path: Mapped[str] = mapped_column(String(500))
    chunks: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


def init_db() -> None:
    Base.metadata.create_all(engine)


init_db()


# ── Long-term memory ─────────────────────────────────────────────
def save_memory(content: str, thread_id: str = "default") -> str:
    content = content.strip()
    if not content:
        return "Nothing to save."
    with SessionLocal() as s:
        existing = s.scalars(select(Memory)).all()
        if any(m.content.lower() == content.lower() for m in existing):
            return "Already remembered."
        s.add(Memory(thread_id=thread_id, content=content))
        s.commit()
    return "Saved."


def search_memory(query: str = "", limit: int = 8) -> list[str]:
    """Keyword search; falls back to the most recent memories so the LLM can judge relevance."""
    tokens = re.findall(r"\w{3,}", query.lower())
    with SessionLocal() as s:
        stmt = select(Memory).order_by(Memory.created_at.desc()).limit(limit)
        if tokens:
            matched = s.scalars(
                select(Memory)
                .where(or_(*[Memory.content.ilike(f"%{t}%") for t in tokens]))
                .order_by(Memory.created_at.desc())
                .limit(limit)
            ).all()
            if matched:
                return [m.content for m in matched]
        return [m.content for m in s.scalars(stmt).all()]


# ── Conversations (sidebar) ──────────────────────────────────────
def derive_title(message: str, max_len: int = 48) -> str:
    text = re.sub(r"\s+", " ", message).strip()
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"


def touch_conversation(thread_id: str, first_message: str | None = None) -> str:
    """Create the conversation if needed, bump its timestamp, and title it from the first message."""
    with SessionLocal() as s:
        conv = s.get(Conversation, thread_id)
        if conv is None:
            conv = Conversation(thread_id=thread_id, title=DEFAULT_TITLE)
            s.add(conv)
        if first_message and conv.title == DEFAULT_TITLE:
            conv.title = derive_title(first_message)
        conv.updated_at = _now()
        s.commit()
        return conv.title


def list_conversations() -> list[dict]:
    with SessionLocal() as s:
        rows = s.scalars(select(Conversation).order_by(Conversation.updated_at.desc())).all()
        return [{"thread_id": c.thread_id, "title": c.title, "updated_at": _iso(c.updated_at)} for c in rows]


def rename_conversation(thread_id: str, title: str) -> bool:
    with SessionLocal() as s:
        conv = s.get(Conversation, thread_id)
        if conv is None:
            return False
        conv.title = title.strip()[:200] or DEFAULT_TITLE
        s.commit()
        return True


def delete_conversation(thread_id: str) -> list[str]:
    """Delete a chat and its document records. Returns the uploaded file paths to remove from disk.
    Saved memories are kept on purpose: they belong to the user, not to one chat."""
    with SessionLocal() as s:
        paths = [d.path for d in s.scalars(select(Document).where(Document.thread_id == thread_id)).all()]
        for d in s.scalars(select(Document).where(Document.thread_id == thread_id)).all():
            s.delete(d)
        conv = s.get(Conversation, thread_id)
        if conv:
            s.delete(conv)
        s.commit()
        return paths


# ── Uploaded documents ───────────────────────────────────────────
def add_document(thread_id: str, filename: str, path: str, chunks: int) -> None:
    with SessionLocal() as s:
        s.add(Document(thread_id=thread_id, filename=filename, path=path, chunks=chunks))
        s.commit()


def list_documents(thread_id: str) -> list[dict]:
    with SessionLocal() as s:
        rows = s.scalars(select(Document).where(Document.thread_id == thread_id).order_by(Document.id)).all()
        return [{"filename": d.filename, "chunks": d.chunks} for d in rows]