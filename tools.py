"""Tools the agent can call."""
import ast
import math
import operator
import re

from dotenv import load_dotenv

load_dotenv()  # Tavily reads TAVILY_API_KEY when the tool is created below

from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_tavily import TavilySearch  # noqa: E402
from sqlalchemy import select  # noqa: E402

from database import Memory, SessionLocal  # noqa: E402
from rag import retrieve_from_rag  # noqa: E402

# If app.py names chats "<visitor id>_<chat id>", memory stays private to that visitor.
_OWNER_RE = re.compile(r"^([0-9a-f]{16}_)")


def _thread_id(config: RunnableConfig) -> str:
    return (config or {}).get("configurable", {}).get("thread_id", "default")


def _memories(thread_id: str) -> list[str]:
    """Saved facts visible from this chat, newest first."""
    match = _OWNER_RE.match(thread_id)
    if match:
        where = Memory.thread_id.startswith(match.group(1), autoescape=True)
    else:  # no visitor prefix: only memories that belong to no visitor
        where = ~Memory.thread_id.contains("_", autoescape=True)
    with SessionLocal() as s:
        rows = s.scalars(select(Memory).where(where).order_by(Memory.created_at.desc())).all()
        return [m.content for m in rows]


web_search = TavilySearch(
    name="web_search",
    max_results=5,
    description=(
        "Search the web for current or recent information: news, today's events, prices, "
        "latest versions, or anything that may have changed recently. Input: a short search query."
    ),
)

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCTIONS = {
    **{n: getattr(math, n) for n in (
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan",
        "log", "log10", "log2", "exp", "factorial", "ceil", "floor")},
    "abs": abs, "round": round, "min": min, "max": max,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        args = [_evaluate(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 1000:
            raise ValueError("Factorial too large")
        return _FUNCTIONS[node.func.id](*args)
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression, e.g. '(12.5 * 4) / 3', '2 ** 10', 'sqrt(144) + 3'.
    Supports + - * / // % **, parentheses, pi, e, and sqrt, sin, cos, tan, log, log10, exp, abs, round, factorial."""
    try:
        expr = expression.replace("^", "**")
        if not re.search(r"[A-Za-z]\w*\s*\(", expr):  # no function call: commas are thousands separators
            expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr)
        result = _evaluate(ast.parse(expr, mode="eval"))
        return str(round(result, 10) if isinstance(result, float) else result)
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as exc:
        return f"Error: could not evaluate '{expression}' ({exc})."


@tool
def search_uploaded_documents(query: str, config: RunnableConfig) -> str:
    """Search the documents the user uploaded in this chat (PDF, DOCX, TXT, MD, PY, CSV).
    Use it whenever the question concerns an uploaded file. Input: a natural-language query."""
    return retrieve_from_rag(query, thread_id=_thread_id(config))


@tool
def remember_this(fact: str, config: RunnableConfig) -> str:
    """Save a lasting fact or preference about the user, such as their name, for later chats.
    Input: one self-contained sentence, e.g. 'The user's name is Alex.'"""
    fact = fact.strip()[:500]
    if not fact:
        return "Nothing to save."
    thread_id = _thread_id(config)
    if any(m.lower() == fact.lower() for m in _memories(thread_id)):
        return "Already remembered."
    with SessionLocal() as s:
        s.add(Memory(thread_id=thread_id, content=fact))
        s.commit()
    return "Saved."


@tool
def recall_memory(config: RunnableConfig) -> str:
    """Look up what was previously saved about the user (name, preferences, facts)."""
    memories = _memories(_thread_id(config))[:20]
    return "\n".join(f"- {m}" for m in memories) if memories else "No saved memories yet."