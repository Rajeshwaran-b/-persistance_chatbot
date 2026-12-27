from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "chat_history.db"


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.environ["GEMINI_MODEL"],
        api_key=os.environ["GEMINI_API_KEY"],
    )


def _chat(state: MessagesState) -> dict:
    return {"messages": [_get_llm().invoke(state["messages"])]}


def build_graph() -> tuple:
    builder = StateGraph(MessagesState)
    builder.add_node("chat", _chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()
    _ensure_titles_table(conn)
    return builder.compile(checkpointer=checkpointer), conn


DEFAULT_TITLE = "New Chat"

_SMALL_TALK = {
    "hi",
    "hii",
    "hello",
    "hey",
    "yo",
    "sup",
    "ok",
    "okay",
    "k",
    "thanks",
    "thank",
    "thx",
    "you",
    "bye",
    "goodbye",
    "good",
    "morning",
    "evening",
    "night",
    "there",
    "how",
    "are",
    "what",
    "up",
    "yes",
    "no",
    "sure",
    "cool",
    "nice",
    "great",
    "please",
    "a",
    "lot",
    "is",
    "the",
    "an",
    "me",
    "my",
    "i",
    "we",
    "it",
    "this",
    "that",
    "and",
    "or",
    "but",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "about",
    "can",
    "could",
    "would",
    "will",
    "do",
    "does",
    "did",
    "help",
}


def is_meaningful_message(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = [token for token in cleaned.split() if token not in _SMALL_TALK]
    return len(" ".join(tokens)) >= 6


def _ensure_titles_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS thread_titles ("
        "thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
    )
    conn.commit()


def get_titles(conn: sqlite3.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT thread_id, title FROM thread_titles").fetchall())


def get_title(conn: sqlite3.Connection, thread_id: str) -> str | None:
    row = conn.execute(
        "SELECT title FROM thread_titles WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    return row[0] if row else None


def set_title(conn: sqlite3.Connection, thread_id: str, title: str) -> None:
    conn.execute(
        "INSERT INTO thread_titles (thread_id, title) VALUES (?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
        (thread_id, title),
    )
    conn.commit()


_GENERIC_TITLES = {
    "chat",
    "conversation",
    "new chat",
    "hello",
    "greeting",
    "help",
    "question",
    "user question",
    "general discussion",
}

_TITLE_INSTRUCTIONS = (
    "Create a title for a conversation that starts with the user message below. "
    "Rules: 3 to 6 words, name the specific topic and key terms, title case, "
    "no quotes, no punctuation at the end, no filler words. "
    "Never use generic titles like 'Chat', 'Conversation', 'Greeting', "
    "'Question' or 'Help'. Reply with the title only."
)


_GENERIC_MARKERS = ("conversation", "greeting", "general discussion", "small talk")


def generate_title(first_message: str) -> str:
    response = _get_llm().invoke(
        [("system", _TITLE_INSTRUCTIONS), ("human", first_message[:2000])]
    )
    title = " ".join(message_text(response).split()).strip("\"'`#*- ")
    words = title.split()
    if len(words) > 6:
        title = " ".join(words[:6])
    lower = title.lower()
    if (
        not title
        or lower in _GENERIC_TITLES
        or (len(words) <= 4 and any(marker in lower for marker in _GENERIC_MARKERS))
    ):
        fallback = " ".join(first_message.split())[:40].rstrip()
        title = fallback or "New chat"
    return title


def maybe_generate_title(
    conn: sqlite3.Connection, thread_id: str, message: str
) -> str | None:
    current = get_title(conn, thread_id)
    if current and current != DEFAULT_TITLE:
        return None
    if not is_meaningful_message(message):
        if current is None:
            set_title(conn, thread_id, DEFAULT_TITLE)
            return DEFAULT_TITLE
        return None
    title = generate_title(message)
    set_title(conn, thread_id, title)
    return title


def list_thread_ids(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT thread_id, MAX(checkpoint_id) AS last FROM checkpoints GROUP BY thread_id ORDER BY last DESC"
    ).fetchall()
    return [row[0] for row in rows]


def load_messages(graph, thread_id: str) -> list:
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def message_text(message) -> str:
    if isinstance(message.content, str):
        return message.content
    parts = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def ask(graph, thread_id: str, text: str):
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"messages": [("user", text)]}, config)


def stream_reply(graph, thread_id: str, text: str):
    config = {"configurable": {"thread_id": thread_id}}
    for chunk, metadata in graph.stream(
        {"messages": [("user", text)]}, config, stream_mode="messages"
    ):
        if metadata.get("langgraph_node") == "chat" and chunk.content:
            yield message_text(chunk)