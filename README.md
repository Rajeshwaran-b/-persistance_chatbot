# Persistent Chatbot

A Streamlit chatbot with persistent conversation memory, built with LangGraph, a SQLite checkpointer, and Google Gemini via LangChain.

## Features

- **Persistent conversations** - every chat is checkpointed to `chat_history.db` with LangGraph's `SqliteSaver`, so history survives app restarts.
- **Multiple threads** - start new chats and resume old ones from the sidebar.
- **Streaming responses** - assistant replies are streamed token by token with `graph.stream(stream_mode="messages")` and `st.write_stream`.
- **Automatic chat titles** - the first meaningful message is analyzed and summarized into a 3-6 word title. Greetings and short messages keep the title `New Chat` until a meaningful follow-up arrives.

## Project structure

```
src/persistance_chatbot/
├── __init__.py   # entry point (launches Streamlit)
├── app.py        # Streamlit UI
└── graph.py      # LangGraph graph, SQLite checkpointer, title generation
tests/
└── test_titles.py
```

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

`.env` is git-ignored - never commit your API key.

## Run

```bash
uv run persistance-chatbot
```

or directly:

```bash
uv run streamlit run src/persistance_chatbot/app.py
```

## Test

```bash
uv run pytest
```

The title tests use a fake LLM and an in-memory SQLite database, so no API key or network access is needed.

## How it works

1. `graph.py` builds a `StateGraph` over `MessagesState` with a single `chat` node that calls Gemini.
2. The graph is compiled with a `SqliteSaver` checkpointer; each conversation is identified by a `thread_id`.
3. `app.py` keeps the current `thread_id` in `st.session_state`, renders history from the checkpoint, and streams new replies.
4. Titles are stored in a `thread_titles` table. A message must pass `is_meaningful_message()` before a title is generated, and an existing real title is never overwritten.
