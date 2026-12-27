from __future__ import annotations

import uuid

import streamlit as st

from presistance_chatbot.graph import (
    build_graph,
    get_titles,
    list_thread_ids,
    load_messages,
    maybe_generate_title,
    message_text,
    stream_reply,
)

st.set_page_config(page_title="Presistent Chatbot", page_icon="💬")


@st.cache_resource
def get_graph():
    return build_graph()


graph, conn = get_graph()

if "thread_id" not in st.session_state:
    threads = list_thread_ids(conn)
    st.session_state.thread_id = threads[0] if threads else str(uuid.uuid4())

with st.sidebar:
    st.header("Conversations")
    if st.button("New chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    threads = list_thread_ids(conn)
    titles = get_titles(conn)
    options = [st.session_state.thread_id] + [
        t for t in threads if t != st.session_state.thread_id
    ]
    choice = st.selectbox(
        "Resume conversation",
        options=options,
        index=0,
        format_func=lambda t: (
            f"{titles.get(t, t[:8])}"
            f"{' (current)' if t == st.session_state.thread_id else ''}"
        ),
        key=f"thread_select_{st.session_state.thread_id}",
    )
    if choice != st.session_state.thread_id:
        st.session_state.thread_id = choice
        st.rerun()
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")

st.title("💬 Persistent Chatbot")
st.caption("LangGraph + SQLite checkpointer + Gemini")

for message in load_messages(graph, st.session_state.thread_id):
    role = "assistant" if message.type == "ai" else "user"
    with st.chat_message(role):
        st.markdown(message_text(message))

if prompt := st.chat_input("Type your message..."):
    thread_id = st.session_state.thread_id

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        st.write_stream(stream_reply(graph, thread_id, prompt))

    if maybe_generate_title(conn, thread_id, prompt):
        st.rerun()