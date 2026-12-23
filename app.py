"""
app.py - the web interface (built with Streamlit).
Run with:  streamlit run app.py

Streamlit re-runs this whole file top-to-bottom every time you click something.
st.session_state is how we remember things (like chat history) between re-runs.
"""

import streamlit as st
import rag

st.set_page_config(page_title="Study Assistant", page_icon="📚", layout="wide")
st.title("📚 Offline AI Study Assistant")
st.caption(f"Runs 100% on your laptop · Model: {rag.CHAT_MODEL}")


def show_sources(hits):
    """Collapsible box showing exactly which notes the answer came from."""
    with st.expander("📎 Sources used"):
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**[{i}] {h['source']} — page {h['page']}**")
            st.caption(h["text"][:300] + "...")


# ---------- Sidebar: manage your PDF library ----------
with st.sidebar:
    st.header("Your library")
    files = st.file_uploader("Upload notes / syllabus / PYQs (PDF)", type="pdf", accept_multiple_files=True)

    if st.button("➕ Add to library", disabled=not files):
        for f in files:
            with st.spinner(f"Reading {f.name}..."):
                try:
                    n = rag.add_pdf(f, f.name)
                except Exception as e:
                    st.error(f"Failed on {f.name}: {e}\nIs Ollama running?")
                    continue
            if n:
                st.success(f"{f.name}: {n} chunks added")
            else:
                st.warning(f"{f.name}: no text found (scanned/handwritten PDF?)")

    sources = rag.list_sources()
    st.subheader(f"Indexed files ({len(sources)})")
    for s in sources:
        st.write("•", s)

    if sources and st.button("🗑️ Clear library"):
        rag.clear_library()
        st.session_state.messages = []
        st.rerun()

# ---------- Main area: two modes ----------
ask_tab, quiz_tab = st.tabs(["💬 Ask", "📝 Quiz me"])

with ask_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Re-draw the chat history (needed because Streamlit re-runs the script)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("hits"):
                show_sources(msg["hits"])

    question = st.chat_input("Ask anything from your notes...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            try:
                hits = rag.search(question)
                if not hits:
                    reply = "Your library is empty. Upload a PDF from the sidebar first."
                    st.markdown(reply)
                else:
                    reply = st.write_stream(rag.answer(question, hits))  # types out live
                    show_sources(hits)
            except Exception as e:
                hits, reply = [], f"Error: {e}. Make sure Ollama is running."
                st.error(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply, "hits": hits})

with quiz_tab:
    topic = st.text_input("Topic to be quizzed on", placeholder="e.g. Kirchhoff's laws")
    num = st.slider("Number of questions", 3, 10, 5)
    if st.button("Generate quiz", disabled=not topic):
        try:
            stream, hits = rag.make_quiz(topic, num)
            if stream is None:
                st.warning("Upload some notes first.")
            else:
                st.write_stream(stream)
                show_sources(hits)
        except Exception as e:
            st.error(f"Error: {e}. Make sure Ollama is running.")
