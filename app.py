import streamlit as st
from config import UPLOAD_DIR, LLM_MODEL, EMBED_MODEL
from src.ingestion import load_document
from src.chunking import chunk_pages
from src.embeddings import embed_texts
from src.vector_store import VectorStore
from src.rag import answer_question
from src.summarizer import summarize_document

st.set_page_config(page_title="Local LLM Notebook", page_icon="📓", layout="wide")

if "store" not in st.session_state:
    st.session_state.store = VectorStore()
    st.session_state.messages = []
    st.session_state.summaries = {}
store = st.session_state.store


def index_file(uploaded) -> int:
    path = UPLOAD_DIR / uploaded.name
    path.write_bytes(uploaded.getbuffer())
    chunks = chunk_pages(load_document(path))
    store.add(chunks, embed_texts([c["text"] for c in chunks]))
    return len(chunks)


# ---------- Sidebar: sources ----------
with st.sidebar:
    st.title("📓 Local LLM Notebook")
    st.caption(f"100% on-device · LLM: {LLM_MODEL} · Embeddings: {EMBED_MODEL}")

    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    for f in files or []:
        if store.has_document(f.name):
            continue
        with st.spinner(f"Indexing {f.name}..."):
            try:
                n = index_file(f)
                st.toast(f"Indexed {f.name} ({n} chunks)")
            except Exception as e:
                st.error(f"{f.name}: {e}")

    st.subheader("Indexed documents")
    docs = store.documents()
    if not docs:
        st.info("No documents yet. Upload one to start.")
    for name, n in docs.items():
        st.write(f"📄 **{name}** · {n} chunks")

    if docs:
        st.subheader("Summarize")
        choice = st.selectbox("Document", list(docs))
        if st.button("Generate summary", use_container_width=True):
            with st.spinner("Summarizing (this can take a while)..."):
                try:
                    st.session_state.summaries[choice] = summarize_document(store.get_chunks(choice))
                except RuntimeError as e:
                    st.error(str(e))

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Main: summaries + chat ----------
for name, text in st.session_state.summaries.items():
    with st.expander(f"📝 Summary: {name}", expanded=True):
        st.markdown(text)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        for s in m.get("sources", []):
            with st.expander(f"[{s['id']}] {s['source']} · p.{s['page']} · score {s['score']}"):
                st.write(s["text"])

if question := st.chat_input("Ask about your documents...", disabled=not docs):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking locally..."):
            try:
                res = answer_question(store, question)
            except RuntimeError as e:
                res = {"answer": f"⚠️ {e}", "sources": []}
        st.markdown(res["answer"])
        for s in res["sources"]:
            with st.expander(f"[{s['id']}] {s['source']} · p.{s['page']} · score {s['score']}"):
                st.write(s["text"])
    st.session_state.messages.append(
        {"role": "assistant", "content": res["answer"], "sources": res["sources"]})