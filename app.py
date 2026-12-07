import streamlit as st

import rag

st.set_page_config(page_title="Enterprise RAG Assistant", page_icon="🏢", layout="wide")
st.title("🏢 Enterprise RAG Assistant")
st.caption("Ask questions about your company documents. Answers come with sources.")

rag.DATA_DIR.mkdir(exist_ok=True)

# ---------------- Sidebar: upload + document list ----------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploaded and st.button("Index uploaded files"):
        with st.spinner("Indexing..."):
            for f in uploaded:
                path = rag.DATA_DIR / f.name
                path.write_bytes(f.getbuffer())
                n = rag.ingest_file(path)
                st.success(f"{f.name}: {n} chunks")

    if st.button("Re-index everything in data/"):
        with st.spinner("Indexing..."):
            counts = rag.ingest_folder()
        st.success(f"Indexed {len(counts)} files")

    sources = rag.list_sources()
    st.markdown("**Indexed documents**")
    for s in sources:
        st.write(f"📄 {s}")
    if not sources:
        st.info("No documents yet. Upload some to start.")

    choice = st.selectbox("Search in", ["All documents"] + sources)
    source_filter = None if choice == "All documents" else choice

# ---------------- Chat ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            with st.expander("Sources"):
                for h in msg["hits"]:
                    st.markdown(f"**{h['source']}**, page {h['page']} (similarity {h['score']})")
                    st.caption(h["text"][:400] + "...")

question = st.chat_input("Ask about your company documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            try:
                reply, hits = rag.answer(question, history=history, source=source_filter)
            except Exception as e:  # e.g. missing API key
                reply, hits = f"Error: {e}", []
        st.markdown(reply)
        if hits:
            with st.expander("Sources"):
                for h in hits:
                    st.markdown(f"**{h['source']}**, page {h['page']} (similarity {h['score']})")
                    st.caption(h["text"][:400] + "...")

    st.session_state.messages.append({"role": "assistant", "content": reply, "hits": hits})
