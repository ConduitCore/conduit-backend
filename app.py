"""Web demo:  streamlit run app.py"""
import streamlit as st

import core
import sync_moodle

st.set_page_config(page_title="Conduit-Core Assistant", page_icon="🎓")
st.title("🎓 Conduit-Core Academic Assistant")
st.caption("Moodle-py → RAG-Engine (ChromaDB) → Gemini")

with st.sidebar:
    st.subheader("Moodle data")
    if st.button("Sync from Moodle"):
        with st.status("Syncing...", expanded=True) as status:
            result = sync_moodle.sync(log=st.write)
            core.reset_index()
            status.update(label=f"Synced {result['courses']} courses", state="complete")

if "msgs" not in st.session_state:
    st.session_state.msgs = []

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], 1):
                    st.markdown(f"**[{i}] {s['file']} (p{s['page']})**")
                    st.caption(s["text"][:400])

if q := st.chat_input("Ask about deadlines, assignments, course material..."):
    st.session_state.msgs.append({"role": "user", "text": q})
    with st.chat_message("user"):
        st.markdown(q)
    hist = [("Student" if m["role"] == "user" else "Assistant", m["text"])
            for m in st.session_state.msgs[:-1]]
    with st.chat_message("assistant"):
        with st.spinner("Searching Moodle data..."):
            answer, sources = core.ask(q, hist)
        st.markdown(answer)
        with st.expander("Sources"):
            for i, s in enumerate(sources, 1):
                st.markdown(f"**[{i}] {s['file']} (p{s['page']})**")
                st.caption(s["text"][:400])
    st.session_state.msgs.append({"role": "assistant", "text": answer, "sources": sources})
