import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")
st.title("📚 Enterprise Knowledge Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload", type=["pdf", "docx", "txt"])
    if uploaded_file:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        resp = requests.post(f"{API_URL}/upload", files=files)
        if resp.status_code == 200:
            st.success("Uploaded!")
            if st.button("Build Index"):
                idx_resp = requests.post(f"{API_URL}/index")
                if idx_resp.status_code == 200:
                    st.success("Index built!")
    
    if st.button("Clear Chat"):
        st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.write(f"- {s['metadata'].get('doc_name', 'Unknown')}, conf: {s.get('rerank_score', 0):.2f}")

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    resp = requests.post(f"{API_URL}/ask", json={"question": prompt})
    if resp.status_code == 200:
        data = resp.json()
        with st.chat_message("assistant"):
            st.markdown(data["answer"])
            if data["sources"]:
                with st.expander("Sources"):
                    for s in data["sources"]:
                        st.write(f"- {s['metadata'].get('doc_name', 'Unknown')}, conf: {s.get('rerank_score', 0):.2f}")
        st.session_state.messages.append({"role": "assistant", "content": data["answer"], "sources": data["sources"]})