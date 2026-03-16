import streamlit as st
import uuid
import os
import tempfile
from ingest import ingest_documents
from rag_chain import create_rag_chain, get_answer

st.set_page_config(
    page_title="Healthcare Document Assistant",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Healthcare Document Assistant")
st.caption("Upload clinical documents, SOPs, or FDA guidelines and ask questions in plain English.")

# Medical disclaimer
st.warning(
    "⚠️ This tool is for informational purposes only. "
    "Always consult a qualified healthcare professional for medical decisions."
)

# ── SESSION STATE INIT ────────────────────────────────────────
# Generate a unique session ID per user session
# This isolates each user's ChromaDB collection
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    st.session_state.chain = None

if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# ── SIDEBAR: FILE UPLOAD ──────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")
    st.write("Supported: PDF files only")

    uploaded_files = st.file_uploader(
        "Upload your healthcare documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("🔄 Process Documents", type="primary"):
        with st.spinner("Processing documents..."):
            # Save uploaded files to temp directory
            temp_paths = []
            temp_dir = tempfile.mkdtemp()

            for uploaded_file in uploaded_files:
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                temp_paths.append(temp_path)

            # Ingest and create chain
            vectorstore = ingest_documents(temp_paths, st.session_state.session_id)
            st.session_state.chain = create_rag_chain(st.session_state.session_id)
            st.session_state.docs_processed = True
            st.session_state.messages = []  # reset chat on new docs

        st.success(f"✅ {len(uploaded_files)} document(s) processed!")
        st.write("You can now ask questions in the chat.")

    if st.session_state.docs_processed:
        st.divider()
        if st.button("🗑️ Clear and Start Over"):
            st.session_state.messages = []
            st.session_state.chain = None
            st.session_state.docs_processed = False
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.rerun()

# ── MAIN CHAT AREA ────────────────────────────────────────────
if not st.session_state.docs_processed:
    st.info("👈 Upload documents from the sidebar to get started.")
else:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📄 Sources"):
                    for src in message["sources"]:
                        st.write(f"• {src}")

    # Handle user input
    if user_input := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                response = get_answer(st.session_state.chain, user_input)

            st.markdown(response["answer"])

            if response["sources"]:
                with st.expander("📄 Sources"):
                    for src in response["sources"]:
                        st.write(f"• {src}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": response["answer"],
            "sources": response["sources"]
        })
