import os
import sys
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.config import Config
from app.core.document_processor import process_pdf
from app.core.vector_store import add_documents_to_store, collection_exists_and_has_data
from app.core.rag_pipeline import ask_question
from app.utils.helpers import setup_logging, save_uploaded_file, format_similarity_score, truncate_text

setup_logging("INFO")

st.set_page_config(
    page_title="DocuQuery — RAG PDF Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
    :root {
        --primary: #2563eb;
        --primary-light: #dbeafe;
        --border: #e2e8f0;
        --text: #1e293b;
        --text-muted: #64748b;
        --success: #059669;
        --warning: #d97706;
        --mono: 'IBM Plex Mono', monospace;
        --sans: 'IBM Plex Sans', sans-serif;
    }
    html, body, [class*="css"] { font-family: var(--sans); }
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 50%, #3b82f6 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(37, 99, 235, 0.3);
    }
    .main-header h1 { margin: 0; font-size: 2rem; font-weight: 600; }
    .main-header p  { margin: 0.4rem 0 0; opacity: 0.85; font-size: 0.95rem; }
    .chat-user {
        background: var(--primary);
        color: white;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0 0.5rem 20%;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .chat-assistant {
        background: white;
        color: var(--text);
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 20% 0.5rem 0;
        font-size: 0.95rem;
        line-height: 1.6;
        border: 1px solid var(--border);
    }
    .source-card {
        background: white;
        border: 1px solid var(--border);
        border-left: 4px solid var(--primary);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        font-family: var(--mono);
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .score-badge {
        background: var(--primary-light);
        color: var(--primary);
        padding: 2px 8px;
        border-radius: 99px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .status-ok   { color: var(--success); font-weight: 600; }
    .status-warn { color: var(--warning); font-weight: 600; }
    .sidebar-section {
        font-family: var(--mono);
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin: 1.2rem 0 0.5rem;
    }
    .empty-state {
        text-align: center;
        padding: 3rem 2rem;
        color: var(--text-muted);
    }
    .footer {
        font-family: var(--mono);
        font-size: 0.72rem;
        color: var(--text-muted);
        text-align: center;
        padding: 1.5rem 0 0.5rem;
        border-top: 1px solid var(--border);
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

if "show_arch" not in st.session_state:
    st.session_state.show_arch = False

st.markdown("""
<div class="main-header">
    <h1>📚 DocuQuery</h1>
    <p>RAG-powered document Q&A · HuggingFace Embeddings · Milvus · LangChain</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ DocuQuery Settings")
    st.markdown('<div class="sidebar-section">System Status</div>', unsafe_allow_html=True)

    try:
        has_data = collection_exists_and_has_data()
        st.markdown(
            f'<span class="status-ok">● Milvus Vector Store Active</span> '
            f'{"— documents indexed" if has_data else "— no documents yet"}',
            unsafe_allow_html=True
        )
    except Exception:
        st.markdown(
            '<span class="status-warn">● Milvus Vector Store Inactive</span> — check your Milvus connection',
            unsafe_allow_html=True
        )

    st.markdown(f"**LLM:** `{Config.LLM_PROVIDER}` / `{Config.OLLAMA_MODEL if Config.LLM_PROVIDER == 'ollama' else Config.OPENAI_MODEL}`")
    st.markdown("**Embeddings:** `all-MiniLM-L6-v2`")
    st.divider()

    st.markdown('<div class="sidebar-section">Upload Documents</div>', unsafe_allow_html=True)
    st.caption("Upload one or more PDFs to build your knowledge base.")

    uploaded_files = st.file_uploader(
        label="Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        file_path = save_uploaded_file(uploaded_file, Config.UPLOAD_DIR)
                        chunks = process_pdf(file_path)
                        st.info(f"📄 {uploaded_file.name}: {len(chunks)} chunks created")
                        count = add_documents_to_store(chunks)
                        st.success(f"✅ Stored {count} chunks in Milvus")
                        st.session_state.processed_files.add(uploaded_file.name)
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")

    st.divider()
    st.markdown('<div class="sidebar-section">Retrieval Settings</div>', unsafe_allow_html=True)

    top_k = st.slider(
        "Chunks to retrieve (top-K)",
        min_value=1,
        max_value=10,
        value=Config.TOP_K_RESULTS,
        help="More chunks = more context for the LLM, but slower and may dilute relevance."
    )

    st.divider()
    st.markdown('<div class="sidebar-section">Actions</div>', unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.rerun()

    if st.button("📋 Show Architecture", use_container_width=True):
        st.session_state.show_arch = not st.session_state.show_arch

    st.divider()
    st.markdown(
        '<div style="font-size:0.75rem;color:#94a3b8">'
        'DocuQuery v1.0 · Built with LangChain, Milvus, HuggingFace'
        '</div>',
        unsafe_allow_html=True
    )

chat_col, sources_col = st.columns([3, 2], gap="large")

with chat_col:
    st.markdown("### 💬 Chat")

    if st.session_state.show_arch:
        st.markdown("""
        **RAG Architecture:**
""")
        st.divider()

    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-state">
            <strong>📄 No conversation yet</strong><br><br>
            Upload a PDF in the sidebar, then ask a question below.
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">🧑 {msg["content"]}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant">🤖 {msg["content"]}</div>',
                    unsafe_allow_html=True
                )

    st.markdown("")

    with st.form(key="question_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask a question:",
            placeholder="e.g. What are the main findings? Who are the authors?",
            label_visibility="collapsed",
        )
        col1, col2 = st.columns([5, 1])
        with col2:
            submitted = st.form_submit_button("Send →", use_container_width=True)

    if submitted and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("🔍 Retrieving chunks and generating answer..."):
            try:
                result = ask_question(user_input)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer = f"❌ Error: {str(e)} — Make sure Milvus is running and a PDF is uploaded."
                sources = []

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_sources = sources
        st.rerun()

with sources_col:
    st.markdown("### 🔍 Retrieved Sources")
    st.caption("These chunks were used to generate the answer.")

    if not st.session_state.last_sources:
        st.markdown("""
        <div class="empty-state">
            <strong>🔎 No sources yet</strong><br><br>
            Sources appear here after you ask a question.
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, (doc, score) in enumerate(st.session_state.last_sources):
            source_name = doc.metadata.get("source", "unknown")
            chunk_idx = doc.metadata.get("chunk_index", i)
            similarity_label = format_similarity_score(score)
            preview = truncate_text(doc.page_content, max_chars=280)

            st.markdown(f"""
            <div class="source-card">
                <div class="source-header">
                    <span>📄 {source_name} · chunk {chunk_idx}</span>
                    <span class="score-badge">{similarity_label}</span>
                </div>
                <div style="color: var(--text); line-height: 1.55;">{preview}</div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("View full chunk texts"):
            for i, (doc, score) in enumerate(st.session_state.last_sources):
                st.markdown(f"**Chunk {i+1}** — Score: `{score:.4f}`")
                st.text(doc.page_content)
                st.divider()

st.markdown("""
<div class="footer">
    DocuQuery · RAG Portfolio Project · LangChain + Milvus + HuggingFace · Built for interview demos
</div>
""", unsafe_allow_html=True)