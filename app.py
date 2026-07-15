"""
app.py
------
DocSensei: PDF and DOCX Q&A

Three pages (sidebar nav):
  - Ask Document     -> chat with citations + sources/insights panel
  - Upload & Index    -> drag-and-drop upload, chunking config, live indexing timeline
  - Compare Chunking  -> run Strategy A vs Strategy B on the same doc, full metrics table

Run:  streamlit run app.py
"""

import os
import json
import tempfile
import datetime
import base64
from html import escape
import streamlit as st
import pandas as pd

from document_loader import load_document
from chunking_strategies import strategy_a_recursive, strategy_b_character, STRATEGIES
from rag_pipeline import (
    build_vectorstore,
    cleanup_chroma_dirs,
    cleanup_old_chroma_dirs,
    get_llm,
    new_chroma_persist_dir,
    release_vectorstore,
    answer_question,
    RateLimitError,
)
from evaluate_chunking import compare_strategies

st.set_page_config(page_title="DocSensei: PDF & DOCX Q&A", page_icon="📘", layout="wide")

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown("""<style>
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
.block-container { padding-top: 2rem; max-width: 1450px; }

.card {
    background: #ffffff; border: 1px solid #eef0f4; border-radius: 16px;
    padding: 20px 24px; box-shadow: 0 1px 3px rgba(16,24,40,0.06); margin-bottom: 16px;
}
.card h4 { margin: 0 0 14px 0; font-size: 14px; font-weight: 700; color: #1e1b2e; }

.sidebar-logo {
    display: flex; align-items: center; gap: 10px; padding: 4px 0 2px 0;
}
.sidebar-logo-icon {
    background: linear-gradient(135deg, #6366f1, #4f46e5); width: 38px; height: 38px;
    border-radius: 10px; display: flex; align-items: center; justify-content: center;
    font-size: 18px; box-shadow: 0 2px 6px rgba(79,70,229,0.35);
}
.sidebar-logo-title { font-weight: 800; font-size: 17px; color: #1e1b2e; line-height: 1.1; }
.sidebar-logo-sub { font-size: 11px; color: #8a8a99; font-weight: 500; }

.badge {
    display: inline-flex; align-items: center; padding: 3px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; margin-right: 6px;
}
.badge-indigo { background: #eef2ff; color: #4f46e5; }
.badge-green  { background: #dcfce7; color: #15803d; }
.badge-gray   { background: #f1f5f9; color: #475569; }

.pill {
    display: inline-block; background: #eef2ff; color: #4338ca; padding: 4px 10px;
    border-radius: 8px; font-size: 12px; font-weight: 500; margin: 2px 6px 2px 0;
}
.score-pill {
    float: right; background: #eef2ff; color: #4338ca; padding: 2px 9px;
    border-radius: 8px; font-size: 11px; font-weight: 700;
}
.source-row { padding: 8px 0; border-bottom: 1px solid #f1f1f5; }
.source-row:last-child { border-bottom: none; }
.source-title { font-weight: 600; font-size: 13px; color: #1e1b2e; }
.source-sub { font-size: 12px; color: #8a8a99; margin-top: 1px; }

.insight-row { display: flex; justify-content: space-between; padding: 7px 0; font-size: 13px; }
.insight-row span:first-child { color: #6b7280; }
.insight-row span:last-child { font-weight: 600; color: #1e1b2e; }

.strategy-box { border: 1px solid #eef0f4; border-radius: 10px; padding: 12px 14px; }
.strategy-name { font-size: 12px; font-weight: 600; color: #4f46e5; }
.strategy-sub { font-size: 11px; color: #8a8a99; margin-bottom: 6px; }
.strategy-pct { font-size: 26px; font-weight: 700; color: #1e1b2e; }
.strategy-label { font-size: 11px; color: #8a8a99; }

.winner-box {
    background: #eef2ff; border-radius: 10px; padding: 10px 14px;
    font-size: 13px; color: #4338ca; font-weight: 600; margin-top: 10px;
}

.doc-icon {
    background: #fee2e2; color: #dc2626; border-radius: 10px; width: 42px; height: 42px;
    display: flex; align-items: center; justify-content: center; font-size: 18px; font-weight: 700;
}

.timeline-item { display: flex; gap: 10px; padding: 8px 0; }
.timeline-dot {
    background: #4f46e5; color: white; border-radius: 50%; width: 22px; height: 22px;
    min-width: 22px; display: flex; align-items: center; justify-content: center; font-size: 12px;
}
.timeline-title { font-weight: 600; font-size: 13px; color: #1e1b2e; }
.timeline-sub { font-size: 12px; color: #8a8a99; }
.timeline-time { float: right; font-size: 11px; color: #8a8a99; }

.tip-list { font-size: 13px; color: #4338ca; line-height: 1.9; padding-left: 18px; margin: 0; }

.results-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.results-table th { text-align: left; color: #8a8a99; font-weight: 600; padding: 8px 10px; border-bottom: 1px solid #eef0f4; }
.results-table td { padding: 10px; border-bottom: 1px solid #f5f5f8; vertical-align: middle; }
.bar-bg { background: #eef0f4; border-radius: 6px; height: 6px; width: 100%; margin-top: 4px; }
.bar-fill { background: #4f46e5; border-radius: 6px; height: 6px; }
.trophy { font-size: 18px; }

section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #eee; }
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #c7c9f5 !important; border-radius: 14px !important; background: #fafaff !important;
}

.pro-card {
    background: #eef2ff; border-radius: 12px; padding: 14px 16px; margin-top: 18px;
}
.pro-title { font-size: 13px; font-weight: 700; color: #4338ca; }

.user-row {
    display: flex; align-items: center; gap: 10px; padding: 12px 4px 4px 4px;
    margin-top: 8px; border-top: 1px solid #f1f1f5; font-size: 13px; color: #1e1b2e;
}
.user-avatar {
    background: #4f46e5; color: white; border-radius: 50%; width: 32px; height: 32px;
    display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 13px;
}

.top-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 4px; }
.top-header h2 { margin: 0; }

div[data-testid="stButton"] > button {
    border-radius: 10px !important; font-weight: 600 !important;
}
div[data-testid="stButton"] > button[kind="primary"] {
    background: #4f46e5 !important; border-color: #4f46e5 !important;
    box-shadow: 0 2px 6px rgba(79,70,229,0.3) !important;
}

.sidebar-logo-icon {
    padding: 0; overflow: hidden;
}
.sidebar-logo-icon img {
    width: 100%; height: 100%; object-fit: cover; display: block;
}
.sidebar-logo-fallback {
    color: white; font-size: 18px; font-weight: 800;
}
.user-row b { font-size: 13px; }

.workspace-panel {
    background: linear-gradient(135deg, #ffffff 0%, #f8fbff 100%);
    border: 1px solid #e8ebf7;
    border-radius: 16px;
    padding: 18px 20px;
    margin: 18px 0 16px 0;
    box-shadow: 0 1px 3px rgba(16,24,40,0.05);
}
.workspace-kicker {
    color: #4f46e5; font-size: 11px; font-weight: 800; text-transform: uppercase;
    letter-spacing: .04em; margin-bottom: 6px;
}
.workspace-title {
    font-size: 17px; font-weight: 800; color: #1e1b2e; margin-bottom: 6px;
}
.workspace-copy {
    font-size: 13px; color: #5f6678; line-height: 1.6; margin-bottom: 14px;
}
.mini-stat-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 12px;
}
.mini-stat {
    background: #ffffff; border: 1px solid #edf0f7; border-radius: 12px; padding: 11px 12px;
}
.mini-stat span {
    display: block; color: #7c8496; font-size: 11px; font-weight: 600; margin-bottom: 4px;
}
.mini-stat strong {
    display: block; color: #1e1b2e; font-size: 14px; font-weight: 800; overflow-wrap: anywhere;
}
.flow-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 14px;
}
.flow-step {
    background: #f8fafc; border: 1px solid #edf0f7; border-radius: 12px; padding: 10px;
}
.flow-step b {
    display: inline-flex; width: 22px; height: 22px; align-items: center; justify-content: center;
    background: #eef2ff; color: #4f46e5; border-radius: 50%; font-size: 11px; margin-bottom: 8px;
}
.flow-step span {
    display: block; color: #333a4d; font-size: 12px; font-weight: 700; line-height: 1.35;
}
.prompt-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 12px;
}
.prompt-chip {
    border: 1px solid #e3e7ff; background: #ffffff; color: #4338ca; border-radius: 999px;
    padding: 7px 10px; font-size: 12px; font-weight: 700; text-align: center;
}
.ask-note {
    background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412;
    border-radius: 12px; padding: 10px 12px; font-size: 12px; font-weight: 600; margin-top: 12px;
}
div[data-testid="stChatInput"] {
    border-radius: 14px;
}

@media (max-width: 900px) {
    .mini-stat-grid, .prompt-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .flow-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
DEFAULT_QUESTIONS_PATH = "test_questions_example.json"

defaults = {
    "active_page": "Ask Document",
    "raw_docs": None,
    "vectordb": None,
    "chunks": None,
    "doc_meta": None,
    "indexing_log": [],
    "history": [],
    "comparison": None,
    "test_questions": None,
    "chroma_persist_dir": None,
    "chroma_cleanup_pending": [],
    "chat_error": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def asset_data_uri(relative_path: str, mime_type: str) -> str:
    try:
        with open(os.path.join(os.path.dirname(__file__), relative_path), "rb") as f:
            encoded = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"
    except Exception:
        return ""

LOGO_DATA_URI = asset_data_uri(os.path.join("assets", "docsensei-logo.svg"), "image/svg+xml")

if st.session_state.test_questions is None:
    try:
        with open(DEFAULT_QUESTIONS_PATH) as f:
            st.session_state.test_questions = json.load(f)
    except Exception:
        st.session_state.test_questions = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    logo_markup = (
        f'<img src="{LOGO_DATA_URI}" alt="DocSensei logo">'
        if LOGO_DATA_URI
        else '<span class="sidebar-logo-fallback">D</span>'
    )
    st.markdown(
        '<div class="sidebar-logo">'
        f'<div class="sidebar-logo-icon">{logo_markup}</div>'
        '<div><div class="sidebar-logo-title">DocSensei</div>'
        '<div class="sidebar-logo-sub">PDF & DOCX Q&A</div></div>'
        '</div>', unsafe_allow_html=True,
    )
    st.write("")

    pages = ["Ask Document", "Upload & Index", "Compare Chunking"]
    icons = {"Ask Document": "💬", "Upload & Index": "📤", "Compare Chunking": "🧩"}
    for p in pages:
        if st.button(
            f"{icons[p]}  {p}", key=f"nav_{p}",
            type="primary" if st.session_state.active_page == p else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_page = p
            st.rerun()

    st.divider()
    with st.expander("⚙️ Settings", expanded=False):
        provider = st.selectbox("LLM provider", ["gemini", "anthropic", "openai"], key="provider")
        default_key = ""
        try:
            secret_names = {
                "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
                "gemini": "GOOGLE_API_KEY",
            }
            default_key = st.secrets.get(secret_names[provider], "")
        except Exception:
            default_key = ""  # no secrets.toml configured -- fine, user can paste a key below
        st.text_input(f"{provider.capitalize()} API key", value=default_key, type="password", key="api_key")
        if provider == "gemini":
            st.caption("Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)")
        st.slider("Chunks retrieved when answering (k)", 1, 8, 4, key="top_k")

        # Auto-clear any stale error when the user changes key or provider
        current_sig = f"{provider}:{st.session_state.get('api_key', '')}"
        if current_sig != st.session_state.get("_last_llm_sig"):
            st.session_state["_last_llm_sig"] = current_sig
            if st.session_state.get("chat_error"):
                st.session_state.chat_error = None

    st.markdown('<div style="flex-grow:1;"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pro-card"><div class="pro-title">💎 Built with DocSensei</div>'
        '<ul class="tip-list" style="color:#4338ca;margin-top:6px;">'
        '<li>PDF &amp; DOCX Q&amp;A</li><li>Cited, grounded answers</li>'
        '<li>Chunking strategy comparison</li></ul></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="user-row"><div class="user-avatar">A</div>'
        '<div><b>Akshay</b></div></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Shared: document status card
# ---------------------------------------------------------------------------
def render_doc_card():
    meta = st.session_state.doc_meta
    if not meta:
        return
    c1, c2, c3, c4 = st.columns([0.4, 3, 2, 1.3])
    with c1:
        st.markdown('<div class="doc-icon">📄</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f"**{meta['filename']}**")
        st.caption(f"{meta['size_mb']} MB • {meta['pages']} pages")
    with c3:
        st.markdown(
            f'<span class="badge badge-indigo">{meta["strategy_name"]}</span><br>'
            f'<span style="font-size:12px;color:#8a8a99;">{meta["splitter_name"]}</span>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<span class="badge badge-green">● Indexed</span><br>'
            f'<span style="font-size:12px;color:#8a8a99;">{meta["chunk_count"]} chunks</span>',
            unsafe_allow_html=True,
        )
        if st.button("Re-index", key="reindex_btn"):
            st.session_state.active_page = "Upload & Index"
            st.rerun()

# ---------------------------------------------------------------------------
def render_page_header(title: str, subtitle: str):
    col_title, col_btn = st.columns([4, 1.3])
    with col_title:
        st.markdown(f"## {title}")
        st.caption(subtitle)
    with col_btn:
        st.write("")
        if st.button("📤 Upload New Document", key=f"upload_new_{title}", type="primary", use_container_width=True):
            st.session_state.active_page = "Upload & Index"
            st.rerun()

# ---------------------------------------------------------------------------
# PAGE: Ask Document
# ---------------------------------------------------------------------------
if st.session_state.active_page == "Ask Document":
    render_page_header("Ask Your Document", "Ask questions about your document and get answers with accurate citations.")

    if not st.session_state.vectordb:
        st.info("No document indexed yet. Go to **Upload & Index** to get started.")
    else:
        with st.container():
            st.markdown('<div class="card">', unsafe_allow_html=True)
            render_doc_card()
            st.markdown('</div>', unsafe_allow_html=True)

        col_chat, col_side = st.columns([2.3, 1])

        with col_chat:
            meta = st.session_state.doc_meta or {}
            if not st.session_state.history:
                indexed_name = escape(str(meta.get("filename", "Indexed document")))
                active_strategy = escape(str(meta.get("strategy_name", "Active strategy")))
                chunk_count = escape(str(meta.get("chunk_count", "-")))
                top_k = escape(str(st.session_state.get("top_k", 4)))
                st.markdown(
                    f'<div class="workspace-panel">'
                    f'<div class="workspace-kicker">Question Workspace</div>'
                    f'<div class="workspace-title">{indexed_name} is ready for focused Q&A</div>'
                    f'<div class="workspace-copy">Answers stay grounded in the indexed document and include citations when retrieved context is available.</div>'
                    f'<div class="mini-stat-grid">'
                    f'<div class="mini-stat"><span>Strategy</span><strong>{active_strategy}</strong></div>'
                    f'<div class="mini-stat"><span>Chunks</span><strong>{chunk_count}</strong></div>'
                    f'<div class="mini-stat"><span>Retrieval k</span><strong>{top_k}</strong></div>'
                    f'</div>'
                    f'<div class="prompt-grid">'
                    f'<div class="prompt-chip">Summaries</div>'
                    f'<div class="prompt-chip">Deadlines</div>'
                    f'<div class="prompt-chip">Definitions</div>'
                    f'<div class="prompt-chip">Requirements</div>'
                    f'</div>'
                    f'<div class="ask-note">If the answer is not in the document, the assistant will say "I do not know."</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            for turn in st.session_state.history:
                with st.chat_message("user"):
                    st.write(turn["question"])
                with st.chat_message("assistant"):
                    st.write(turn["answer"])
                    if turn["sources"]:
                        pills = "".join(
                            f'<span class="pill">'
                            f'{"Section" if d.metadata.get("unit") == "section" else "Page"} '
                            f'{d.metadata.get("page","?")}</span>'
                            for d in turn["sources"]
                        )
                        st.markdown(f"**Citations:** {pills}", unsafe_allow_html=True)

            question = st.chat_input("Ask a question about your document...")

            # Show any persistent error from the previous attempt
            if st.session_state.chat_error:
                st.error(st.session_state.chat_error)
                if st.button("✕ Dismiss", key="dismiss_chat_error"):
                    st.session_state.chat_error = None
                    st.rerun()

            if question:
                st.session_state.chat_error = None  # clear previous error on new question
                if not st.session_state.get("api_key"):
                    st.session_state.chat_error = f"Enter your {st.session_state.get('provider','LLM').capitalize()} API key in ⚙️ Settings (sidebar)."
                    st.rerun()
                else:
                    with st.spinner("Thinking..."):
                        try:
                            llm = get_llm(st.session_state.provider, st.session_state.api_key)
                            answer, sources, scores = answer_question(
                                st.session_state.vectordb, llm, question, k=st.session_state.top_k
                            )
                            st.session_state.history.append(
                                {"question": question, "answer": answer, "sources": sources, "scores": scores}
                            )
                            st.rerun()  # success → refresh to show answer in chat
                        except RateLimitError as e:
                            provider = st.session_state.get("provider", "gemini").capitalize()
                            st.session_state.chat_error = (
                                f"**⚠️ {provider} API Quota Exhausted**\n\n"
                                "Your API key has hit its free-tier limit. Here's what you can do:\n\n"
                                "- **Wait** for the quota to reset (usually resets after midnight Pacific time).\n"
                                "- **Switch provider** — change to OpenAI or Anthropic in ⚙️ Settings.\n"
                                "- **Upgrade** your Google AI Studio plan at "
                                "[aistudio.google.com](https://aistudio.google.com/apikey).\n\n"
                                f"*Details: {str(e)[:200]}*"
                            )
                            st.rerun()
                        except Exception as e:
                            err_str = str(e)
                            if any(kw in err_str.lower() for kw in ("api_key", "invalid", "authentication", "401", "unauthorized")):
                                st.session_state.chat_error = (
                                    f"**🔑 Invalid API Key** — The "
                                    f"{st.session_state.get('provider','LLM').capitalize()} key you entered "
                                    "appears to be invalid or expired. Please check it in ⚙️ Settings."
                                )
                            else:
                                st.session_state.chat_error = f"**❌ Error while answering:** {err_str[:400]}"
                            st.rerun()

            if not st.session_state.history:
                st.caption("Use the input above to ask about facts, deadlines, requirements, or explanations from the indexed file.")

        with col_side:
            if st.session_state.history:
                last = st.session_state.history[-1]
                st.markdown('<div class="card"><h4>📎 Sources</h4>', unsafe_allow_html=True)
                for d, s in zip(last["sources"], last["scores"]):
                    unit = "Section" if d.metadata.get("unit") == "section" else "Page"
                    st.markdown(
                        f'<div class="source-row">'
                        f'<span class="score-pill">{s:.2f}</span>'
                        f'<div class="source-title">{unit} {d.metadata.get("page","?")}</div>'
                        f'<div class="source-sub">{d.page_content[:60].strip()}...</div>'
                        f'</div>', unsafe_allow_html=True,
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            meta = st.session_state.doc_meta
            if meta:
                st.markdown(
                    f'<div class="card"><h4>📊 Document Insights</h4>'
                    f'<div class="insight-row"><span>Pages</span><span>{meta["pages"]}</span></div>'
                    f'<div class="insight-row"><span>Total Chunks</span><span>{meta["chunk_count"]}</span></div>'
                    f'<div class="insight-row"><span>File Type</span><span>{meta["file_type"]}</span></div>'
                    f'<div class="insight-row"><span>Indexed At</span><span>{meta["indexed_at"]}</span></div>'
                    f'</div>', unsafe_allow_html=True,
                )

            comp = st.session_state.comparison
            if comp:
                a, b = comp["Strategy A"], comp["Strategy B"]
                st.markdown(
                    f'<div class="card"><h4>🧩 Chunking Strategy Comparison</h4>'
                    f'<div style="display:flex;gap:14px;">'
                    f'<div><span class="strategy-name">Strategy A</span><br>'
                    f'<span class="strategy-pct">{a["top_k_accuracy"]*100:.0f}%</span><br>'
                    f'<span class="strategy-label">Top-k Accuracy</span></div>'
                    f'<div><span class="strategy-name" style="color:#15803d;">Strategy B</span><br>'
                    f'<span class="strategy-pct">{b["top_k_accuracy"]*100:.0f}%</span><br>'
                    f'<span class="strategy-label">Top-k Accuracy</span></div>'
                    f'</div>'
                    f'<div class="winner-box">{comp["winner"]} performs better based on retrieval accuracy.</div>'
                    f'</div>', unsafe_allow_html=True,
                )

# ---------------------------------------------------------------------------
# PAGE: Upload & Index
# ---------------------------------------------------------------------------
elif st.session_state.active_page == "Upload & Index":
    render_page_header("Upload & Index Your Document", "Upload a PDF or DOCX file and we'll process it to build a searchable knowledge index.")

    if st.session_state.doc_meta:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        render_doc_card()
        st.markdown('</div>', unsafe_allow_html=True)

    col_main, col_side = st.columns([2.3, 1])

    with col_main:
        uploaded = st.file_uploader("PDF or DOCX", type=["pdf", "docx"], label_visibility="collapsed")
        st.caption("Supported formats: PDF, DOCX")

        st.markdown("#### Indexing Configuration")
        strategy_choice = st.selectbox(
            "Chunking Strategy",
            list(STRATEGIES.keys()),
            format_func=lambda s: f'{s} — {STRATEGIES[s]["splitter_name"]}',
        )
        st.caption(STRATEGIES[strategy_choice]["description"])

        c1, c2 = st.columns(2)
        with c1:
            chunk_size = st.number_input("Chunk Size", min_value=100, max_value=4000, value=1000, step=100,
                                          help="Number of characters per chunk")
        with c2:
            max_overlap = max(0, chunk_size // 2)
            default_overlap = min(STRATEGIES[strategy_choice]["default_overlap"], max_overlap)
            chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=max_overlap,
                                             value=default_overlap, step=50,
                                             help="Number of overlapping characters (must be less than chunk size)")

        with st.expander("Advanced Settings (Embeddings, Metadata, Filters)"):
            st.selectbox("Embeddings model", ["sentence-transformers/all-MiniLM-L6-v2 (local, free)"], disabled=True)
            st.checkbox("Persist index to disk", value=True, disabled=True)

        build_clicked = st.button("🗂️ Start Indexing", type="primary", disabled=uploaded is None, use_container_width=False)
        st.caption("This may take a few moments.")

        selected_file = escape(uploaded.name) if uploaded is not None else "Waiting for upload"
        overlap_pct = 0 if chunk_size == 0 else round((chunk_overlap / chunk_size) * 100)
        st.markdown(
            f'<div class="workspace-panel">'
            f'<div class="workspace-kicker">Indexing Workspace</div>'
            f'<div class="workspace-title">Prepared for clean document processing</div>'
            f'<div class="workspace-copy">The current setup is ready to extract text, split it into searchable chunks, and build the local vector index.</div>'
            f'<div class="mini-stat-grid">'
            f'<div class="mini-stat"><span>Selected file</span><strong>{selected_file}</strong></div>'
            f'<div class="mini-stat"><span>Chunk size</span><strong>{chunk_size}</strong></div>'
            f'<div class="mini-stat"><span>Overlap</span><strong>{chunk_overlap} ({overlap_pct}%)</strong></div>'
            f'</div>'
            f'<div class="flow-grid">'
            f'<div class="flow-step"><b>1</b><span>Upload file</span></div>'
            f'<div class="flow-step"><b>2</b><span>Extract text</span></div>'
            f'<div class="flow-step"><b>3</b><span>Create chunks</span></div>'
            f'<div class="flow-step"><b>4</b><span>Build index</span></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if build_clicked and uploaded is not None:
            log = []
            vectordb = None
            persist_dir = None
            try:
                with st.spinner("Indexing your document..."):
                    previous_persist_dir = st.session_state.get("chroma_persist_dir")
                    if not previous_persist_dir and st.session_state.doc_meta:
                        previous_persist_dir = st.session_state.doc_meta.get("persist_dir")

                    release_vectorstore(st.session_state.get("vectordb"))
                    st.session_state.vectordb = None
                    st.session_state.chroma_persist_dir = None

                    cleanup_candidates = list(st.session_state.get("chroma_cleanup_pending", []))
                    if previous_persist_dir:
                        cleanup_candidates.append(previous_persist_dir)
                    st.session_state.chroma_cleanup_pending = cleanup_chroma_dirs(cleanup_candidates)
                    st.session_state.chroma_cleanup_pending.extend(cleanup_old_chroma_dirs())

                    suffix = os.path.splitext(uploaded.name)[1]
                    file_bytes = uploaded.read()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file_bytes)
                        tmp_path = tmp.name
                    log.append({"title": "File Uploaded", "detail": uploaded.name,
                                "time": datetime.datetime.now().strftime("%I:%M %p")})

                    docs = load_document(tmp_path)
                    n_pages = len({d.metadata.get("page") for d in docs}) if docs else 0
                    log.append({"title": "Text Extracted", "detail": f"{n_pages} pages extracted successfully",
                                "time": datetime.datetime.now().strftime("%I:%M %p")})

                    chunk_fn = STRATEGIES[strategy_choice]["fn"]
                    chunks = chunk_fn(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    log.append({"title": "Text Split into Chunks", "detail": f"{len(chunks)} chunks created",
                                "time": datetime.datetime.now().strftime("%I:%M %p")})

                    persist_dir = new_chroma_persist_dir()
                    vectordb = build_vectorstore(chunks, persist_dir)
                    now_str = datetime.datetime.now().strftime("%I:%M %p")
                    log.append({"title": "Embeddings Generated", "detail": f"{len(chunks)} embeddings created", "time": now_str})
                    log.append({"title": "Index Built", "detail": "Document is ready to query", "time": now_str})

                    size_mb = round(len(file_bytes) / (1024 * 1024), 2)
                    splitter_name = STRATEGIES[strategy_choice]["splitter_name"]

                    st.session_state.raw_docs = docs
                    st.session_state.vectordb = vectordb
                    st.session_state.chunks = chunks
                    st.session_state.doc_meta = {
                        "filename": uploaded.name, "size_mb": size_mb, "pages": n_pages,
                        "strategy_name": strategy_choice, "splitter_name": splitter_name,
                        "chunk_count": len(chunks), "file_type": suffix.replace(".", "").upper(),
                        "indexed_at": datetime.datetime.now().strftime("%d %b %Y, %I:%M %p"),
                        "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
                        "persist_dir": persist_dir,
                    }
                    st.session_state.history = []
                    st.session_state.comparison = None
                    st.session_state.indexing_log = log
                    st.session_state.chroma_persist_dir = persist_dir
                    st.session_state.chroma_cleanup_pending = cleanup_chroma_dirs(
                        st.session_state.get("chroma_cleanup_pending", []),
                        active_dir=persist_dir,
                    )
                    st.session_state.chroma_cleanup_pending.extend(cleanup_old_chroma_dirs(active_dir=persist_dir))
                    os.unlink(tmp_path)

                st.success(f"Indexed {len(chunks)} chunks from '{uploaded.name}'. Head to **Ask Document** to start asking questions.")
            except Exception as e:
                release_vectorstore(vectordb)
                if persist_dir:
                    st.session_state.chroma_cleanup_pending = cleanup_chroma_dirs(
                        list(st.session_state.get("chroma_cleanup_pending", [])) + [persist_dir]
                    )
                st.error(f"Indexing failed: {e}")

    with col_side:
        st.markdown('<div class="card"><h4>📋 Indexing Status</h4>', unsafe_allow_html=True)
        if st.session_state.indexing_log:
            for step in st.session_state.indexing_log:
                st.markdown(
                    f'<div class="timeline-item">'
                    f'<div class="timeline-dot">✓</div>'
                    f'<div style="flex:1;"><span class="timeline-title">{step["title"]}</span>'
                    f'<span class="timeline-time">{step["time"]}</span><br>'
                    f'<span class="timeline-sub">{step["detail"]}</span></div>'
                    f'</div>', unsafe_allow_html=True,
                )
        else:
            st.caption("No document indexed yet in this session.")
        st.markdown('</div>', unsafe_allow_html=True)

        meta = st.session_state.doc_meta
        if meta:
            st.markdown(
                f'<div class="card"><h4>📄 Document Overview</h4>'
                f'<div class="insight-row"><span>File Type</span><span>{meta["file_type"]}</span></div>'
                f'<div class="insight-row"><span>Pages</span><span>{meta["pages"]}</span></div>'
                f'<div class="insight-row"><span>Total Chunks</span><span>{meta["chunk_count"]}</span></div>'
                f'<div class="insight-row"><span>Indexed At</span><span>{meta["indexed_at"]}</span></div>'
                f'<div class="insight-row"><span>Chunking Strategy</span>'
                f'<span class="badge badge-indigo">{meta["strategy_name"]}</span></div>'
                f'</div>', unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="card"><h4>💡 Tips for Better Results</h4>'
            '<ul class="tip-list">'
            '<li>Use a smaller chunk size for more granular answers.</li>'
            '<li>Higher overlap helps preserve context between chunks.</li>'
            '<li>You can compare strategies to find what works best!</li>'
            '</ul></div>', unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# PAGE: Compare Chunking
# ---------------------------------------------------------------------------
elif st.session_state.active_page == "Compare Chunking":
    render_page_header("Compare Chunking Strategies", "Run the same set of questions on different chunking strategies and compare their retrieval performance.")

    if not st.session_state.raw_docs:
        st.info("Upload and index a document first (Upload & Index page).")
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        render_doc_card()
        st.markdown('</div>', unsafe_allow_html=True)

        col_main, col_side = st.columns([2.3, 1])

        with col_main:
            st.markdown("#### Strategies Being Compared")
            cA, cB = st.columns(2)
            current = st.session_state.doc_meta["strategy_name"]
            with cA:
                tag = ' <span class="badge badge-indigo">Current</span>' if current == "Strategy A" else ""
                st.markdown(
                    f'<div class="strategy-box"><span class="strategy-name">Strategy A{tag}</span><br>'
                    f'<span class="strategy-sub">RecursiveCharacterTextSplitter</span></div>',
                    unsafe_allow_html=True,
                )
            with cB:
                tag = ' <span class="badge badge-indigo">Current</span>' if current == "Strategy B" else ""
                st.markdown(
                    f'<div class="strategy-box"><span class="strategy-name" style="color:#15803d;">Strategy B{tag}</span><br>'
                    f'<span class="strategy-sub">CharacterTextSplitter</span></div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            st.markdown(f"#### Test Questions ({len(st.session_state.test_questions)})")
            with st.expander("✏️ Edit Questions"):
                qtext = st.text_area(
                    "Questions JSON",
                    value=json.dumps(st.session_state.test_questions, indent=2),
                    height=220,
                    label_visibility="collapsed",
                )
                up_qfile = st.file_uploader("...or upload a questions JSON file", type=["json"], key="qfile_upload")
                if st.button("Save Questions"):
                    try:
                        new_qs = json.load(up_qfile) if up_qfile is not None else json.loads(qtext)
                        assert isinstance(new_qs, list) and all("question" in q and "expected_keywords" in q for q in new_qs)
                        st.session_state.test_questions = new_qs
                        st.success(f"Saved {len(new_qs)} questions.")
                    except Exception as e:
                        st.error(f"Couldn't parse questions: {e}")

            eval_k = st.slider("Top-k for evaluation", 1, 10, 5)
            run_clicked = st.button("▶️ Run Comparison", type="primary",
                                     disabled=not st.session_state.test_questions)

            current_strategy = escape(str(current))
            question_total = len(st.session_state.test_questions)
            current_chunks = escape(str(st.session_state.doc_meta.get("chunk_count", "-")))
            st.markdown(
                f'<div class="workspace-panel">'
                f'<div class="workspace-kicker">Comparison Workspace</div>'
                f'<div class="workspace-title">Ready to benchmark Strategy A and Strategy B</div>'
                f'<div class="workspace-copy">The comparison uses the same indexed document and the same question set, then reports accuracy, ranking quality, and context relevance side by side.</div>'
                f'<div class="mini-stat-grid">'
                f'<div class="mini-stat"><span>Current strategy</span><strong>{current_strategy}</strong></div>'
                f'<div class="mini-stat"><span>Questions</span><strong>{question_total}</strong></div>'
                f'<div class="mini-stat"><span>Indexed chunks</span><strong>{current_chunks}</strong></div>'
                f'</div>'
                f'<div class="flow-grid">'
                f'<div class="flow-step"><b>1</b><span>Split both ways</span></div>'
                f'<div class="flow-step"><b>2</b><span>Retrieve top-k</span></div>'
                f'<div class="flow-step"><b>3</b><span>Score context</span></div>'
                f'<div class="flow-step"><b>4</b><span>Pick winner</span></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if run_clicked:
                try:
                    with st.spinner("Chunking both ways and evaluating retrieval..."):
                        st.session_state.comparison = compare_strategies(
                            st.session_state.raw_docs, st.session_state.test_questions, k=eval_k,
                            chunk_size=st.session_state.doc_meta.get("chunk_size", 1000),
                        )
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

            comp = st.session_state.comparison
            if comp:
                st.markdown("#### Results Overview")
                a, b = comp["Strategy A"], comp["Strategy B"]
                rows = [("Strategy A", "RecursiveCharacterTextSplitter", a), ("Strategy B", "CharacterTextSplitter", b)]
                max_score = max(a["overall_score"], b["overall_score"], 1)

                table_html = (
                    '<table class="results-table"><tr>'
                    '<th>Strategy</th><th>Chunks</th><th>Top-k Accuracy</th>'
                    '<th>MRR</th><th>Avg Context Relevance</th><th>Overall Score</th><th></th></tr>'
                )
                for name, splitter, r in rows:
                    is_winner = comp["winner"] == name
                    trophy = '<span class="trophy">🏆</span>' if is_winner else ""
                    bar_pct = min(100, (r["overall_score"] / max_score) * 100)
                    table_html += (
                        f'<tr><td><b>{name}</b><br><span style="color:#8a8a99;font-size:11px;">{splitter}</span></td>'
                        f'<td>{r["num_chunks"]}</td>'
                        f'<td>{r["top_k_accuracy"]*100:.0f}%'
                        f'<div class="bar-bg"><div class="bar-fill" style="width:{r["top_k_accuracy"]*100:.0f}%;"></div></div></td>'
                        f'<td>{r["mrr"]:.2f}</td>'
                        f'<td>{r["avg_context_relevance"]:.2f}</td>'
                        f'<td><b>{r["overall_score"]:.1f}</b> / 100'
                        f'<div class="bar-bg"><div class="bar-fill" style="width:{bar_pct:.0f}%;"></div></div></td>'
                        f'<td>{trophy}</td></tr>'
                    )
                table_html += "</table>"
                st.markdown(table_html, unsafe_allow_html=True)
                st.caption("Overall Score = 50% Top-k Accuracy + 30% MRR + 20% Avg Context Relevance.")

                st.markdown(
                    f'<div class="winner-box">🏆 {comp["winner"]} performs better based on overall retrieval quality.</div>',
                    unsafe_allow_html=True,
                )

                df = pd.DataFrame([
                    {"strategy": name, "splitter": splitter, **r} for name, splitter, r in rows
                ])
                st.download_button(
                    "⬇️ Export Results (CSV)", data=df.to_csv(index=False),
                    file_name="chunking_comparison_results.csv", mime="text/csv",
                )

        with col_side:
            st.markdown(
                '<div class="card"><h4>ℹ️ About Comparison</h4>'
                '<p style="font-size:13px;color:#4b5563;">We run the same set of questions on each strategy '
                'and evaluate how well the retrieved chunks help answer them.</p>'
                '<ul class="tip-list" style="color:#4b5563;">'
                '<li><b>Top-k Accuracy</b>: % of questions where a relevant chunk is in the top-k results.</li>'
                '<li><b>MRR</b>: how early the correct answer appears in the results.</li>'
                '<li><b>Context Relevance</b>: embedding relevance score of retrieved context (0 to 1).</li>'
                '</ul></div>', unsafe_allow_html=True,
            )

            st.markdown(f'<div class="card"><h4>❓ Test Questions ({len(st.session_state.test_questions)})</h4>', unsafe_allow_html=True)
            for i, q in enumerate(st.session_state.test_questions[:3], start=1):
                st.markdown(f'<div class="source-row"><b>{i}.</b> {q["question"]}</div>', unsafe_allow_html=True)
            if len(st.session_state.test_questions) > 3:
                st.caption(f"+{len(st.session_state.test_questions) - 3} more questions")
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown(
                '<div class="card"><h4>💡 Tips for Better Comparison</h4>'
                '<ul class="tip-list">'
                '<li>Use diverse questions covering different topics.</li>'
                '<li>Try varying chunk sizes and overlaps.</li>'
                '<li>Smaller chunks capture details, larger chunks provide more context.</li>'
                '</ul></div>', unsafe_allow_html=True,
            )
