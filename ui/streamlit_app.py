"""
Streamlit UI for the Journal Guidelines AI Agent.
Run with:  streamlit run ui/streamlit_app.py
 
Default model: Ollama Cloud — gemma4:12b-cloud
Requires a free API key from: https://ollama.com/settings/keys
 
Changes from original:
  - _run_research() now passes "_crawl_results": {} in initial_state
    (required by async crawler node).
  - Removed max_depth / max_pages from initial_state (no longer used).
  - Installation instructions updated for crawl4ai instead of playwright.
  - Progress label updated for the async crawl4ai crawler.
  - All other UI (CSS, chat, history, settings) is identical.
"""
from __future__ import annotations
import os
import sys
import uuid
import json
import tempfile
from datetime import datetime
from pathlib import Path
 
import streamlit as st
from dotenv import load_dotenv
 
# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
 
# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Journal Guidelines AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ── Imports (after path setup) ────────────────────────────────────────────────
from app.graph.workflow import get_graph
from app.llm.router import (
    call_llm, PROVIDER_MODELS, PROVIDERS_NEEDING_KEY,
    DEFAULT_PROVIDER, DEFAULT_MODEL, OLLAMA_CLOUD_BASE_URL,
)
from app.memory.manager import get_memory_backend
from app.rag.chat import chat_with_agent
from app.export.pdf_generator import generate_pdf, report_json_to_pdf_data
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — ChatGPT-style dark/neutral theme, fully de-Streamlit-ified
# ─────────────────────────────────────────────────────────────────────────────
 
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
 
/* ── Root palette ── */
:root {
    --bg-main:      #0f0f11;
    --bg-sidebar:   #171719;
    --bg-card:      #1c1c1f;
    --bg-input:     #2a2a2e;
    --bg-hover:     #252528;
    --accent:       #7c5cfc;
    --accent-soft:  #9d80ff;
    --accent-glow:  rgba(124, 92, 252, 0.18);
    --success:      #22c55e;
    --warning:      #f59e0b;
    --error:        #ef4444;
    --info:         #3b82f6;
    --text-primary: #f0f0f3;
    --text-secondary:#a0a0ac;
    --text-muted:   #6b6b78;
    --border:       #2e2e35;
    --border-light: #38383f;
    --user-bubble:  #1e1b4b;
    --user-border:  #4338ca;
    --ai-bubble:    #1a1a1f;
    --ai-border:    #2e2e35;
    --radius-sm:    6px;
    --radius-md:    12px;
    --radius-lg:    18px;
    --radius-xl:    24px;
}
 
/* ── Global reset ── */
html, body, [data-testid="stApp"] {
    background: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
 
/* ── Hide only specific Streamlit chrome ── */
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"] { display: none !important; }
 
[data-testid="stHeader"] {
    background: transparent !important;
    height: 0px !important;
    min-height: 0px !important;
    overflow: visible !important;
    padding: 0 !important;
    border: none !important;
    box-shadow: none !important;
}
 
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 12px !important;
    left: 12px !important;
    z-index: 99999 !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    padding: 4px 8px !important;
    cursor: pointer !important;
}
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="collapsedControl"]:hover,
[data-testid="stSidebarCollapseButton"]:hover {
    background: var(--bg-hover) !important;
    border-color: var(--accent) !important;
    color: var(--accent-soft) !important;
}
 
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border) !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
 
/* ── Sidebar radio nav ── */
[data-testid="stSidebar"] .stRadio > label { display: none !important; }
[data-testid="stSidebar"] .stRadio > div {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}
[data-testid="stSidebar"] .stRadio label {
    display: flex !important;
    align-items: center !important;
    padding: 10px 14px !important;
    border-radius: var(--radius-sm) !important;
    cursor: pointer !important;
    color: var(--text-secondary) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    transition: all 0.15s !important;
    border: 1px solid transparent !important;
    background: transparent !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: var(--bg-hover) !important;
    color: var(--text-primary) !important;
}
[data-testid="stSidebar"] .stRadio label[data-checked="true"],
[data-testid="stSidebar"] .stRadio input:checked + label {
    background: var(--accent-glow) !important;
    color: var(--accent-soft) !important;
    border-color: var(--accent) !important;
}
[data-testid="stSidebar"] .stRadio input { display: none !important; }
 
/* ── Main content area ── */
.main .block-container {
    max-width: 900px !important;
    padding: 3.5rem 2rem 8rem !important;
    margin: 0 auto !important;
}
 
/* ── Section header banner ── */
.section-header {
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.section-header h1 {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 0.3rem;
    letter-spacing: -0.02em;
}
.section-header p {
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin: 0;
}
 
/* ── Cards ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.2rem 1.4rem;
    margin: 0.75rem 0;
    transition: border-color 0.2s;
}
.card:hover { border-color: var(--border-light); }
 
/* ── Input fields ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 0.9rem !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
    outline: none !important;
}
.stTextInput label, .stTextArea label,
.stSelectbox label, .stSlider label,
.stRadio > div > label:first-child {
    color: var(--text-secondary) !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-bottom: 0.3rem !important;
}
 
/* ── Buttons ── */
.stButton > button {
    background: var(--bg-input) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.1rem !important;
    transition: all 0.15s !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    background: var(--bg-hover) !important;
    border-color: var(--accent) !important;
    color: var(--accent-soft) !important;
}
.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #fff !important;
}
.stButton > button[kind="primary"]:hover {
    background: var(--accent-soft) !important;
    border-color: var(--accent-soft) !important;
    color: #fff !important;
}
 
/* ── Form submit buttons ── */
.stFormSubmitButton > button {
    background: var(--accent) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.15s !important;
}
.stFormSubmitButton > button:hover {
    background: var(--accent-soft) !important;
    box-shadow: 0 4px 16px var(--accent-glow) !important;
}
 
/* ── Selectbox ── */
.stSelectbox > div > div {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
 
/* ── Progress bar ── */
.stProgress > div > div > div {
    background: var(--accent) !important;
    border-radius: 4px !important;
}
.stProgress > div > div {
    background: var(--bg-input) !important;
    border-radius: 4px !important;
}
 
/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    color: var(--text-secondary) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 1.2rem !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.15s !important;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--text-primary) !important; }
.stTabs [aria-selected="true"] {
    color: var(--accent-soft) !important;
    border-bottom-color: var(--accent) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding: 1.2rem 0 !important;
    background: transparent !important;
}
 
/* ── Alerts / info boxes ── */
.stAlert {
    border-radius: var(--radius-sm) !important;
    border: 1px solid !important;
}
.stAlert[data-baseweb="notification"][kind="info"] {
    background: rgba(59, 130, 246, 0.08) !important;
    border-color: rgba(59, 130, 246, 0.3) !important;
    color: #93c5fd !important;
}
.stAlert[data-baseweb="notification"][kind="success"] {
    background: rgba(34, 197, 94, 0.08) !important;
    border-color: rgba(34, 197, 94, 0.3) !important;
    color: #86efac !important;
}
.stAlert[data-baseweb="notification"][kind="error"] {
    background: rgba(239, 68, 68, 0.08) !important;
    border-color: rgba(239, 68, 68, 0.3) !important;
    color: #fca5a5 !important;
}
.stAlert[data-baseweb="notification"][kind="warning"] {
    background: rgba(245, 158, 11, 0.08) !important;
    border-color: rgba(245, 158, 11, 0.3) !important;
    color: #fcd34d !important;
}
 
/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
.streamlit-expanderContent {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-sm) var(--radius-sm) !important;
}
 
/* ── Slider ── */
.stSlider [data-baseweb="slider"] > div > div:nth-child(3) {
    background: var(--accent) !important;
}
 
/* ── Divider ── */
hr { border-color: var(--border) !important; }
 
/* ── Markdown text ── */
.stMarkdown p, .stMarkdown li { color: var(--text-primary) !important; line-height: 1.7 !important; }
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { color: var(--text-primary) !important; }
.stMarkdown code {
    background: var(--bg-input) !important;
    color: var(--accent-soft) !important;
    padding: 0.15em 0.4em !important;
    border-radius: 3px !important;
    font-size: 0.88em !important;
}
.stMarkdown pre {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
.stMarkdown a { color: var(--accent-soft) !important; }
.stMarkdown a:hover { color: #fff !important; }
 
/* ── Caption ── */
.stCaption { color: var(--text-muted) !important; font-size: 0.8rem !important; }
 
/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--accent) !important; }
 
/* ── JSON viewer ── */
.stJson { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: var(--radius-sm) !important; }
 
/* ─────────────────────────────────────────────
   CHAT INTERFACE — ChatGPT style
───────────────────────────────────────────── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 0;
    padding-bottom: 1rem;
}
 
.chat-row-user {
    display: flex;
    justify-content: flex-end;
    align-items: flex-start;
    gap: 10px;
    margin: 0.6rem 0;
    animation: fadeSlideIn 0.25s ease;
}
 
.chat-row-ai {
    display: flex;
    justify-content: flex-start;
    align-items: flex-start;
    gap: 10px;
    margin: 0.6rem 0;
    animation: fadeSlideIn 0.25s ease;
}
 
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
 
.chat-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
    margin-top: 2px;
}
.chat-avatar-user {
    background: linear-gradient(135deg, #4338ca, #7c5cfc);
    color: #fff;
}
.chat-avatar-ai {
    background: linear-gradient(135deg, #1e3a5f, #0ea5e9);
    color: #fff;
}
 
.chat-bubble {
    max-width: 72%;
    padding: 0.75rem 1rem;
    border-radius: var(--radius-lg);
    font-size: 0.94rem;
    line-height: 1.65;
    color: var(--text-primary);
    word-break: break-word;
    position: relative;
}
 
.chat-bubble-user {
    background: var(--user-bubble);
    border: 1px solid var(--user-border);
    border-radius: var(--radius-lg) var(--radius-lg) var(--radius-sm) var(--radius-lg);
}
 
.chat-bubble-ai {
    background: var(--ai-bubble);
    border: 1px solid var(--ai-border);
    border-radius: var(--radius-lg) var(--radius-lg) var(--radius-lg) var(--radius-sm);
}
 
.msg-truncated {
    max-height: 4.8em;
    overflow: hidden;
    transition: max-height 0.3s ease;
}
.msg-expanded { max-height: none !important; }
.see-more-btn {
    background: none;
    border: none;
    color: var(--accent-soft);
    font-size: 0.82rem;
    cursor: pointer;
    padding: 2px 0 0;
    font-family: 'Inter', sans-serif;
    display: block;
    margin-top: 4px;
}
.see-more-btn:hover { text-decoration: underline; }
 
.source-ref {
    margin-top: 0.7rem;
    padding-top: 0.6rem;
    border-top: 1px solid var(--border);
    font-size: 0.78rem;
    color: var(--text-muted);
}
.source-ref a {
    color: var(--accent-soft) !important;
    text-decoration: none;
}
.source-ref a:hover { text-decoration: underline; }
 
/* ─────────────────────────────────────────────
   RESEARCH LOG
───────────────────────────────────────────── */
.log-container {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1rem;
    max-height: 280px;
    overflow-y: auto;
    font-family: 'Inter', monospace;
    font-size: 0.82rem;
    scroll-behavior: smooth;
}
.log-entry {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 5px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    color: var(--text-primary);
}
.log-entry:last-child { border-bottom: none; }
.log-icon { font-size: 1rem; flex-shrink: 0; width: 22px; }
.log-text { flex: 1; line-height: 1.5; }
.log-entry.success .log-text { color: #86efac; }
.log-entry.error   .log-text { color: #fca5a5; }
.log-entry.info    .log-text { color: var(--text-secondary); }
 
/* ─────────────────────────────────────────────
   REPORT
───────────────────────────────────────────── */
.report-wrapper {
    display: flex;
    flex-direction: column;
    gap: 1rem;
}
.report-section {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.2rem 1.4rem;
    transition: border-color 0.2s;
}
.report-section:hover { border-color: var(--border-light); }
.report-section-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 0.7rem;
    display: flex;
    align-items: center;
    gap: 6px;
}
.report-section-body {
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.75;
}
.report-section-body ul { padding-left: 1.3rem; margin: 0.4rem 0; }
.report-section-body li { margin-bottom: 0.3rem; color: var(--text-primary); }
.report-section-body strong { color: var(--text-primary); }
.report-section-body a { color: var(--accent-soft) !important; }
 
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0.75rem 0;
}
.chip {
    background: var(--bg-input);
    border: 1px solid var(--border-light);
    border-radius: 99px;
    padding: 5px 14px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
}
.chip:hover {
    background: var(--accent-glow);
    border-color: var(--accent);
    color: var(--accent-soft);
}
 
.history-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    transition: border-color 0.2s;
}
.history-card:hover { border-color: var(--accent); }
.history-card-title { font-size: 0.95rem; font-weight: 600; color: var(--text-primary); }
.history-card-meta { font-size: 0.79rem; color: var(--text-muted); margin-top: 3px; }
 
.url-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: 99px;
    padding: 3px 10px;
    font-size: 0.78rem;
    color: var(--text-muted);
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    margin-top: 6px;
}
 
.pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 99px;
    font-size: 0.78rem;
    font-weight: 500;
}
.pill-success { background: rgba(34,197,94,0.12); color: #86efac; border: 1px solid rgba(34,197,94,0.3); }
.pill-pending { background: rgba(245,158,11,0.12); color: #fcd34d; border: 1px solid rgba(245,158,11,0.3); }
 
.chat-input-area {
    position: sticky;
    bottom: 0;
    padding: 1rem 0 0.5rem;
    background: linear-gradient(to bottom, transparent 0%, var(--bg-main) 35%);
    z-index: 10;
}
 
.sidebar-logo {
    padding: 1.4rem 1.2rem 1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.5rem;
}
.sidebar-logo-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
}
.sidebar-logo-sub {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 2px;
}
.sidebar-model-badge {
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 6px 10px;
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin: 0.5rem 1.2rem;
}
 
/* ── Force sidebar always visible ── */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
 
[data-testid="stSidebar"] {
    transform: none !important;
    display: flex !important;
    visibility: visible !important;
    min-width: 260px !important;
    width: 260px !important;
    position: relative !important;
    left: 0 !important;
    flex-shrink: 0 !important;
}
</style>
 
<script>
function toggleMsg(id) {
    var el = document.getElementById('msg-' + id);
    var btn = document.getElementById('btn-' + id);
    if (!el || !btn) return;
    if (el.classList.contains('msg-truncated')) {
        el.classList.remove('msg-truncated');
        el.classList.add('msg-expanded');
        btn.textContent = '▲ See less';
    } else {
        el.classList.remove('msg-expanded');
        el.classList.add('msg-truncated');
        btn.textContent = '▼ See more';
    }
}
</script>
""", unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
 
def _init_session():
    defaults = {
        "model_config": {
            "provider":    DEFAULT_PROVIDER,
            "model":       DEFAULT_MODEL,
            "api_key":     os.getenv("OLLAMA_API_KEY", ""),
            "temperature": 0.1,
        },
        "memory_config": {
            "backend":     "sqlite",
            "sqlite_path": str(ROOT / "data" / "conversations.db"),
            "mongo_uri":   "",
            "mongo_db":    "journal_agent",
        },
        "current_conversation_id": None,
        "messages":           [],
        "final_report":       "",
        "final_report_json":  {},
        "chroma_collection":  "",
        "research_done":      False,
        "graph_log":          [],
        "start_url":          "",
        "active_tab":         "research",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
 
_init_session()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
 
def _get_memory():
    cfg = st.session_state.memory_config
    return get_memory_backend(
        backend=cfg["backend"],
        sqlite_path=cfg["sqlite_path"],
        mongo_uri=cfg.get("mongo_uri", ""),
        mongo_db=cfg.get("mongo_db", "journal_agent"),
    )
 
 
def _log_entry_html(entry: str) -> str:
    """Convert a log entry string into a styled HTML card."""
    e = entry.strip()
    if "✅" in e or "success" in e.lower() or "complete" in e.lower():
        icon, cls = "✅", "success"
    elif "❌" in e or "fail" in e.lower() or "error" in e.lower():
        icon, cls = "❌", "error"
    elif "[Crawler]" in e or "Crawling" in e:
        icon, cls = "🌐", "info"
    elif "[Planner]" in e:
        icon, cls = "📋", "info"
    elif "[LinkFilter]" in e or "links to queue" in e:
        icon, cls = "🔗", "info"
    elif "[Summarizer]" in e:
        icon, cls = "🤖", "info"
    elif "[QueueManager]" in e:
        icon, cls = "📊", "info"
    elif "[ReportGen]" in e:
        icon, cls = "📝", "info"
    elif "[Fusion]" in e:
        icon, cls = "🔀", "info"
    elif "[Validator]" in e:
        icon, cls = "✔️", "info"
    elif "[Processor]" in e:
        icon, cls = "🧹", "info"
    else:
        icon, cls = "⚙️", "info"
    import re
    clean = re.sub(r"^\[\w+\]\s*", "", e)
    return (
        f'<div class="log-entry {cls}">'
        f'<span class="log-icon">{icon}</span>'
        f'<span class="log-text">{clean}</span>'
        f'</div>'
    )
 
 
def _render_chat_message(msg: dict, index: int):
    """Render a single chat message in ChatGPT style."""
    role    = msg["role"]
    content = msg["content"]
    sources = msg.get("sources", [])
 
    if role == "user":
        char_limit = 200
        is_long    = len(content) > char_limit
        msg_id     = f"u{index}"
        truncate_cls = "msg-truncated" if is_long else ""
 
        toggle_html = ""
        if is_long:
            toggle_html = (
                f'<button class="see-more-btn" id="btn-{msg_id}" '
                f'onclick="toggleMsg(\'{msg_id}\')" type="button">▼ See more</button>'
            )
 
        st.markdown(
            f'<div class="chat-row-user">'
            f'  <div class="chat-bubble chat-bubble-user">'
            f'    <div id="msg-{msg_id}" class="{truncate_cls}">{content}</div>'
            f'    {toggle_html}'
            f'  </div>'
            f'  <div class="chat-avatar chat-avatar-user">👤</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        source_html = ""
        if sources:
            links = " · ".join(
                f'<a href="{s["url"]}" target="_blank">{s.get("title", s["url"])}</a>'
                for s in sources
            )
            source_html = f'<div class="source-ref">📎 Sources: {links}</div>'
 
        st.markdown(
            f'<div class="chat-row-ai">'
            f'  <div class="chat-avatar chat-avatar-ai">🤖</div>',
            unsafe_allow_html=True,
        )
        with st.container():
            st.markdown(content)
        if source_html:
            st.markdown(source_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
 
 
def _run_research(url: str, max_pages: int | None = None) -> None:
    """Run the full LangGraph pipeline and stream progress updates."""
    conv_id = str(uuid.uuid4())
    st.session_state.current_conversation_id = conv_id
    st.session_state.messages      = []
    st.session_state.research_done = False
    st.session_state.graph_log     = []
 
    mem_cfg = st.session_state.memory_config
 
    # ── KEY CHANGE: removed max_depth / max_pages, added _crawl_results ──────
    initial_state = {
        "start_url":      url,
        "user_query":     url,
        "model_config":   st.session_state.model_config,
        "memory_backend": mem_cfg["backend"],
        "sqlite_path":    mem_cfg.get("sqlite_path", str(ROOT / "data" / "conversations.db")),
        "mongo_uri":      mem_cfg.get("mongo_uri", ""),
        "mongo_db_name":  mem_cfg.get("mongo_db", "journal_agent"),
        "conversation_id": conv_id,
        "messages":        [],
        "status_log":      [],
        "error_log":       [],
        "max_corrections": 3,
        "correction_attempts": 0,
        "correction_needed":   False,
        "max_pages":           max_pages,   # None = crawl all relevant pages
        # Crawl state
        "url_queue":       [],
        "visited_urls":    [],
        "failed_urls":     [],
        "raw_pages":       {},
        "cleaned_pages":   {},
        "page_summaries":  {},
        "_crawl_results":  {},   # ← NEW: stores crawl4ai full result objects
    }
 
    graph = get_graph()
 
    st.markdown("### ⏳ Research in Progress")
    progress_bar = st.progress(0, text="Initialising agent…")
 
    log_placeholder = st.empty()
    log_html_lines  = []
 
    # ── Updated label for async crawler ──────────────────────────────────────
    node_labels = {
        "planner":          "📋 Planning crawl strategy…",
        "crawler":          "🌐 Fetching page with crawl4ai…",
        "link_filter":      "🔗 Filtering relevant links…",
        "page_processor":   "🧹 Checking page relevance…",
        "summarizer":       "🤖 Extracting guideline details (2-pass)…",
        "queue_manager":    "📊 Checking crawl queue…",
        "fusion":           "🔀 Merging all summaries…",
        "validator":        "✅ Validating completeness…",
        "correction":       "🔄 Applying corrections…",
        "report_generator": "📝 Generating final report…",
        "vectorstore":      "💾 Building search index…",
        "memory_save":      "💿 Saving conversation…",
    }
 
    step_num    = 0
    final_state = {}
 
    try:
        for event in graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_state in event.items():
                step_num += 1
                label    = node_labels.get(node_name, f"⚙️ Running {node_name}…")
                # No fixed denominator — we don't know how many pages will be crawled
                # Show a pulsing bar capped at 95% until done
                progress = min(0.05 + step_num * 0.03, 0.95)
                progress_bar.progress(progress, text=label)
 
                new_logs = node_state.get("status_log", [])
                if new_logs:
                    for entry in new_logs:
                        if entry not in st.session_state.graph_log:
                            st.session_state.graph_log.append(entry)
                            log_html_lines.append(_log_entry_html(entry))
 
                    visible = log_html_lines[-14:]
                    log_placeholder.markdown(
                        '<div class="log-container">' + "".join(visible) + '</div>',
                        unsafe_allow_html=True,
                    )
                final_state.update(node_state)
 
    except Exception as e:
        st.error(f"❌ Agent error: {e}")
        return
 
    progress_bar.progress(1.0, text="✅ Research complete!")
 
    st.session_state.final_report      = final_state.get("final_report", "")
    st.session_state.final_report_json = final_state.get("final_report_json", {})
    st.session_state.chroma_collection = final_state.get("chroma_collection", "")
    st.session_state.start_url         = url
    st.session_state.research_done     = True
 
    if st.session_state.final_report:
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "✅ **Research complete!** I've analysed the journal's author guidelines. "
                "Switch to the **💬 Chat** tab to ask specific questions, "
                "or scroll down to read the full structured report."
            ),
            "sources": [{"url": url, "title": "Source journal page"}],
        })
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
 
def _sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">
            <div class="sidebar-logo-title">📚 Journal AI</div>
            <div class="sidebar-logo-sub">Author Guidelines Agent</div>
        </div>
        """, unsafe_allow_html=True)
 
        tab = st.radio(
            "Navigation",
            ["🔍 Research", "💬 Chat", "📚 History", "⚙️ Settings"],
            label_visibility="collapsed",
        )
 
        cfg = st.session_state.model_config
        st.markdown(
            f'<div class="sidebar-model-badge">🤖 {cfg["provider"]} · {cfg["model"]}</div>',
            unsafe_allow_html=True,
        )
 
        st.markdown("<div style='padding: 0 1.2rem;'>", unsafe_allow_html=True)
        if st.session_state.research_done:
            st.markdown('<span class="pill pill-success">✅ Research ready</span>', unsafe_allow_html=True)
            if st.session_state.start_url:
                domain = st.session_state.start_url[:55]
                st.markdown(f'<div class="url-badge">🔗 {domain}…</div>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill pill-pending">💡 Paste a journal URL to start</span>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
 
        st.markdown(
            "<div style='padding:1rem 1.2rem 0; color: var(--text-muted); font-size:0.75rem;'>"
            "Powered by LangGraph + crawl4ai</div>",
            unsafe_allow_html=True,
        )
 
    return tab
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Tab: Research
# ─────────────────────────────────────────────────────────────────────────────
 
def _research_tab():
    st.markdown("""
    <div class="section-header">
        <h1>🔍 Research Author Guidelines</h1>
        <p>Paste the URL of any journal's author guidelines page to extract a complete structured report.</p>
    </div>
    """, unsafe_allow_html=True)
 
    with st.form("research_form"):
        url = st.text_input(
            "Journal Author Guidelines URL",
            placeholder="https://www.sciencedirect.com/journal/european-journal-of-operational-research/about/guide-for-authors",
        )

        col_limit, col_num = st.columns([2, 2])
        with col_limit:
            crawl_all = st.checkbox(
                "Crawl all pages",
                value=False,
                help="When checked, the agent crawls every relevant page it finds. "
                     "Uncheck to set a maximum.",
            )
        with col_num:
            max_pages_input = st.number_input(
                "Max pages to crawl",
                min_value=1,
                max_value=500,
                value=10,
                step=1,
                disabled=crawl_all,
                help="Maximum number of pages the agent will visit before generating the report.",
            )

        col1, col2 = st.columns([3, 1])
        with col1:
            submitted = st.form_submit_button(
                "🚀 Start Research", type="primary", use_container_width=True
            )
        with col2:
            clear = st.form_submit_button("🗑️ Clear", use_container_width=True)
 
    if clear:
        st.session_state.final_report      = ""
        st.session_state.final_report_json = {}
        st.session_state.research_done     = False
        st.session_state.messages          = []
        st.session_state.graph_log         = []
        st.rerun()
 
    if submitted:
        if not url or not url.startswith("http"):
            st.error("Please enter a valid URL starting with http:// or https://")
            return
 
        cfg = st.session_state.model_config
        if cfg["provider"] in PROVIDERS_NEEDING_KEY and not cfg.get("api_key"):
            st.error(
                f"⚠️ **{cfg['provider']} API key not set.** "
                "Go to **⚙️ Settings**, enter your API key, and click Save."
            )
            return
 
        st.markdown("---")
        _run_research(url, max_pages=None if crawl_all else int(max_pages_input))
 
    if st.session_state.research_done and st.session_state.final_report:
        st.markdown("---")
        _display_results()
 
 
def _display_results():
    report      = st.session_state.final_report
    report_json = st.session_state.final_report_json
    source_url  = st.session_state.start_url
 
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:0.5rem;">
            <span style="font-size:1.1rem; font-weight:700; color:var(--text-primary);">
                📄 Author Guidelines Report
            </span>
            <a href="{source_url}" target="_blank"
               style="font-size:0.78rem; color:var(--accent-soft); text-decoration:none;
                      background:var(--bg-input); padding:3px 10px; border-radius:99px;
                      border:1px solid var(--border);">
                🔗 Source
            </a>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        if st.button("💾 Save", use_container_width=True):
            _save_current_conversation()
    with col3:
        if st.button("📥 PDF", use_container_width=True, type="primary"):
            _generate_and_download_pdf()
 
    view_tab1, view_tab2 = st.tabs(["📋 Structured Report", "🔍 Raw JSON"])
 
    with view_tab1:
        _render_report_as_cards(report, report_json, source_url)
 
    with view_tab2:
        if report_json:
            st.json(report_json)
        else:
            st.caption("No JSON data available.")
 
    if st.session_state.graph_log:
        with st.expander("🔧 Processing Log", expanded=False):
            log_html = "".join(_log_entry_html(e) for e in st.session_state.graph_log)
            st.markdown(
                f'<div class="log-container">{log_html}</div>',
                unsafe_allow_html=True,
            )
 
 
def _render_report_as_cards(report_md: str, report_json: dict, source_url: str):
    """Parse the markdown report into styled cards with source links."""
    import re
 
    sections_raw = re.split(r'^## ', report_md, flags=re.MULTILINE)
 
    intro = sections_raw[0].strip() if sections_raw else ""
    journal_title = ""
    if intro:
        for line in intro.splitlines():
            if line.startswith("# "):
                journal_title = line.lstrip("# ").strip()
                break
 
    if journal_title:
        st.markdown(
            f'<h2 style="font-size:1.4rem; font-weight:700; color:var(--text-primary); '
            f'margin:0 0 1rem;">{journal_title}</h2>',
            unsafe_allow_html=True,
        )
 
    cards_html = '<div class="report-wrapper">'
 
    section_icons = {
        "quick summary":    "⚡",
        "manuscript types": "📄",
        "word":             "📏",
        "format":           "🖋️",
        "reference":        "📚",
        "figure":           "🖼️",
        "ethic":            "⚖️",
        "submission":       "📤",
        "fee":              "💰",
        "apc":              "💰",
        "peer review":      "🔍",
        "open access":      "🔓",
        "supplement":       "📎",
        "cover letter":     "✉️",
        "checklist":        "✅",
        "rejection":        "⚠️",
    }
 
    def _get_icon(title: str) -> str:
        t = title.lower()
        for kw, icon in section_icons.items():
            if kw in t:
                return icon
        return "📌"
 
    def _md_to_html_basic(text: str) -> str:
        lines = text.splitlines()
        out   = []
        in_ul = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if in_ul:
                    out.append("</ul>")
                    in_ul = False
                continue
            if stripped.startswith("- ") or stripped.startswith("* "):
                if not in_ul:
                    out.append('<ul>')
                    in_ul = True
                item = stripped[2:]
                item = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', item)
                item = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2" target="_blank">\1</a>', item)
                out.append(f'<li>{item}</li>')
            else:
                if in_ul:
                    out.append("</ul>")
                    in_ul = False
                p = stripped
                p = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', p)
                p = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2" target="_blank">\1</a>', p)
                out.append(f'<p style="margin:0.3rem 0;">{p}</p>')
        if in_ul:
            out.append("</ul>")
        return "\n".join(out)
 
    for sec in sections_raw[1:]:
        lines = sec.splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body  = "\n".join(lines[1:]).strip()
 
        if not body or body == "Not specified in available guidelines.":
            body_html = '<span style="color:var(--text-muted); font-style:italic;">Not specified in available guidelines.</span>'
        else:
            body_html = _md_to_html_basic(body)
 
        source_note = (
            f'<div class="source-ref" style="margin-top:0.6rem; padding-top:0.5rem; '
            f'border-top:1px solid var(--border); font-size:0.76rem; color:var(--text-muted);">'
            f'Source: <a href="{source_url}" target="_blank">{source_url}</a></div>'
        )
 
        icon = _get_icon(title)
        cards_html += (
            f'<div class="report-section">'
            f'<div class="report-section-title">{icon} {title}</div>'
            f'<div class="report-section-body">{body_html}</div>'
            f'{source_note}'
            f'</div>'
        )
 
    cards_html += '</div>'
    st.markdown(cards_html, unsafe_allow_html=True)
 
 
def _save_current_conversation():
    try:
        mem     = _get_memory()
        conv_id = st.session_state.current_conversation_id or str(uuid.uuid4())
        rj      = st.session_state.final_report_json
        title   = rj.get("title", st.session_state.start_url or "Research")
        mem.save_conversation({
            "conversation_id": conv_id,
            "start_url":       st.session_state.start_url,
            "title":           title,
            "final_report":    st.session_state.final_report,
            "messages":        st.session_state.messages,
            "metadata":        {"collection": st.session_state.chroma_collection},
        })
        st.success(f"✅ Saved: {title}")
    except Exception as e:
        st.error(f"❌ Save failed: {e}")
 
 
def _generate_and_download_pdf():
    try:
        report_json = st.session_state.final_report_json
        if not report_json:
            st.warning("No structured report data. Please run research first.")
            return
        pdf_data = report_json_to_pdf_data(report_json, st.session_state.start_url)
        tmp_dir  = tempfile.mkdtemp()
        pdf_path = os.path.join(tmp_dir, "author_guidelines.pdf")
        generate_pdf(pdf_data, pdf_path)
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        filename = (
            report_json.get("title", "author_guidelines")
            .replace(" ", "_").replace("—", "-").lower()[:50]
        ) + ".pdf"
        st.download_button(
            label="⬇️ Download PDF",
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            key=f"dl_{uuid.uuid4().hex[:6]}",
        )
        st.success("PDF ready! Click the download button above.")
    except Exception as e:
        st.error(f"❌ PDF generation failed: {e}")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Tab: Chat — ChatGPT style
# ─────────────────────────────────────────────────────────────────────────────
 
def _chat_tab():
    st.markdown("""
    <div class="section-header">
        <h1>💬 Ask About the Guidelines</h1>
        <p>Ask any specific question about the journal's author requirements.</p>
    </div>
    """, unsafe_allow_html=True)
 
    if not st.session_state.research_done:
        st.markdown("""
        <div class="card" style="text-align:center; padding:2.5rem;">
            <div style="font-size:2.5rem; margin-bottom:0.8rem;">🔍</div>
            <div style="font-size:1rem; font-weight:600; color:var(--text-primary); margin-bottom:0.4rem;">
                No research loaded yet
            </div>
            <div style="font-size:0.88rem; color:var(--text-secondary);">
                Run a research task on the <strong>🔍 Research</strong> tab first,
                then come back here to ask questions.
            </div>
        </div>
        """, unsafe_allow_html=True)
        return
 
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for i, msg in enumerate(st.session_state.messages):
        _render_chat_message(msg, i)
    st.markdown('</div>', unsafe_allow_html=True)
 
    quick_qs = [
        "What is the word limit?",
        "What reference style is required?",
        "What are the APC fees?",
        "What figure format and DPI is required?",
        "What are the ethics requirements?",
        "How do I submit my manuscript?",
        "Is open access available?",
        "What is the cover letter format?",
    ]
 
    st.markdown('<div class="chip-row">', unsafe_allow_html=True)
    cols = st.columns(4)
    for i, q in enumerate(quick_qs):
        with cols[i % 4]:
            if st.button(q, key=f"chip_{i}", use_container_width=True):
                _process_chat_message(q)
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
 
    st.markdown('<div class="chat-input-area">', unsafe_allow_html=True)
    with st.form("chat_form", clear_on_submit=True):
        col_inp, col_btn = st.columns([5, 1])
        with col_inp:
            user_input = st.text_input(
                "message",
                placeholder="Ask anything about the author guidelines…",
                label_visibility="collapsed",
            )
        with col_btn:
            send = st.form_submit_button("Send", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
 
    if send and user_input.strip():
        _process_chat_message(user_input.strip())
        st.rerun()
 
 
def _process_chat_message(question: str):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Thinking…"):
        response = chat_with_agent(
            question=question,
            conversation_history=st.session_state.messages[:-1],
            model_config=st.session_state.model_config,
            collection_name=st.session_state.chroma_collection or "journal_guidelines",
            final_report=st.session_state.final_report,
        )
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": [{"url": st.session_state.start_url, "title": "Source guideline page"}]
        if st.session_state.start_url else [],
    })
    conv_id = st.session_state.current_conversation_id
    if conv_id:
        try:
            mem = _get_memory()
            mem.add_message(conv_id, "user", question)
            mem.add_message(conv_id, "assistant", response)
        except Exception:
            pass
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Tab: History
# ─────────────────────────────────────────────────────────────────────────────
 
def _history_tab():
    st.markdown("""
    <div class="section-header">
        <h1>📚 Conversation History</h1>
        <p>Browse and reload your past research sessions.</p>
    </div>
    """, unsafe_allow_html=True)
 
    try:
        mem           = _get_memory()
        conversations = mem.list_conversations()
    except Exception as e:
        st.error(f"Could not load history: {e}")
        return
 
    if not conversations:
        st.markdown("""
        <div class="card" style="text-align:center; padding:2.5rem;">
            <div style="font-size:2rem; margin-bottom:0.6rem;">🗂️</div>
            <div style="color:var(--text-secondary); font-size:0.9rem;">
                No saved conversations yet.<br>
                Run a research task and click <strong>💾 Save</strong> to save it here.
            </div>
        </div>
        """, unsafe_allow_html=True)
        return
 
    st.markdown(
        f'<p style="color:var(--text-muted); font-size:0.82rem; margin-bottom:1rem;">'
        f'{len(conversations)} saved sessions</p>',
        unsafe_allow_html=True,
    )
 
    for conv in conversations:
        col1, col2, col3 = st.columns([4, 1, 1])
        with col1:
            st.markdown(f"""
            <div class="history-card">
                <div class="history-card-title">{conv.get('title', 'Untitled')}</div>
                <div class="history-card-meta">
                    🔗 {conv.get('start_url', '')[:60]}…<br>
                    🕐 {conv.get('updated_at', '')[:19]}
                </div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            if st.button("📂 Load", key=f"load_{conv['id']}", use_container_width=True):
                _load_conversation(conv["id"])
                st.rerun()
        with col3:
            if st.button("🗑️ Delete", key=f"del_{conv['id']}", use_container_width=True):
                try:
                    mem.delete_conversation(conv["id"])
                    st.success("Deleted.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete failed: {e}")
 
 
def _load_conversation(conv_id: str):
    try:
        mem  = _get_memory()
        conv = mem.load_conversation(conv_id)
        if not conv:
            st.error("Conversation not found.")
            return
        st.session_state.current_conversation_id = conv_id
        st.session_state.final_report            = conv.get("final_report", "")
        st.session_state.messages                = conv.get("messages", [])
        st.session_state.start_url               = conv.get("start_url", "")
        st.session_state.chroma_collection       = conv.get("metadata", {}).get("collection", "")
        st.session_state.research_done           = bool(conv.get("final_report"))
        st.success(f"✅ Loaded: {conv.get('title', conv_id)}")
    except Exception as e:
        st.error(f"Load failed: {e}")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Tab: Settings
# ─────────────────────────────────────────────────────────────────────────────
 
_PROVIDER_LABELS = {
    "ollama_cloud": "🟢 Ollama Cloud (default — free API key at ollama.com/settings/keys)",
    "ollama_local": "⚫ Ollama Local (no key needed — requires local Ollama installation)",
    "gemini":       "🔵 Google Gemini",
    "openai":       "⚪ OpenAI (GPT-4o, GPT-4o-mini)",
    "anthropic":    "🟠 Anthropic Claude",
    "groq":         "🟣 Groq (fast, free tier available)",
    "deepseek":     "🔴 DeepSeek",
}
 
 
def _settings_tab():
    st.markdown("""
    <div class="section-header">
        <h1>⚙️ Settings</h1>
        <p>Configure the AI model and conversation storage backend.</p>
    </div>
    """, unsafe_allow_html=True)
 
    # ── LLM Configuration ─────────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 🤖 Language Model")
    st.info(
        "**Default:** Ollama Cloud — `gemma4:12b-cloud`  \n"
        "Get a **free API key** at 👉 [ollama.com/settings/keys](https://ollama.com/settings/keys)"
    )
 
    provider_keys = list(_PROVIDER_LABELS.keys())
    cur_provider  = st.session_state.model_config.get("provider", DEFAULT_PROVIDER)
    provider_idx  = provider_keys.index(cur_provider) if cur_provider in provider_keys else 0
 
    selected_provider = st.selectbox(
        "Provider",
        options=provider_keys,
        format_func=lambda k: _PROVIDER_LABELS[k],
        index=provider_idx,
    )
 
    available_models = PROVIDER_MODELS.get(selected_provider, [])
    cur_model        = st.session_state.model_config.get("model") or (
        available_models[0] if available_models else ""
    )
 
    if cur_model in available_models:
        model_name = st.selectbox(
            "Model",
            options=available_models,
            index=available_models.index(cur_model),
        )
    else:
        model_name = st.text_input(
            "Model name",
            value=cur_model,
            help="Type a custom model name if it's not in the list.",
        )
 
    api_key  = ""
    base_url = ""
 
    if selected_provider == "ollama_cloud":
        api_key = st.text_input(
            "Ollama API Key",
            value=st.session_state.model_config.get("api_key", os.getenv("OLLAMA_API_KEY", "")),
            type="password",
            help="Get your free key at https://ollama.com/settings/keys",
        )
        st.caption("🔑 Free API key available — no credit card required.")
 
    elif selected_provider == "ollama_local":
        base_url = st.text_input(
            "Ollama Local Base URL",
            value=st.session_state.model_config.get("base_url", "http://localhost:11434"),
            help="Default is http://localhost:11434 — no API key needed.",
        )
        st.caption("ℹ️ Local Ollama requires no API key.")
 
    else:
        api_key = st.text_input(
            f"{selected_provider.title()} API Key",
            value=st.session_state.model_config.get("api_key", ""),
            type="password",
        )
        if selected_provider == "gemini":
            st.caption("Get a free key at [aistudio.google.com](https://aistudio.google.com/)")
        elif selected_provider == "groq":
            st.caption("Get a free key at [console.groq.com](https://console.groq.com/)")
 
    temperature = st.slider(
        "Temperature",
        0.0, 1.0,
        float(st.session_state.model_config.get("temperature", 0.1)),
        0.05,
    )
 
    if st.button("💾 Save Model Settings", type="primary"):
        if selected_provider in PROVIDERS_NEEDING_KEY and not api_key:
            st.error(f"⚠️ **{selected_provider} requires an API key.** Please enter it above.")
        else:
            cfg: dict = {
                "provider":    selected_provider,
                "model":       model_name,
                "api_key":     api_key,
                "temperature": temperature,
            }
            if base_url:
                cfg["base_url"] = base_url
 
            st.session_state.model_config = cfg
            st.success(f"✅ Model set to **{selected_provider} / {model_name}**")
 
            with st.spinner("Testing connection…"):
                try:
                    resp = call_llm("Reply with only the word OK.", cfg)
                    st.success(f"✅ Connection OK — model responded: {resp[:80]}")
                except Exception as e:
                    st.error(f"❌ Connection failed: {e}")
    st.markdown('</div>', unsafe_allow_html=True)
 
    st.markdown('<div class="card" style="margin-top:1rem;">', unsafe_allow_html=True)
    st.markdown("#### 💾 Conversation Storage")
 
    mem_backend = st.radio(
        "Storage Backend",
        options=["sqlite", "mongodb"],
        format_func=lambda x: (
            "📁 SQLite (local, no setup needed)"
            if x == "sqlite"
            else "☁️ MongoDB (remote — requires connection string)"
        ),
        index=0 if st.session_state.memory_config.get("backend", "sqlite") == "sqlite" else 1,
    )
 
    sqlite_path = st.text_input(
        "SQLite Database Path",
        value=st.session_state.memory_config.get(
            "sqlite_path", str(ROOT / "data" / "conversations.db")
        ),
        disabled=(mem_backend != "sqlite"),
    )
 
    mongo_uri = ""
    mongo_db  = "journal_agent"
    if mem_backend == "mongodb":
        mongo_uri = st.text_input(
            "MongoDB Connection String",
            value=st.session_state.memory_config.get("mongo_uri", ""),
            placeholder="mongodb://localhost:27017  OR  mongodb+srv://user:pass@cluster.mongodb.net",
            type="password",
        )
        mongo_db = st.text_input(
            "Database Name",
            value=st.session_state.memory_config.get("mongo_db", "journal_agent"),
        )
 
    if st.button("💾 Save Storage Settings", type="primary"):
        st.session_state.memory_config = {
            "backend":     mem_backend,
            "sqlite_path": sqlite_path,
            "mongo_uri":   mongo_uri,
            "mongo_db":    mongo_db,
        }
        try:
            mem = _get_memory()
            mem.list_conversations()
            st.success(f"✅ Storage configured ({mem_backend})")
        except Exception as e:
            st.error(f"❌ Storage connection failed: {e}")
    st.markdown('</div>', unsafe_allow_html=True)
 
    st.markdown('<div class="card" style="margin-top:1rem;">', unsafe_allow_html=True)
    st.markdown("#### ℹ️ Setup Guide")
    with st.expander("📦 Installation & Quick-Start"):
        st.markdown("""
**Step 1 — Install dependencies:**
```bash
pip install -r requirements.txt
crawl4ai-setup
```
 
**Step 2 — Get your free Ollama API key:**
- Go to [ollama.com/settings/keys](https://ollama.com/settings/keys)
- Create an account → generate a key
- Copy it into ⚙️ Settings → Ollama API Key → Save
 
**Step 3 — Run the app:**
```bash
streamlit run ui/streamlit_app.py
```
 
**Provider reference:**
 
| Provider | Free | Auth needed | How to get key |
|---|---|---|---|
| **Ollama Cloud** | ✅ Free tier | API key | [ollama.com/settings/keys](https://ollama.com/settings/keys) |
| Ollama Local | ✅ Free | ❌ None | Install from [ollama.com](https://ollama.com) |
| Google Gemini | ✅ Free tier | API key | [aistudio.google.com](https://aistudio.google.com/) |
| Groq | ✅ Free tier | API key | [console.groq.com](https://console.groq.com/) |
| OpenAI | ❌ Paid | API key | [platform.openai.com](https://platform.openai.com/) |
| Anthropic | ❌ Paid | API key | [console.anthropic.com](https://console.anthropic.com/) |
| DeepSeek | ✅ Cheap | API key | [platform.deepseek.com](https://platform.deepseek.com/) |
        """)
    st.markdown('</div>', unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
 
def main():
    tab = _sidebar()
    if tab == "🔍 Research":
        _research_tab()
    elif tab == "💬 Chat":
        _chat_tab()
    elif tab == "📚 History":
        _history_tab()
    elif tab == "⚙️ Settings":
        _settings_tab()
 
 
if __name__ == "__main__":
    main()