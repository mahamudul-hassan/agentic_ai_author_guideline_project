import os
from pathlib import Path

BASE = Path(".")

def write_file(path, content=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")

# =========================
# ROOT FILES
# =========================

write_file(BASE / "requirements.txt", """
langchain
langgraph
openai
requests
beautifulsoup4
trafilatura
pymongo
sqlite-utils
reportlab
streamlit
chromadb
python-dotenv
""")

write_file(BASE / ".env.example", """
OPENAI_API_KEY=
MONGO_URI=
""")

write_file(BASE / "main.py", """
from app.graph.workflow import build_graph

if __name__ == "__main__":
    graph = build_graph()

    state = {
        "start_url": "https://example.com",
        "user_query": "Get author guidelines",
        "url_queue": [],
        "visited_urls": [],
        "page_summaries": {},
        "final_report": "",
        "iteration_count": 0,
        "max_iterations": 2
    }

    result = graph.invoke(state)
    print(result.get("final_report"))
""")

# =========================
# GRAPH
# =========================

write_file(BASE / "app/graph/state.py", """
from typing import TypedDict, List, Dict

class AppState(TypedDict):
    start_url: str
    user_query: str

    url_queue: List[str]
    visited_urls: List[str]

    page_summaries: Dict
    final_report: str

    iteration_count: int
    max_iterations: int
""")

write_file(BASE / "app/graph/workflow.py", """
from langgraph.graph import StateGraph
from app.graph.state import AppState

from app.nodes.planner import planner_node
from app.nodes.crawler import crawler_node
from app.nodes.link_filter import link_filter_node
from app.nodes.page_processor import page_processor_node
from app.nodes.summarizer import summarizer_node
from app.nodes.validator import validator_node
from app.nodes.fusion import fusion_node
from app.nodes.report_generator import report_node

def build_graph():
    graph = StateGraph(AppState)

    graph.add_node("planner", planner_node)
    graph.add_node("crawler", crawler_node)
    graph.add_node("filter", link_filter_node)
    graph.add_node("process", page_processor_node)
    graph.add_node("summarize", summarizer_node)
    graph.add_node("validate", validator_node)
    graph.add_node("fusion", fusion_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("planner")

    graph.add_edge("planner", "crawler")
    graph.add_edge("crawler", "filter")
    graph.add_edge("filter", "process")
    graph.add_edge("process", "summarize")
    graph.add_edge("summarize", "validate")

    graph.add_conditional_edges(
        "validate",
        lambda state: "retry" if not state.get("valid", True) else "ok",
        {
            "retry": "crawler",
            "ok": "fusion"
        }
    )

    graph.add_edge("fusion", "report")

    return graph.compile()
""")

# =========================
# NODES
# =========================

nodes = {
"planner.py": """
def planner_node(state):
    state["url_queue"] = [state["start_url"]]
    return state
""",

"crawler.py": """
import requests

def crawler_node(state):
    url = state["url_queue"].pop(0)
    state["visited_urls"].append(url)

    try:
        html = requests.get(url, timeout=10).text
    except:
        html = ""

    state["current_html"] = html
    return state
""",

"link_filter.py": """
from bs4 import BeautifulSoup

def link_filter_node(state):
    soup = BeautifulSoup(state.get("current_html", ""), "html.parser")
    links = [a.get("href") for a in soup.find_all("a", href=True)]

    filtered = [l for l in links if l and "author" in l.lower()]
    state["url_queue"].extend(filtered[:3])
    return state
""",

"page_processor.py": """
import trafilatura

def page_processor_node(state):
    text = trafilatura.extract(state.get("current_html", ""))
    state["clean_text"] = text or ""
    return state
""",

"summarizer.py": """
def summarizer_node(state):
    text = state.get("clean_text", "")
    summary = text[:500]  # placeholder

    state["page_summaries"][len(state["page_summaries"])] = summary
    return state
""",

"validator.py": """
def validator_node(state):
    if len(state["page_summaries"]) < 2:
        state["valid"] = False
    else:
        state["valid"] = True
    return state
""",

"fusion.py": """
def fusion_node(state):
    combined = "\\n".join(state["page_summaries"].values())
    state["merged"] = combined
    return state
""",

"report_generator.py": """
def report_node(state):
    state["final_report"] = "FINAL REPORT\\n\\n" + state.get("merged", "")
    return state
""",

"rag_chat.py": """
def rag_chat_node(state):
    return state
"""
}

for name, content in nodes.items():
    write_file(BASE / f"app/nodes/{name}", content)

write_file(BASE / "app/nodes/__init__.py", "")

# =========================
# LLM ROUTER
# =========================

write_file(BASE / "app/llm/router.py", """
def call_llm(prompt):
    return "LLM response placeholder"
""")

write_file(BASE / "app/llm/__init__.py", "")

# =========================
# TOOLS
# =========================

write_file(BASE / "app/tools/browser.py", """
def fetch_page(url):
    import requests
    return requests.get(url).text
""")

write_file(BASE / "app/tools/pdf_parser.py", """
def parse_pdf(path):
    return "PDF content"
""")

write_file(BASE / "app/tools/html_cleaner.py", """
def clean_html(html):
    return html
""")

write_file(BASE / "app/tools/__init__.py", "")

# =========================
# MEMORY
# =========================

write_file(BASE / "app/memory/manager.py", """
import sqlite3

def save_conversation(text):
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS conv (content TEXT)")
    c.execute("INSERT INTO conv VALUES (?)", (text,))
    conn.commit()
    conn.close()
""")

write_file(BASE / "app/memory/__init__.py", "")

# =========================
# RAG
# =========================

write_file(BASE / "app/rag/vectorstore.py", """
def store(text):
    pass
""")

write_file(BASE / "app/rag/__init__.py", "")

# =========================
# EXPORT
# =========================

write_file(BASE / "app/export/pdf_generator.py", """
from reportlab.platypus import SimpleDocTemplate, Paragraph

def generate_pdf(text, filename="output.pdf"):
    doc = SimpleDocTemplate(filename)
    elements = [Paragraph(text)]
    doc.build(elements)
""")

write_file(BASE / "app/export/__init__.py", "")

# =========================
# UI
# =========================

write_file(BASE / "ui/streamlit_app.py", """
import streamlit as st
from app.graph.workflow import build_graph

st.title("Journal Agent")

url = st.text_input("Enter Author Guideline URL")

if st.button("Run"):
    graph = build_graph()
    state = {
        "start_url": url,
        "user_query": "Extract guidelines",
        "url_queue": [],
        "visited_urls": [],
        "page_summaries": {},
        "final_report": "",
        "iteration_count": 0,
        "max_iterations": 2
    }

    result = graph.invoke(state)
    st.write(result.get("final_report"))
""")

# =========================
# INIT FILES
# =========================

write_file(BASE / "app/__init__.py", "")
write_file(BASE / "app/graph/__init__.py", "")

print("✅ Project structure created successfully!")