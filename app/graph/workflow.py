"""
LangGraph Workflow — defines the full agent graph with crawl loop
and correction loop.
 
Graph topology:
    START → planner → crawler → link_filter → page_processor
          → summarizer → queue_manager
                            ├─(more URLs)──► crawler          [CRAWL LOOP]
                            └─(queue empty)─► fusion
    fusion → validator
                 ├─(needs correction)──► correction
                 │                           ├─(re_crawl)──► crawler
                 │                           └─(re_fuse)───► fusion   [CORRECTION LOOP]
                 └─(valid / max attempts)──► report_generator
    report_generator → vectorstore → memory_save → END
 
Key changes vs original:
  - No max_pages / max_depth hard limits.
  - crawl4ai drives all page fetching (async, JS rendering).
  - page_processor runs an LLM relevance check; irrelevant pages are dropped.
  - link_filter uses LLM for borderline links.
  - _crawl_results carries full crawl4ai result objects between nodes.
"""
from __future__ import annotations
 
from langgraph.graph import StateGraph, END, START
 
from app.graph.state import AppState
from app.nodes.planner          import planner_node
from app.nodes.crawler          import crawler_node
from app.nodes.link_filter      import link_filter_node
from app.nodes.page_processor   import page_processor_node
from app.nodes.summarizer       import summarizer_node
from app.nodes.queue_manager    import queue_manager_node, should_continue_crawling
from app.nodes.fusion           import fusion_node
from app.nodes.validator        import validator_node, should_correct_or_generate
from app.nodes.correction       import correction_node, correction_route
from app.nodes.report_generator import report_generator_node
from app.nodes.vectorstore_node import vectorstore_node
from app.nodes.memory_node      import memory_save_node
 
 
def build_graph():
    """Compile and return the LangGraph agent graph."""
    g = StateGraph(AppState)
 
    # ── Register nodes ────────────────────────────────────────────────────────
    g.add_node("planner",          planner_node)
    g.add_node("crawler",          crawler_node)
    g.add_node("link_filter",      link_filter_node)
    g.add_node("page_processor",   page_processor_node)
    g.add_node("summarizer",       summarizer_node)
    g.add_node("queue_manager",    queue_manager_node)
    g.add_node("fusion",           fusion_node)
    g.add_node("validator",        validator_node)
    g.add_node("correction",       correction_node)
    g.add_node("report_generator", report_generator_node)
    g.add_node("vectorstore",      vectorstore_node)
    g.add_node("memory_save",      memory_save_node)
 
    # ── Linear edges (pipeline) ───────────────────────────────────────────────
    g.add_edge(START,            "planner")
    g.add_edge("planner",        "crawler")
    g.add_edge("crawler",        "link_filter")
    g.add_edge("link_filter",    "page_processor")
    g.add_edge("page_processor", "summarizer")
    g.add_edge("summarizer",     "queue_manager")
 
    # ── Crawl loop ────────────────────────────────────────────────────────────
    g.add_conditional_edges(
        "queue_manager",
        should_continue_crawling,
        {
            "crawl": "crawler",
            "fuse":  "fusion",
        },
    )
 
    # ── Post-fusion: validate ─────────────────────────────────────────────────
    g.add_edge("fusion", "validator")
 
    # ── Correction / generate decision ───────────────────────────────────────
    g.add_conditional_edges(
        "validator",
        should_correct_or_generate,
        {
            "correct":  "correction",
            "generate": "report_generator",
        },
    )
 
    # ── Correction loop ───────────────────────────────────────────────────────
    g.add_conditional_edges(
        "correction",
        correction_route,
        {
            "crawl": "crawler",
            "fuse":  "fusion",
        },
    )
 
    # ── Final pipeline ────────────────────────────────────────────────────────
    g.add_edge("report_generator", "vectorstore")
    g.add_edge("vectorstore",      "memory_save")
    g.add_edge("memory_save",      END)
 
    return g.compile()
 
 
# ── Singleton compiled graph ──────────────────────────────────────────────────
_compiled_graph = None
 
 
def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
 