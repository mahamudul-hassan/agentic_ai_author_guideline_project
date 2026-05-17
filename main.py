"""
Quick CLI test runner.
Run:  python main.py
"""
import os
import sys
from pathlib import Path
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv
load_dotenv()
 
from app.graph.workflow import build_graph
 
if __name__ == "__main__":
    graph = build_graph()
 
    initial_state = {
        "start_url":  "https://www.nature.com/nature/for-authors",
        "user_query": "Get author guidelines",
 
        "model_config": {
            "provider":    "ollama_cloud",
            "model":       "gemma4:12b-cloud",
            "api_key":     os.getenv("OLLAMA_API_KEY", ""),
            "temperature": 0.1,
        },
 
        "memory_backend": "sqlite",
        "sqlite_path":    "./data/conversations.db",
        "mongo_uri":      "",
        "mongo_db_name":  "journal_agent",
 
        "conversation_id": "",
        "messages":        [],
 
        "url_queue":       [],
        "visited_urls":    [],
        "failed_urls":     [],
        "raw_pages":       {},
        "cleaned_pages":   {},
        "page_summaries":  {},
        "_crawl_results":  {},
 
        "correction_attempts": 0,
        "max_corrections":     2,
        "correction_needed":   False,
 
        "status_log": [],
        "error_log":  [],
    }
 
    result = graph.invoke(initial_state)
    print(result.get("final_report", "No report generated."))