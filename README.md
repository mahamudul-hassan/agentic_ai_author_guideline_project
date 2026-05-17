# 📚 Journal Guidelines AI Agent

An AI-powered research agent that automatically crawls academic journal websites, extracts author guidelines, and delivers a structured, comprehensive report — complete with a built-in RAG chatbot for follow-up Q&A.

---

## ✨ What It Does

Researchers waste hours navigating journal websites just to answer basic questions: *What's the word limit? What citation style do they use? Is there an APC fee?* This agent handles all of that automatically.

Give it a journal URL. It crawls the site, filters relevant pages with LLM-powered relevance scoring, summarizes every page, fuses the knowledge into a unified report, validates it, and saves everything to a vector store so you can chat with the results.

---

## 🏗️ Architecture

The agent is built on **LangGraph** and runs as a stateful, cyclic graph with two internal loops:

```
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
```

### Node Descriptions

| Node | Role |
|---|---|
| **Planner** | Analyses the start URL, infers the journal name, and generates relevant crawl keywords |
| **Crawler** | Fetches pages using `crawl4ai` (async, JS-rendering capable, handles PDFs too) |
| **Link Filter** | Scores discovered links for relevance using the LLM; only keeps guideline-related URLs |
| **Page Processor** | Cleans raw HTML, runs an LLM relevance check, and drops off-topic pages |
| **Summarizer** | Produces a structured JSON summary of each individual page |
| **Queue Manager** | Decides whether to continue crawling or proceed to report generation |
| **Fusion** | Merges all page summaries into a single unified knowledge base |
| **Validator** | Reviews the fused content for completeness; triggers a correction loop if gaps are found |
| **Correction** | Determines whether to re-crawl missing sections or re-fuse existing content |
| **Report Generator** | Writes a detailed Markdown report combining paragraphs and bullet points for every section |
| **Vectorstore** | Embeds the final report into ChromaDB for RAG-powered chat |
| **Memory Save** | Persists the conversation and report to SQLite or MongoDB |

---

## 🔧 Tech Stack

- **Orchestration:** LangGraph, LangChain
- **Web Crawling:** crawl4ai (async, Playwright-based, JS rendering)
- **HTML Cleaning:** Trafilatura, BeautifulSoup4
- **LLM Providers:** Ollama Cloud (default), OpenAI, Anthropic, Google Gemini, Groq, DeepSeek, Local Ollama
- **Embeddings & Vector Store:** ChromaDB + sentence-transformers
- **Memory:** SQLite (default) or MongoDB
- **PDF Export:** ReportLab
- **PDF Parsing:** PyMuPDF, pdfplumber
- **UI:** Streamlit (dark theme, ChatGPT-style)
- **Config:** python-dotenv

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/author-guideline-app.git
cd author-guideline-app
```

### 2. Set Up a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

After installation, set up the crawl4ai browser:

```bash
crawl4ai-setup
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and fill in your keys. The only **required** key to get started is a free Ollama Cloud API key:

```env
# Get a free key at: https://ollama.com/settings/keys
OLLAMA_API_KEY="your_key_here"

# Optional: switch providers by filling these in
GOOGLE_API_KEY=
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GROQ_API_KEY=
DEEPSEEK_API_KEY=

# Storage paths (defaults work out of the box)
DATA_DIR=./data
CHROMA_DIR=./data/chroma
SQLITE_DB=./data/conversations.db
```

---

## ▶️ Running the App

### Streamlit UI (recommended)

```bash
streamlit run ui/streamlit_app.py
```

Open your browser at `http://localhost:8501`.

### CLI / Quick Test

```bash
python main.py
```

This runs the agent against Nature's author guidelines page as a test. Edit `main.py` to change the `start_url` or `model_config`.

---

## 🖥️ Using the UI

1. **Enter a journal URL** — paste the author guidelines URL of any academic journal.
2. **Click "Run Research"** — the agent crawls, summarizes, and generates the report.
3. **Read the report** — the structured Markdown report appears in the main panel.
4. **Chat with the report** — use the chat panel to ask follow-up questions; answers are grounded in the crawled content via RAG.
5. **Export** — download the report as a PDF.
6. **History** — previous research sessions are listed in the sidebar and can be reloaded.

---

## ⚙️ Supported LLM Providers

You can switch providers from the **Settings** panel in the UI or by editing `model_config` in code.

| Provider | Default Model | Key Required |
|---|---|---|
| Ollama Cloud | `gemma4:12b-cloud` | Yes (free) |
| Local Ollama | `llama3.2` | No |
| Google Gemini | `gemini-1.5-flash` | Yes |
| OpenAI | `gpt-4o-mini` | Yes |
| Anthropic | `claude-3-haiku-20240307` | Yes |
| Groq | `llama-3.1-70b-versatile` | Yes |
| DeepSeek | `deepseek-chat` | Yes |

---

## 📁 Project Structure

```
author-guideline-app/
├── main.py                    # CLI entry point
├── requirements.txt
├── .env.example
│
├── app/
│   ├── graph/
│   │   ├── state.py           # LangGraph AppState TypedDict
│   │   └── workflow.py        # Full agent graph definition
│   │
│   ├── nodes/                 # One file per graph node
│   │   ├── planner.py
│   │   ├── crawler.py
│   │   ├── link_filter.py
│   │   ├── page_processor.py
│   │   ├── summarizer.py
│   │   ├── queue_manager.py
│   │   ├── fusion.py
│   │   ├── validator.py
│   │   ├── correction.py
│   │   ├── report_generator.py
│   │   ├── vectorstore_node.py
│   │   └── memory_node.py
│   │
│   ├── llm/
│   │   └── router.py          # Multi-provider LLM router
│   │
│   ├── memory/
│   │   └── manager.py         # SQLite & MongoDB conversation storage
│   │
│   ├── rag/
│   │   ├── chat.py            # RAG-powered Q&A chat
│   │   └── vectorstore.py     # ChromaDB wrapper
│   │
│   ├── tools/
│   │   ├── async_browser.py   # crawl4ai async wrapper
│   │   ├── browser.py         # Sync browser utilities
│   │   ├── html_cleaner.py    # Trafilatura/BS4 cleaning
│   │   └── pdf_parser.py      # PDF text extraction
│   │
│   └── export/
│       └── pdf_generator.py   # ReportLab PDF export
│
├── ui/
│   └── streamlit_app.py       # Full Streamlit application
│
└── data/                      # Auto-created at runtime
    ├── chroma/                # Vector store collections
    └── conversations.db       # SQLite memory store
```

---

## 🔄 How the Crawl Loop Works

Unlike fixed-depth crawlers, this agent has **no hard page or depth limit**. Instead:

1. The **Planner** extracts the domain and generates relevance keywords.
2. Each page's links are scored by the **Link Filter** using the LLM — only links deemed relevant to author guidelines are added to the queue.
3. The **Page Processor** runs a second LLM relevance check on the full page content before spending tokens on summarisation.
4. The **Queue Manager** keeps crawling until the queue is empty.

This means the agent automatically discovers multi-page guideline sections, supplementary instruction PDFs, and ethics policy pages without any manual configuration.

---

## ✅ Validation & Self-Correction

After fusion, the **Validator** checks the merged content for common gaps (missing word limits, unclear ethics policy, etc.). If issues are found:

- **re_crawl** — sends the agent back to fetch missing URLs.
- **re_fuse** — triggers a re-fusion pass with updated context.

A maximum of **2 correction attempts** is enforced to prevent infinite loops.

---

## 💾 Memory & Persistence

Each research session gets a unique `conversation_id`. The agent stores:

- The full final report (Markdown + JSON)
- The complete conversation history (for RAG chat)
- Metadata (source URL, timestamp, model used)

**SQLite** is used by default (zero config). Switch to **MongoDB** by setting `MONGO_URI` in `.env` and selecting MongoDB in the Settings panel.

---

## 📤 PDF Export

After a report is generated, click **Export PDF** in the UI. The PDF is built with ReportLab and mirrors the Markdown structure: title, quick summary, and numbered sections with paragraphs and bullet points.

---

## 🛠️ Troubleshooting

**crawl4ai fails on JavaScript-heavy pages**
Run `crawl4ai-setup` again to ensure Playwright browsers are installed.

**LLM returns empty or malformed JSON**
All nodes have fallback defaults and re-try logic. Check `error_log` in the state for details.

**ChromaDB collection already exists error**
Each session uses a unique collection name. If you hit this, clear `./data/chroma/` and restart.

**Streamlit asyncio conflict**
The crawler node detects a running event loop (Streamlit's) and runs async crawls in a separate thread automatically.

---

## 📄 License

MIT License. See `LICENSE` for details.

---

## 🙏 Acknowledgements

Built with [LangGraph](https://github.com/langchain-ai/langgraph), [crawl4ai](https://github.com/unclecode/crawl4ai), [ChromaDB](https://www.trychroma.com/), and [Streamlit](https://streamlit.io/).
