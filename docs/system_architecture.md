# System Architecture — Data Analyst Agent

## 1. High-Level Architecture

The system follows a clean, layered architecture designed for clarity, modularity, and academic explainability.

```mermaid
flowchart TD
    User["User (Web Browser)"] --> UI["Streamlit UI (app.py)"]
    UI --> Utils["Utilities (src/utils)"]
    UI --> Agent["Agent Orchestrator (src/agent)"]

    Agent <--> LLM["LLM API / Model (Configurable)"]
    Agent <--> Memory["Persistent Memory (src/memory / SQLite)"]
    Agent --> Tools["Tool Registry (src/tools)"]

    Tools --> Profiler["1. Dataset Profiler Tool"]
    Tools --> Analyzer["2. Statistical Analysis Tool"]
    Tools --> Visualizer["3. Visualization Tool (Plotly)"]
    Tools --> Retriever["4. Knowledge Retrieval Tool (src/rag)"]

    Retriever <--> VectorDB["Vector Store (ChromaDB)"]
    KB["data/knowledge_base/"] --> VectorDB

    Profiler --> DF["Loaded Dataset (Pandas / NumPy)"]
    Analyzer --> DF
    Visualizer --> DF

    Agent --> Reporter["PDF Report Generator (src/reporting)"]
    Reporter --> PDF["Generated PDF (storage/reports/)"]
    PDF --> UI
```

---

## 2. Multi-Step Agentic Workflow

When a user submits a question about an uploaded dataset, the agent executes a structured, multi-step loop rather than replying directly:

```mermaid
sequenceDiagram
    participant U as User (Streamlit UI)
    participant A as Agent Orchestrator
    participant M as Persistent Memory (SQLite)
    participant R as RAG Retriever (ChromaDB)
    participant T as Analysis / Viz Tools
    participant L as LLM
    participant P as PDF Reporter

    U->>A: Submit question + active dataset reference
    A->>M: Load recent session history & dataset summary
    A->>L: Create execution plan (step list + tools needed)
    L-->>A: Structured plan
    loop For each step in plan
        alt Needs domain/method context
            A->>R: Query knowledge base
            R-->>A: Relevant reference snippets
        else Needs data computation or chart
            A->>T: Invoke tool with validated arguments
            T-->>A: Structured result / Plotly figure
        end
        A->>L: Evaluate observation & decide next step
    end
    L-->>A: Final insights & recommendations
    A->>M: Persist Q&A turn, tool summaries, & insights
    A-->>U: Display answer, tables, and interactive charts
    opt User requests report export
        U->>P: Generate PDF report
        P-->>U: Downloadable PDF file
    end
```

### Core Workflow Stages
1. **Input & Context Loading:** Receive user question, verify dataset availability, and load relevant memory from SQLite.
2. **Planning:** The LLM determines what sub-tasks are needed (e.g., profile missing values → calculate correlations → plot top drivers → retrieve interpretation guide).
3. **Tool Execution:** The orchestrator executes the selected Python tools safely with validated arguments (via Pydantic schemas).
4. **Observation & Reflection:** Tool outputs are fed back to the LLM to check completeness and decide whether additional steps are needed.
5. **Synthesis:** The LLM produces a grounded answer containing key findings, limitations, and actionable recommendations.
6. **Persistence:** The interaction and summary artifacts are saved to persistent memory.

---

## 3. Planned Functional Tools (4 Core Tools)

The project requires at least 3 functional tools. Four focused tools are planned:

| # | Tool Name | Module | Responsibility |
| --- | --- | --- | --- |
| 1 | **Dataset Profiler Tool** | `src/tools/` | Computes row/column counts, data types, missing values, duplicates, cardinality, and basic descriptive statistics using Pandas/NumPy. |
| 2 | **Statistical Analysis Tool** | `src/tools/` | Runs targeted aggregations, group-by summaries, correlations, trend checks, and outlier detection (e.g., IQR / z-score) on specified columns. |
| 3 | **Visualization Tool** | `src/tools/` | Builds interactive Plotly figures (histogram, bar, line, scatter, box plot, correlation heatmap) from structured parameters. |
| 4 | **Knowledge Retrieval Tool (RAG)** | `src/tools/` & `src/rag/` | Queries the local vector store for analytics methodology notes, statistical definitions, or domain best practices. |

*(Optional future addition: a dedicated **Report Export Tool** wrapping `src/reporting/` so the agent can also trigger PDF generation directly.)*

---

## 4. RAG (Retrieval-Augmented Generation) Design

- **Source Documents:** Plain-text/Markdown/PDF reference files stored in `data/knowledge_base/` (e.g., data cleaning checklists, correlation vs. causation guides, visualization selection rules, domain glossaries).
- **Ingestion Pipeline:** Load documents → split into overlapping text chunks → generate embeddings → store in local **ChromaDB** under `storage/vector_store/`.
- **Retrieval:** On analytical queries, retrieve the top-`k` semantically similar chunks with source metadata so answers can cite where guidance came from.
- **Benefit:** Reduces generic or inaccurate advice and keeps recommendations grounded in curated course/domain material.

---

## 5. Persistent Memory Design

- **Storage Engine:** Local **SQLite** database (`storage/memory/agent_memory.db`) using Python's built-in `sqlite3`.
- **Planned Tables (Conceptual):**
  - `sessions`: Session ID, created timestamp, active dataset name, and short title.
  - `messages`: Session ID, role (`user` / `assistant`), content, timestamp, and optional tool trace metadata.
  - `dataset_profiles`: Cached JSON summary of uploaded dataset schemas to avoid redundant profiling.
  - `insights`: Saved key findings and recommendations linked to a session for quick reuse in PDF reports.
- **Benefit:** Preserves context across app restarts without requiring an external database server.

---

## 6. PDF Report Generation Design

- **Library:** **ReportLab** for programmatic layout (title page/header, executive summary, dataset overview table, key insights, recommendations, and appendix).
- **Chart Embedding:** Interactive Plotly charts are converted to static PNG images via **Kaleido** (stored temporarily in `storage/reports/`) and embedded into the PDF.
- **Trigger:** Users can click a "Generate PDF Report" button in Streamlit (or later invoke it via an agent tool).

---

## 7. Security & Configuration Considerations

- **No Hardcoded Secrets:** API keys and provider settings are loaded exclusively from environment variables via `.env` (template provided in `.env.example`).
- **Safe Data Execution:** Tools operate through explicit, validated function signatures rather than executing arbitrary LLM-generated shell commands.
- **Git Hygiene:** Runtime artifacts (`.db`, vector indexes, generated PDFs, uploaded files) and `.env` are excluded via `.gitignore`.
