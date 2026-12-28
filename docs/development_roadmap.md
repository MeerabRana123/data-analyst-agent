# Development Roadmap — Data Analyst Agent

This roadmap breaks the university project into manageable, sequential phases. **Only Phase 1 is complete right now.**

---

## Phase Overview

```mermaid
flowchart LR
    P1["Phase 1: Foundation & Docs (DONE)"] --> P2["Phase 2: Core Utils & Data Tools"]
    P2 --> P3["Phase 3: RAG & Persistent Memory"]
    P3 --> P4["Phase 4: Multi-Step Agent Loop"]
    P4 --> P5["Phase 5: Streamlit UI & Reporting"]
    P5 --> P6["Phase 6: Testing, Polish & Demo"]
```

---

## Phase 1: Project Foundation & Documentation *(Current — Complete)*
- **Goal:** Establish a clean, modular folder structure and thorough planning documentation.
- **Deliverables:**
  - Folder hierarchy (`src/`, `docs/`, `data/`, `storage/`, `tests/`).
  - `README.md`, `requirements.txt`, `.env.example`, `.gitignore`, and placeholder `app.py`.
  - Documentation: `project_overview.md`, `system_architecture.md`, `development_roadmap.md`.
  - Module-level `README.md` guides in `src/` and `tests/`.
- **Constraints:** No functional code, no package installation, no API keys.

---

## Phase 2: Environment Setup, Utilities & Core Data Tools *(Next)*
- **Goal:** Build and verify the deterministic Python data layer before connecting an LLM.
- **Planned Tasks:**
  - Set up Python virtual environment and install dependencies from `requirements.txt`.
  - Implement config loader and safe CSV/XLSX loader in `src/utils/`.
  - Add at least 1–2 small sample datasets to `data/sample/`.
  - Implement Tool 1 (**Dataset Profiler Tool**), Tool 2 (**Statistical Analysis Tool**), and Tool 3 (**Visualization Tool** using Plotly) in `src/tools/`.
  - Write unit tests for each tool using `pytest`.
- **Exit Criteria:** Tools accurately profile, analyze, and visualize sample datasets in isolation.

---

## Phase 3: RAG Pipeline & Persistent Memory
- **Goal:** Add knowledge grounding and cross-session storage.
- **Planned Tasks:**
  - Add curated analytics reference documents to `data/knowledge_base/`.
  - Implement document chunking, embedding, ChromaDB indexing, and retrieval in `src/rag/`.
  - Wrap retrieval as Tool 4 (**Knowledge Retrieval Tool**) in `src/tools/`.
  - Implement SQLite schema initialization and CRUD helpers in `src/memory/`.
  - Verify persistence across restarts and retrieval relevance with unit tests.
- **Exit Criteria:** RAG returns relevant citations and SQLite persists sessions and insights cleanly.

---

## Phase 4: LLM Integration & Multi-Step Agent Orchestrator
- **Goal:** Connect the LLM to the tool registry, RAG, and memory in a multi-step reasoning loop.
- **Planned Tasks:**
  - Configure `.env` with chosen LLM provider credentials (never committed).
  - Implement provider-agnostic LLM client wrapper and structured prompt templates in `src/agent/`.
  - Build the plan → execute tool(s) → observe → synthesize workflow with safe step limits and error handling.
  - Persist conversation turns and summarized findings to `src/memory/`.
- **Exit Criteria:** End-to-end CLI/script test answers multi-step natural-language questions using real tools and citations.

---

## Phase 5: Streamlit UI & PDF Report Generation
- **Goal:** Deliver a polished, interactive web application and downloadable PDF reports.
- **Planned Tasks:**
  - Implement `src/reporting/` using ReportLab + Kaleido to embed tables, insights, recommendations, and Plotly chart images.
  - Build `app.py` with:
    - Sidebar for dataset upload, session history, and report export.
    - Dataset preview and quick profile summary tab.
    - Natural-language chat interface with expandable agent step traces.
    - Interactive Plotly chart rendering.
- **Exit Criteria:** Users can upload a dataset, run multi-step Q&A, view charts, reload past sessions, and download a PDF report.

---

## Phase 6: Testing, Documentation Finalization & Presentation
- **Goal:** Ensure reliability and prepare for course evaluation.
- **Planned Tasks:**
  - Run end-to-end tests with multiple datasets (including messy data with missing values).
  - Handle edge cases gracefully (empty uploads, invalid column names, API timeouts).
  - Update `README.md` with setup screenshots/usage examples and finalize evaluation notes.
  - Prepare demo script and presentation slides highlighting architecture, agentic loop, RAG, and memory.
- **Exit Criteria:** Stable, reproducible demo ready for submission and viva.
