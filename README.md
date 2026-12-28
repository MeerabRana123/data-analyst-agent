# Data Analyst Agent

An **Agentic AI** university course project that enables users to upload structured datasets (CSV/Excel), ask questions in natural language, and receive automated data analysis, interactive visualizations, domain-grounded insights, actionable recommendations, and downloadable PDF reports.

> **Current Status:** Phase 1 — Project Foundation and Documentation  
> No application logic has been implemented and no packages have been installed yet.

---

## Project Objectives

1. Provide a simple **Streamlit** web interface for uploading datasets and chatting in natural language.
2. Orchestrate a **multi-step agentic workflow** powered by an LLM that plans tasks, calls tools, verifies outputs, and synthesizes recommendations.
3. Implement **at least 3 functional tools** (planned: 4 core tools) for dataset profiling, statistical analysis, Plotly visualization, and knowledge retrieval.
4. Ground explanations and recommendations using **Retrieval-Augmented Generation (RAG)** over curated analytics guides and domain notes.
5. Maintain **persistent memory** across sessions using a local SQLite database.
6. Export complete findings, charts, and recommendations as a formatted **PDF report**.

---

## Technology Stack

| Layer | Planned Technology |
| --- | --- |
| Language | Python 3.10+ |
| User Interface | Streamlit |
| Data Analysis | Pandas, NumPy, OpenPyXL |
| Visualizations | Plotly, Kaleido (for static PDF chart export) |
| LLM Reasoning | Provider-agnostic LLM client (e.g., OpenAI-compatible API, Gemini, or local Ollama) |
| RAG / Vector Store | ChromaDB + Sentence Transformers (or API embeddings) |
| Persistent Memory | SQLite (`sqlite3`, Python standard library) |
| PDF Reporting | ReportLab |
| Validation & Config | Pydantic, `python-dotenv` |
| Testing | pytest |

---

## Project Structure

```text
data-analyst-agent/
├── app.py                      # Streamlit UI entry point (placeholder)
├── requirements.txt            # Initial Python dependencies (not yet installed)
├── .env.example                # Template for environment variables (no real keys)
├── .gitignore                  # Git ignore rules for Python, secrets, and runtime data
├── README.md                   # This file
├── docs/
│   ├── project_overview.md     # Problem statement, scope, requirements, module overview
│   ├── system_architecture.md  # Architecture diagram, agent workflow, RAG, memory, PDF
│   └── development_roadmap.md  # Phased implementation plan and milestones
├── src/
│   ├── __init__.py
│   ├── agent/                  # Multi-step agent orchestrator & LLM reasoning
│   ├── tools/                  # Functional tools callable by the agent
│   ├── rag/                    # Document ingestion, embeddings, and retrieval
│   ├── memory/                 # Persistent SQLite conversation & analysis memory
│   ├── reporting/              # Automated PDF report builder
│   └── utils/                  # Shared helpers (config, file loading, validation)
├── data/
│   ├── sample/                 # Sample datasets for testing and demos
│   └── knowledge_base/         # Reference documents for RAG retrieval
├── storage/
│   ├── vector_store/           # Persisted vector index (runtime, git-ignored)
│   ├── memory/                 # Persisted SQLite database (runtime, git-ignored)
│   └── reports/                # Generated PDF reports (runtime, git-ignored)
└── tests/                      # Unit and integration tests (planned)
```

Each folder inside `src/` and `tests/` contains a `README.md` describing its planned responsibilities.

---

## Planned Setup (For Later Phases)

Do **not** run these commands during Phase 1 unless explicitly instructed:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
copy .env.example .env
# Edit .env and add your own LLM provider details and API key

# 4. Run the Streamlit app (once implemented)
streamlit run app.py
```

---

## Documentation

- [Project Overview](docs/project_overview.md) — Goals, scope, functional/non-functional requirements, and module summary.
- [System Architecture](docs/system_architecture.md) — High-level architecture, multi-step agent loop, tool design, RAG pipeline, persistent memory, and PDF reporting.
- [Development Roadmap](docs/development_roadmap.md) — Step-by-step phases from foundation (Phase 1) to final testing and demo.

---

## Academic Note

This repository is designed to be **beginner-friendly, modular, and easy to explain** during coursework evaluations and presentations. API keys and sensitive data must never be committed to version control.
