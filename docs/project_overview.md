# Project Overview — Data Analyst Agent

## 1. Introduction

Modern datasets hold valuable insights, but non-technical users often struggle to write Python scripts, run statistical tests, or build effective charts. **Data Analyst Agent** is a university Artificial Intelligence course project that bridges this gap using an **Agentic AI** approach.

Instead of acting as a single-shot chatbot, the system behaves like a junior data analyst: it inspects the uploaded dataset, plans an analysis workflow, invokes specialized Python tools, retrieves relevant domain/analytics knowledge through RAG, remembers previous interactions, and generates actionable insights and PDF reports.

---

## 2. Problem Statement

Users frequently need quick, reliable answers from tabular files (CSV/Excel), such as:
- *"What are the main trends and outliers in this sales dataset?"*
- *"Which factors are most correlated with customer churn?"*
- *"Summarize the data quality issues and recommend next steps."*

Traditional manual workflows require programming expertise, while plain LLM prompts without tool execution risk hallucinations and arithmetic errors. An agentic architecture solves this by pairing **LLM reasoning** with **deterministic Python data tools**.

---

## 3. Project Objectives

- Allow users to upload CSV and Excel datasets via an intuitive web interface.
- Understand natural-language analytical questions and decompose them into executable steps.
- Execute real calculations on the dataset using **Pandas** and **NumPy** (no fabricated numbers).
- Produce interactive, publication-quality **Plotly** charts.
- Retrieve relevant analytical best practices or domain context via **RAG**.
- Retain conversation context, dataset profiles, and past findings using **persistent memory**.
- Export a structured, readable **PDF report** summarizing findings, visuals, and recommendations.

---

## 4. Target Users

- **Students & Researchers** exploring survey, lab, or public datasets.
- **Business Analysts & Non-Technical Stakeholders** seeking rapid exploratory data analysis (EDA).
- **Course Instructors & Evaluators** reviewing agentic workflow design, tool use, RAG, and memory integration.

---

## 5. Project Scope

### In Scope
- Tabular data upload (`.csv`, `.xlsx`).
- Natural-language Q&A through a Streamlit chat interface.
- Automated dataset profiling (shape, data types, missing values, duplicates, summary stats).
- Multi-step agentic workflow with at least 3 functional tools (4 planned).
- Interactive Plotly visualizations.
- Local RAG knowledge base for analytics methodology and domain glossaries.
- Persistent session and analysis history stored locally in SQLite.
- On-demand PDF report generation containing text, tables, charts, and recommendations.

### Out of Scope (Initial Version)
- Real-time streaming databases or cloud data warehouse connectors.
- Multi-user authentication and role-based access control.
- Distributed big-data processing (e.g., Spark clusters).
- Production cloud deployment with paid GPU infrastructure.

---

## 6. Functional Requirements

| ID | Requirement | Description |
| --- | --- | --- |
| FR-01 | Dataset Upload | Users can upload CSV/XLSX files and preview basic metadata. |
| FR-02 | Natural-Language Querying | Users can submit analytical questions in plain English. |
| FR-03 | Multi-Step Agentic Reasoning | The agent plans steps, selects tools, observes results, and refines its answer. |
| FR-04 | Tool Execution (≥ 3 tools) | Supports data profiling, statistical analysis, visualization, and knowledge retrieval tools. |
| FR-05 | Visualization Generation | Produces interactive Plotly charts tailored to the user's question. |
| FR-06 | RAG Knowledge Retrieval | Retrieves relevant snippets from local reference documents to enrich explanations. |
| FR-07 | Persistent Memory | Saves and recalls past queries, insights, and session summaries across restarts. |
| FR-08 | PDF Report Export | Generates a downloadable PDF report summarizing the analysis session. |

---

## 7. Non-Functional Requirements

- **Modularity:** Clear separation between UI, agent orchestration, tools, RAG, memory, and reporting.
- **Beginner-Friendliness:** Readable Python code with docstrings and straightforward dependencies.
- **Security & Privacy:** No hardcoded API keys; secrets loaded via `.env` (excluded from Git).
- **Reliability:** Graceful handling of missing files, malformed datasets, or invalid LLM responses.
- **Reproducibility:** Pinned lower-bound dependencies in `requirements.txt` and sample data folder support.

---

## 8. Planned Module Responsibilities

| Module / Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit UI entry point: sidebar controls, dataset uploader, chat display, chart rendering, and report download button. |
| `src/agent/` | LLM client wrapper, prompt templates, planning logic, and multi-step tool-calling loop. |
| `src/tools/` | Self-contained, deterministic Python tools callable by the agent (Profiler, Analyzer, Visualizer, RAG Retriever). |
| `src/rag/` | Knowledge base ingestion, text chunking, embedding generation, vector store management, and similarity search. |
| `src/memory/` | SQLite-backed persistence for chat sessions, dataset metadata, past findings, and user preferences. |
| `src/reporting/` | Converts structured insights, summary tables, and exported Plotly chart images into a styled PDF report. |
| `src/utils/` | Shared helpers: environment configuration loading, safe CSV/Excel reading, input validation, and logging. |
| `data/` | Stores sample datasets (`sample/`) and RAG reference documents (`knowledge_base/`). |
| `storage/` | Holds runtime artifacts: vector index (`vector_store/`), SQLite DB (`memory/`), and generated PDFs (`reports/`). |
| `tests/` | Unit and integration tests verifying tools, memory, RAG retrieval, and PDF generation. |
