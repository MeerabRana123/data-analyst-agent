# Data Analyst Agent

An Agentic AI-powered Data Analysis Application built with Python and Streamlit. It allows users to upload structured datasets, explore data quality, perform statistical analysis, and ask questions about their data using natural language.

The application integrates Google Gemini with controlled analysis tools, persistent conversation memory, and Retrieval-Augmented Generation (RAG) to provide context-aware analytical assistance.

> **Project Status:** Core application features implemented through Phase 7. Automated PDF report generation is planned but not yet implemented.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Environment Configuration](#environment-configuration)
- [Running the Application](#running-the-application)
- [Running Tests](#running-tests)
- [Current Implementation Status](#current-implementation-status)
- [Security and Limitations](#security-and-limitations)
- [Future Improvements](#future-improvements)
- [Documentation](#documentation)

---

## Overview

Data Analyst Agent is designed to make dataset analysis accessible through a conversational interface.

Instead of manually writing analysis code, users can upload a CSV or Excel dataset and ask questions in natural language.

The application combines:

- Deterministic data analysis using **Pandas** and **NumPy**.
- LLM-powered interaction using **Google's Gemini API**.
- Controlled tool execution that allows the AI assistant to request approved analysis operations.
- Persistent memory using **SQLite** to store conversations and dataset profiles.
- Knowledge retrieval using **ChromaDB** and **Gemini embeddings**.

The AI assistant uses actual analysis-tool outputs when answering questions about uploaded datasets. It is not designed to execute arbitrary user-generated code.

---

## Features

### 1. Dataset Upload and Dashboard
- Upload CSV and Excel (`.xlsx`) files.
- Preview uploaded datasets.
- Display row and column counts.
- Identify numerical and categorical columns.
- Summarize missing values and duplicate rows.
- Display dataset completeness.

### 2. Data Analysis Engine
Provides deterministic analysis through Pandas and NumPy.

**Descriptive and Numerical Analysis**
- Descriptive statistics.
- Mean, median, and other numerical summaries.
- Numerical column insights.
- Potential outlier detection using the IQR method.
- Missing-value analysis.

**Categorical Analysis**
- Unique category counts.
- Most and least frequent categories.
- Frequency distributions.
- High-cardinality category handling.

**Correlation Analysis**
- Pearson correlation matrix.
- Correlation observations.
- Correlation heatmaps.
- Numerical scatter plots.

**Data Quality**
- Missing-value assessment.
- Duplicate-row detection.
- Potential outlier assessment.
- Column-level quality reports.
- Data type summaries.

**Visualization and Export**
- Interactive Plotly charts.
- CSV downloads for analysis results.

### 3. Gemini-Powered AI Assistant
- Natural-language questions about uploaded datasets.
- Google Gemini integration through the official `google-genai` SDK.
- Controlled function calling with approved analysis tools.
- Bounded conversation history and dataset context.
- Tool execution traces displayed in the interface.
- Dataset context synchronization to avoid stale conversation context.

### 4. Controlled Analysis Tools
The AI assistant can invoke approved, read-only tools for operations such as:

- Descriptive statistics.
- Numerical analysis.
- Categorical analysis.
- Correlation analysis.
- Missing-value inspection.
- Duplicate-row detection.
- IQR-based outlier analysis.
- Reference knowledge retrieval.

Tool execution is restricted through a predefined registry and execution limits.

### 5. Persistent Conversation Memory
- SQLite-based local database.
- Persistent conversation sessions.
- Saved user and assistant messages.
- Dataset profile storage.
- Recent conversation listing.
- Loading previous conversations.
- Starting new conversations.
- Read-only viewing of previous sessions.

### 6. Knowledge Base and RAG
The application supports a separate knowledge base for reference documents.

- Upload `.txt` and `.md` documents.
- Validate document format and size.
- Split documents into overlapping text chunks.
- Generate embeddings using Gemini.
- Store document embeddings in ChromaDB.
- Retrieve relevant reference information through a controlled AI tool.
- Detect unchanged documents and avoid unnecessary re-indexing.
- Re-index documents from the knowledge-base directory.
- Delete indexed documents.

The knowledge base is kept separate from uploaded analytical datasets.

### 7. Reports
The Reports page currently serves as a placeholder.

Automated PDF generation is planned for a future development phase. CSV exports are currently available from the Data Analysis page.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| Programming Language | Python 3.10+ |
| User Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Excel Support | OpenPyXL |
| Data Visualization | Plotly |
| LLM Integration | Google Gemini |
| Gemini SDK | `google-genai` |
| RAG Framework | Custom Python implementation |
| Vector Database | ChromaDB |
| Embeddings | Gemini Embedding API |
| Persistent Memory | SQLite |
| Environment Configuration | `python-dotenv` |
| Data Validation | Pydantic |
| Testing | Pytest |
| Planned PDF Generation | ReportLab |

---

## System Architecture

The application follows a modular architecture.

```text
                       USER
                         |
                         v
                STREAMLIT INTERFACE
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      DASHBOARD     DATA ANALYSIS   AI ASSISTANT
                                         |
                                         v
                                   GEMINI CLIENT
                                         |
                                         v
                                    TOOL REGISTRY
                                         |
                       +-----------------+-----------------+
                       |                 |                 |
                       v                 v                 v
                 ANALYSIS TOOLS     SQLITE MEMORY     RAG RETRIEVAL
                       |                                   |
                       v                                   v
                 PANDAS / NUMPY                     CHROMADB
                       |                                   |
                       |                            GEMINI EMBEDDINGS
                       |                                   |
                       +-----------------+-----------------+
                                         |
                                         v
                                    TOOL RESULTS
                                         |
                                         v
                                  GEMINI RESPONSE
                                         |
                                         v
                                        USER
```

### Main Application Modules

- `src/analysis/` — Statistical analysis, data quality, and visualization.
- `src/llm/` — Gemini client, prompts, context building, and conversational workflow.
- `src/tools/` — Approved AI-callable analysis and retrieval tools.
- `src/memory/` — SQLite database and persistent conversation storage.
- `src/rag/` — Document validation, chunking, embeddings, vector storage, and retrieval.
- `src/ui/` — Streamlit page rendering and interface styles.
- `src/utils/` — Dataset loading and inspection.

---

## Project Structure
## Project Structure

```text
data-analyst-agent/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── docs/
│   ├── project_overview.md
│   ├── system_architecture.md
│   └── development_roadmap.md
├── src/
│   ├── agent/                 # Reserved for future agent modules
│   ├── analysis/              # Statistical and data quality analysis
│   ├── llm/                   # Gemini integration and chat workflow
│   ├── memory/                # SQLite persistent memory
│   ├── rag/                   # Document retrieval and vector storage
│   ├── reporting/             # Reserved for future reporting modules
│   ├── tools/                 # Controlled AI-callable tools
│   ├── ui/                    # Streamlit interface
│   └── utils/                 # Data loading and inspection
├── tests/
│   ├── test_analysis.py
│   ├── test_llm.py
│   ├── test_memory.py
│   ├── test_rag.py
│   ├── test_session_management.py
│   └── test_tools.py
├── storage/                   # Runtime-generated storage
└── data/                      # Application data and knowledge base
```

The `agent/` and `reporting/` directories are currently placeholders reserved for future development. The implemented conversational workflow is handled through the LLM integration and controlled tool registry.


---

## Installation

### Prerequisites
- Python 3.10 or later.
- Git.
- A Google Gemini API key for AI Assistant and document embedding functionality.

### 1. Clone the repository
```powershell
git clone https://github.com/MeerabRana123/data-analyst-agent.git
cd data-analyst-agent
```

### 2. Create a virtual environment
Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy the example configuration:
```powershell
Copy-Item .env.example .env
```

Open `.env` and add your own Gemini API key.

---

## Environment Configuration

The application uses the following environment variables:

| Variable | Description |
| --- | --- |
| `GEMINI_API_KEY` | Google Gemini API key |
| `GEMINI_MODEL` | Gemini model used for conversational responses |
| `GEMINI_EMBEDDING_MODEL` | Model used for document embeddings |
| `DATA_DIR` | Application data directory |
| `STORAGE_DIR` | Persistent storage directory |
| `MEMORY_DB_PATH` | SQLite database location |
| `VECTOR_STORE_PATH` | ChromaDB storage location |
| `REPORTS_OUTPUT_DIR` | Reserved for report output |

Default model configuration:

```env
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Keep your actual API key inside `.env`. Never commit credentials to GitHub.

---

## Running the Application

Activate the virtual environment and execute:

```powershell
streamlit run app.py
```

Streamlit will start the local application and provide a URL, usually:

```text
http://localhost:8501
```

Upload a CSV or XLSX dataset from the sidebar to begin exploring the application.

---

## Running Tests

Run the complete test suite:

```powershell
python -m pytest -v
```

For shorter output:

```powershell
python -m pytest -q
```

The test suite includes:

- `test_analysis.py` — Data analysis functionality.
- `test_llm.py` — LLM integration.
- `test_memory.py` — Persistent memory.
- `test_rag.py` — Knowledge retrieval.
- `test_session_management.py` — Conversation session management.
- `test_tools.py` — Controlled tool execution.

---

## Current Implementation Status

| Phase | Component | Status |
| --- | --- | --- |
| Phase 1 | Project foundation and planning | Completed |
| Phase 2 | Streamlit dashboard | Completed |
| Phase 3 | Data analysis engine | Completed |
| Phase 4 | Gemini integration | Completed |
| Phase 5 | Controlled AI tool execution | Completed |
| Phase 6 | Persistent SQLite memory and session management | Completed |
| Phase 7 | RAG knowledge retrieval | Completed |
| Future | Automated PDF report generation | Planned |
| Future | Final end-to-end application testing | Pending |

---

## Security and Limitations

- Gemini API credentials must be stored in `.env`, not committed to version control.
- The AI assistant uses predefined tools instead of unrestricted code execution.
- Analysis tools operate on uploaded data without automatically modifying the original dataset.
- RAG documents are validated before indexing.
- Uploaded knowledge documents and retrieved content are treated as untrusted input, not executable instructions.
- SQLite and ChromaDB data are stored locally.
- Gemini-powered features require an active API configuration and internet connectivity.
- API usage may incur costs depending on the user's Google account and API plan.
- The application is an analytical assistant, not a substitute for independent verification of important business decisions.

---

## Future Improvements

- Automated PDF report generation.
- More comprehensive end-to-end testing.
- Additional analytical and visualization tools.
- Improved report customization.
- Broader document-format support for knowledge retrieval.
- Deployment and production-readiness improvements.

---

## Documentation

Additional project documentation:

- [Project Overview](docs/project_overview.md)
- [System Architecture](docs/system_architecture.md)
- [Development Roadmap](docs/development_roadmap.md)

---

## Academic Note

This project was developed as an academic exploration of Agentic AI, LLM integration, controlled tool execution, data analysis, persistent memory, and Retrieval-Augmented Generation.

The architecture emphasizes modular development, transparent tool execution, and practical AI-assisted data analysis.

Repository: [MeerabRana123/data-analyst-agent](https://github.com/MeerabRana123/data-analyst-agent)
