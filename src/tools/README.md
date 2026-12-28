# `src/tools` — Functional Agent Tools Module

## Planned Responsibilities
Expose well-documented, deterministic Python tools with validated inputs and structured outputs for the agent to call:

1. **Dataset Profiler Tool** — Summarizes shape, column data types, missing values, duplicates, cardinality, and descriptive statistics using Pandas and NumPy.
2. **Statistical Analysis Tool** — Runs targeted aggregations, group-by summaries, correlations, trend checks, and outlier detection.
3. **Visualization Tool** — Generates interactive Plotly figures (bar, line, scatter, histogram, box plot, correlation heatmap) from structured specifications.
4. **Knowledge Retrieval Tool** — Wraps `src/rag/` so the agent can look up analytics guidelines and domain context when forming insights.

Also planned: a lightweight **Tool Registry** describing each tool's name, description, and parameter schema for the LLM.

*Status: Not yet implemented (Phase 1 placeholder).*
