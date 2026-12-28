# `src/reporting` — PDF Report Generation Module

## Planned Responsibilities
- Compile an analysis session into a clean, readable **PDF report** saved under `storage/reports/`.
- Use **ReportLab** to lay out:
  - Report header/title, timestamp, and dataset name.
  - Executive summary and key findings.
  - Dataset profile and summary statistic tables.
  - Embedded static chart images exported from Plotly via **Kaleido**.
  - Actionable recommendations and data limitations.
- Return the generated file path/bytes to the Streamlit UI for one-click download.

*Status: Not yet implemented (Phase 1 placeholder).*
