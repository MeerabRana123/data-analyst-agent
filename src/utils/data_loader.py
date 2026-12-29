"""
Dataset loading and validation utilities for Data Analyst Agent.

Uses Pandas to safely read uploaded CSV and Excel (.xlsx) files and returns
clear, beginner-friendly error messages when a file is invalid or unreadable.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}


def get_file_extension(filename: str) -> str:
    """Return the lowercased file extension (including the dot)."""
    return Path(filename).suffix.lower()


def load_dataset(uploaded_file: Any) -> pd.DataFrame:
    """
    Read a Streamlit UploadedFile (CSV or XLSX) into a Pandas DataFrame.

    Raises:
        ValueError: If the file type is unsupported, empty, corrupted, or
            cannot be parsed into a non-empty tabular dataset.
    """
    if uploaded_file is None:
        raise ValueError("No file was provided.")

    filename = getattr(uploaded_file, "name", "") or ""
    ext = get_file_extension(filename)

    if ext not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. "
            f"Please upload one of: {supported_list}."
        )

    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError(f"The file '{filename}' is empty.")

    if ext == ".csv":
        df = _read_csv_bytes(raw_bytes, filename)
    else:
        df = _read_excel_bytes(raw_bytes, filename)

    if df.empty and len(df.columns) == 0:
        raise ValueError(f"The file '{filename}' contains no columns or data.")

    return df


def _read_csv_bytes(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Attempt to read CSV bytes with UTF-8, falling back to Latin-1."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(BytesIO(raw_bytes), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            raise ValueError(f"The CSV file '{filename}' has no readable data.")
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Could not parse '{filename}' as a valid CSV file. Details: {exc}"
            )
        except Exception as exc:
            raise ValueError(f"Failed to read CSV file '{filename}': {exc}")

    raise ValueError(
        f"Could not decode text encoding for '{filename}'. Details: {last_error}"
    )


def _read_excel_bytes(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read an .xlsx Excel file into a Pandas DataFrame."""
    try:
        return pd.read_excel(BytesIO(raw_bytes), engine="openpyxl")
    except ImportError:
        raise ValueError(
            "Excel (.xlsx) support requires the 'openpyxl' package. "
            "Install it with: pip install openpyxl"
        )
    except ValueError as exc:
        raise ValueError(
            f"The file '{filename}' does not appear to be a valid Excel (.xlsx) file. "
            f"Details: {exc}"
        )
    except Exception as exc:
        raise ValueError(f"Failed to read Excel file '{filename}': {exc}")
