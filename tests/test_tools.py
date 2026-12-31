"""
Unit tests for Phase 5 Controlled AI Tool Execution (`src/tools` + Gemini tool calling).

All Gemini API calls are mocked — no real API key or network quota is required.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.llm.chat import get_recent_history, send_user_message, sync_dataset_context
from src.llm.client import GeminiClient, LLMAPIError, LLMConfig
from src.tools import ToolRegistry, ToolSpec, get_default_tool_registry


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "revenue": [100.0, 120.0, 110.0, 130.0, 500.0, 100.0],
            "cost": [50.0, 60.0, 55.0, 65.0, 250.0, 50.0],
            "region": ["North", "South", "North", None, "East", "North"],
        }
    )


def _response_with_calls(calls: list[tuple[str, dict]]):
    """Build a fake Gemini response requesting one or more function calls."""
    fc_objs = [SimpleNamespace(name=name, args=args) for name, args in calls]
    return SimpleNamespace(function_calls=fc_objs, candidates=[], text=None)


def _response_with_text(text: str):
    """Build a fake Gemini final text response with no function calls."""
    return SimpleNamespace(function_calls=None, candidates=[], text=text)


def test_default_registry_contains_all_expected_tools():
    registry = get_default_tool_registry()
    names = set(registry.list_tool_names())
    expected = {
        "get_descriptive_statistics",
        "analyze_numerical_column",
        "analyze_categorical_column",
        "get_correlation_analysis",
        "get_missing_values_analysis",
        "get_duplicate_analysis",
        "detect_outliers",
        "find_rows_by_value",
    }
    assert expected == names
    assert len(registry.get_gemini_declarations()) == 8


def test_all_registered_tools_execute_and_do_not_modify_df():
    df = _sample_df()
    original = df.copy(deep=True)
    registry = get_default_tool_registry()

    assert registry.execute("get_descriptive_statistics", {}, df)["status"] == "ok"

    num_res = registry.execute("analyze_numerical_column", {"column": "revenue"}, df)
    assert num_res["status"] == "ok"
    assert num_res["result"]["column"] == "revenue"

    cat_res = registry.execute("analyze_categorical_column", {"column": "region", "top_n": 3}, df)
    assert cat_res["status"] == "ok"
    assert cat_res["result"]["most_frequent"]["category"] == "North"

    corr_res = registry.execute("get_correlation_analysis", {}, df)
    assert corr_res["status"] == "ok"
    assert len(corr_res["result"]["strong_positive"]) == 1

    miss_res = registry.execute("get_missing_values_analysis", {}, df)
    assert miss_res["status"] == "ok"
    assert miss_res["result"]["total_missing"] == 1

    dup_res = registry.execute("get_duplicate_analysis", {}, df)
    assert dup_res["status"] == "ok"
    assert dup_res["result"]["duplicate_rows"] == 1

    out_res = registry.execute("detect_outliers", {"column": "revenue"}, df)
    assert out_res["status"] == "ok"
    assert out_res["result"]["outlier_count"] == 1
    assert 500.0 in out_res["result"]["outlier_values"]

    pd.testing.assert_frame_equal(df, original)


def test_unknown_tool_is_rejected():
    df = _sample_df()
    registry = get_default_tool_registry()

    for bad_name in ("execute_python", "run_shell", "run_sql", "read_file"):
        result = registry.execute(bad_name, {"code": "print(1)"}, df)
        assert result["status"] == "error"
        assert "unknown" in result["error"].lower()


def test_argument_validation_and_invalid_columns():
    df = _sample_df()
    registry = get_default_tool_registry()

    # Missing required argument
    res_missing = registry.execute("detect_outliers", {}, df)
    assert res_missing["status"] == "error"
    assert "missing required" in res_missing["error"].lower()

    # Unexpected argument
    res_extra = registry.execute("get_duplicate_analysis", {"drop": True}, df)
    assert res_extra["status"] == "error"
    assert "unexpected argument" in res_extra["error"].lower()

    # Non-existent column
    res_bad_col = registry.execute("analyze_numerical_column", {"column": "nonexistent"}, df)
    assert res_bad_col["status"] == "error"
    assert "does not exist" in res_bad_col["error"].lower()

    # Non-numeric column passed to numerical tool
    res_wrong_type = registry.execute("detect_outliers", {"column": "region"}, df)
    assert res_wrong_type["status"] == "error"
    assert "not numerical" in res_wrong_type["error"].lower()

    # Invalid top_n (bool, out of range, string)
    for bad_top_n in (True, 0, 100, "5"):
        res_topn = registry.execute(
            "analyze_categorical_column",
            {"column": "region", "top_n": bad_top_n},
            df,
        )
        assert res_topn["status"] == "error"


def test_tool_execution_error_handled_safely():
    registry = ToolRegistry()

    def _boom(df: pd.DataFrame):
        raise RuntimeError("Unexpected calculation failure")

    registry.register(
        ToolSpec(
            name="broken_tool",
            description="Test tool that fails.",
            parameters={"type": "OBJECT", "properties": {}},
            func=_boom,
        )
    )

    res = registry.execute("broken_tool", {}, _sample_df())
    assert res["status"] == "error"
    assert "calculation failure" in res["error"].lower()


def test_gemini_tool_calling_selects_and_executes_multiple_tools():
    df = _sample_df()
    registry = get_default_tool_registry()
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        _response_with_calls(
            [
                ("get_missing_values_analysis", {}),
                ("detect_outliers", {"column": "revenue"}),
            ]
        ),
        _response_with_text("There is 1 missing value and 1 potential outlier (500.0) in revenue."),
    ]
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
    )

    result = client.generate_with_tools(
        system_prompt="sys",
        messages=[{"role": "user", "content": "Check missing values and outliers in revenue."}],
        tool_registry=registry,
        df=df,
        max_tool_calls=5,
    )

    assert "500.0" in result.text
    assert len(result.tool_calls) == 2
    assert result.tool_calls[0]["name"] == "get_missing_values_analysis"
    assert result.tool_calls[0]["status"] == "ok"
    assert result.tool_calls[1]["name"] == "detect_outliers"
    assert result.tool_calls[1]["status"] == "ok"


def test_gemini_tool_calling_enforces_max_tool_calls_limit():
    df = _sample_df()
    registry = get_default_tool_registry()
    mock_sdk = MagicMock()
    # Model keeps requesting tools forever — loop must stop at max_tool_calls=2
    mock_sdk.models.generate_content.side_effect = [
        _response_with_calls([("get_duplicate_analysis", {})]),
        _response_with_calls([("get_missing_values_analysis", {})]),
        _response_with_text("Summary after reaching tool limit."),
    ]
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
    )

    result = client.generate_with_tools(
        system_prompt="sys",
        messages=[{"role": "user", "content": "Run lots of checks"}],
        tool_registry=registry,
        df=df,
        max_tool_calls=2,
        max_rounds=5,
    )

    assert len(result.tool_calls) == 2
    assert "Summary after reaching tool limit." in result.text


def test_send_user_message_with_tools_and_dataset_switching():
    state: dict = {}
    registry = get_default_tool_registry()
    df1 = _sample_df()
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        _response_with_calls([("get_duplicate_analysis", {})]),
        _response_with_text("Found 1 duplicate row."),
    ]
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
    )

    reply = send_user_message(
        state=state,
        user_text="Are there duplicate rows?",
        df=df1,
        dataset_name="sales_1.csv",
        dataset_signature=("sales_1.csv", 100),
        client=client,
        tool_registry=registry,
    )
    assert reply == "Found 1 duplicate row."
    history = get_recent_history(state)
    assert len(history) == 2
    assert history[1]["tool_calls"][0]["name"] == "get_duplicate_analysis"

    # Switching datasets clears old messages and tool traces
    assert sync_dataset_context(state, ("sales_2.csv", 200)) is True
    assert get_recent_history(state) == []


def test_tool_calling_api_error_redacts_secret():
    secret = "TOP_SECRET_TOOL_KEY_789"
    registry = get_default_tool_registry()
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = Exception(f"503 UNAVAILABLE ({secret})")
    sleep_delays: list[float] = []
    client = GeminiClient(
        config=LLMConfig(api_key=secret, model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=sleep_delays.append,
    )

    with pytest.raises(LLMAPIError) as exc_info:
        client.generate_with_tools(
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
            tool_registry=registry,
            df=_sample_df(),
        )

    assert secret not in str(exc_info.value)
    assert mock_sdk.models.generate_content.call_count == 3
    assert sleep_delays == [1.0, 2.0]


def test_six_equally_frequent_categories_not_grouped_into_other():
    from src.analysis.categorical import analyze_categorical_column
    from src.llm.context_builder import build_dataset_context

    products = ["Laptop", "Keyboard", "Monitor", "Tablet", "Phone", "Mouse"]
    df = pd.DataFrame({"Product": products})

    # Direct tool call with only the column argument (default top_n=10)
    registry = get_default_tool_registry()
    tool_res = registry.execute("analyze_categorical_column", {"column": "Product"}, df)
    assert tool_res["status"] == "ok"
    result = tool_res["result"]
    assert result["all_tied"] is True
    assert result["is_high_cardinality"] is False
    categories = [row["Category"] for row in result["display_distribution"]]
    assert set(categories) == set(products)
    assert not any("Other (" in c for c in categories)

    # Even with top_n=5, a single remaining category must NOT collapse into "Other (1 categories)"
    narrow = analyze_categorical_column(df, "Product", top_n=5)
    assert narrow["is_high_cardinality"] is False
    assert set(narrow["display_distribution"]["Category"].tolist()) == set(products)

    # Dataset context summary must also list all 6 products separately
    context = build_dataset_context(df, "products.csv")
    for product in products:
        assert product in context
    assert "Other (1 categories)" not in context


def test_find_rows_by_value_max_and_min():
    df = pd.DataFrame(
        {
            "product": ["Laptop", "Mouse", "Monitor", "Keyboard"],
            "revenue": [1200.0, 45.0, 650.0, 110.0],
            "region": ["North", "South", "East", "West"],
        }
    )
    original = df.copy(deep=True)
    registry = get_default_tool_registry()

    max_res = registry.execute(
        "find_rows_by_value",
        {"column": "revenue", "operation": "max"},
        df,
    )
    assert max_res["status"] == "ok"
    assert max_res["result"]["column"] == "revenue"
    assert max_res["result"]["operation"] == "max"
    assert max_res["result"]["value"] == 1200.0
    assert max_res["result"]["match_count"] == 1
    assert max_res["result"]["rows"] == [
        {"product": "Laptop", "revenue": 1200.0, "region": "North"}
    ]

    min_res = registry.execute(
        "find_rows_by_value",
        {"column": "revenue", "operation": "min"},
        df,
    )
    assert min_res["status"] == "ok"
    assert min_res["result"]["column"] == "revenue"
    assert min_res["result"]["operation"] == "min"
    assert min_res["result"]["value"] == 45.0
    assert min_res["result"]["match_count"] == 1
    assert min_res["result"]["rows"] == [
        {"product": "Mouse", "revenue": 45.0, "region": "South"}
    ]

    pd.testing.assert_frame_equal(df, original)


def test_find_rows_by_value_handles_ties_and_missing_values():
    df = pd.DataFrame(
        {
            "product": ["A", "B", "C", "D", "E"],
            "revenue": [500.0, None, 100.0, 500.0, 100.0],
        }
    )
    original = df.copy(deep=True)
    registry = get_default_tool_registry()

    max_res = registry.execute(
        "find_rows_by_value",
        {"column": "revenue", "operation": "max"},
        df,
    )
    assert max_res["status"] == "ok"
    assert max_res["result"]["value"] == 500.0
    assert max_res["result"]["match_count"] == 2
    assert [r["product"] for r in max_res["result"]["rows"]] == ["A", "D"]

    min_res = registry.execute(
        "find_rows_by_value",
        {"column": "revenue", "operation": "min"},
        df,
    )
    assert min_res["status"] == "ok"
    assert min_res["result"]["value"] == 100.0
    assert min_res["result"]["match_count"] == 2
    assert [r["product"] for r in min_res["result"]["rows"]] == ["C", "E"]

    pd.testing.assert_frame_equal(df, original)


def test_find_rows_by_value_all_missing_column():
    df = pd.DataFrame(
        {
            "product": ["A", "B"],
            "revenue": pd.Series([float("nan"), float("nan")], dtype="float64"),
        }
    )
    registry = get_default_tool_registry()

    for op in ("max", "min"):
        res = registry.execute(
            "find_rows_by_value",
            {"column": "revenue", "operation": op},
            df,
        )
        assert res["status"] == "ok"
        assert res["result"]["value"] is None
        assert res["result"]["match_count"] == 0
        assert res["result"]["rows"] == []
        assert "missing values" in res["result"]["message"].lower()


def test_find_rows_by_value_validation_errors():
    df = _sample_df()
    registry = get_default_tool_registry()

    # Missing required arguments
    assert registry.execute("find_rows_by_value", {}, df)["status"] == "error"
    assert registry.execute("find_rows_by_value", {"column": "revenue"}, df)["status"] == "error"
    assert registry.execute("find_rows_by_value", {"operation": "max"}, df)["status"] == "error"

    # Invalid column
    bad_col = registry.execute(
        "find_rows_by_value",
        {"column": "missing_col", "operation": "max"},
        df,
    )
    assert bad_col["status"] == "error"
    assert "does not exist" in bad_col["error"].lower()

    # Non-numerical column
    non_num = registry.execute(
        "find_rows_by_value",
        {"column": "region", "operation": "max"},
        df,
    )
    assert non_num["status"] == "error"
    assert "not numerical" in non_num["error"].lower()

    # Invalid operations
    for bad_op in ("avg", "mean", "sum", "", "   ", 123, None):
        bad_op_res = registry.execute(
            "find_rows_by_value",
            {"column": "revenue", "operation": bad_op},
            df,
        )
        assert bad_op_res["status"] == "error"
        assert "operation" in bad_op_res["error"].lower()


def test_gemini_tool_calling_find_rows_by_value():
    df = pd.DataFrame(
        {
            "product": ["Laptop", "Mouse", "Monitor"],
            "revenue": [1200.0, 45.0, 650.0],
        }
    )
    registry = get_default_tool_registry()
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        _response_with_calls(
            [("find_rows_by_value", {"column": "revenue", "operation": "max"})]
        ),
        _response_with_text("Laptop generated the highest revenue at 1200.0."),
    ]
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
    )

    result = client.generate_with_tools(
        system_prompt="sys",
        messages=[
            {
                "role": "user",
                "content": "Which product generated the highest revenue? Show the product name and its revenue.",
            }
        ],
        tool_registry=registry,
        df=df,
    )

    assert "Laptop" in result.text
    assert "1200.0" in result.text
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "find_rows_by_value"
    assert result.tool_calls[0]["args"] == {"column": "revenue", "operation": "max"}
    assert result.tool_calls[0]["status"] == "ok"

    # Confirm the actual row data was sent back to Gemini in the function response turn
    second_call_contents = mock_sdk.models.generate_content.call_args_list[1].kwargs["contents"]
    fn_response_turn = second_call_contents[-1]
    assert "Laptop" in str(fn_response_turn)
    assert "1200.0" in str(fn_response_turn)
