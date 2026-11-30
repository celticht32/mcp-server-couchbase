"""get_query_stats_by_user: groups system:completed_requests by user."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cb_mcp.audit.classification import classify_tool
from cb_mcp.tools.operational import (
    READ_ONLY_TOOLS,
    TOOL_ANNOTATIONS,
    WRITE_TOOLS,
    get_query_stats_by_user,
)


def _capture(monkeypatch, rows):
    captured: dict = {}

    def fake_run(ctx, query, **kwargs):
        captured["query"] = query
        captured["kwargs"] = kwargs
        return rows

    monkeypatch.setattr("cb_mcp.tools.operational.query.run_cluster_query", fake_run)
    return captured


def test_groups_by_user_and_binds_the_limit(monkeypatch) -> None:
    captured = _capture(monkeypatch, [{"users": "local:alice", "queries": 3}])

    result = get_query_stats_by_user(MagicMock(), limit=7)

    assert result == [{"users": "local:alice", "queries": 3}]
    assert captured["kwargs"]["limit"] == 7
    query = captured["query"]
    assert "GROUP BY users" in query
    assert "users IS NOT MISSING" in query
    assert "LIMIT $limit" in query


def test_does_not_count_the_catalog_being_read(monkeypatch) -> None:
    # Reading system:completed_requests is itself a completed request; without
    # this filter every call would inflate the caller's own count.
    captured = _capture(monkeypatch, [])

    get_query_stats_by_user(MagicMock())

    assert "NOT LIKE '% SYSTEM:%'" in captured["query"]


def test_reports_durations_as_strings(monkeypatch) -> None:
    captured = _capture(monkeypatch, [])

    get_query_stats_by_user(MagicMock())

    query = captured["query"]
    for name in ("avgServiceTime", "maxServiceTime", "totalServiceTime"):
        assert f"AS {name}" in query
    assert query.count("DURATION_TO_STR") == 3


def test_default_limit_matches_the_other_performance_tools(monkeypatch) -> None:
    captured = _capture(monkeypatch, [])

    get_query_stats_by_user(MagicMock())

    assert captured["kwargs"]["limit"] == 10


def test_empty_catalog_returns_a_message_not_an_empty_list(monkeypatch) -> None:
    _capture(monkeypatch, [])

    result = get_query_stats_by_user(MagicMock())

    assert len(result) == 1
    assert result[0]["results"] == []
    assert "record a user" in result[0]["message"]


@pytest.mark.parametrize("limit", [1, 50])
def test_limit_is_passed_through_unchanged(monkeypatch, limit) -> None:
    captured = _capture(monkeypatch, [])

    get_query_stats_by_user(MagicMock(), limit=limit)

    assert captured["kwargs"]["limit"] == limit


def test_is_registered_as_a_read_only_tool() -> None:
    assert get_query_stats_by_user in READ_ONLY_TOOLS
    assert get_query_stats_by_user not in WRITE_TOOLS
    assert TOOL_ANNOTATIONS["get_query_stats_by_user"].readOnlyHint is True


def test_is_audited_as_a_performance_read() -> None:
    assert classify_tool("get_query_stats_by_user", package="operational") == (
        "performance",
        "read",
    )
