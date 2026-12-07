"""kit.aou: the dry-run cost guard."""
import pandas as pd
import pytest

from kit import aou


def test_guarded_query_refuses_over_budget(monkeypatch):
    monkeypatch.setattr(aou, "dry_run_bytes", lambda c, s, p=None: int(2.5e12))
    monkeypatch.setattr(aou, "query", lambda c, s, p=None: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="2.50 TB"):
        aou.guarded_query(object(), "SELECT 1", max_tb=1.0)


def test_guarded_query_runs_under_budget(monkeypatch):
    monkeypatch.setattr(aou, "dry_run_bytes", lambda c, s, p=None: int(1e9))
    monkeypatch.setattr(aou, "query", lambda c, s, p=None: pd.DataFrame({"x": [1]}))
    assert aou.guarded_query(object(), "SELECT 1")["x"].tolist() == [1]
