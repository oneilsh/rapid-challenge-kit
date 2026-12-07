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


def test_workspace_env_falls_back_to_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("WORKSPACE_CDR", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("RUNS_DIR", raising=False)
    env = tmp_path / ".workspace_env"
    env.write_text("export WORKSPACE_CDR='p.ds'\nexport GOOGLE_CLOUD_PROJECT=bill\n"
                   "export RUNS_DIR=/x/rapid\n")
    monkeypatch.setattr(aou, "ENV_FILE", env)
    assert aou.workspace_env() == ("p.ds", "bill")
    import os
    assert os.environ["RUNS_DIR"] == "/x/rapid"


def test_workspace_env_loads_runs_dir_even_when_the_rest_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "p.ds")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "bill")
    monkeypatch.delenv("RUNS_DIR", raising=False)
    env = tmp_path / ".workspace_env"
    env.write_text("export RUNS_DIR=/x/rapid\n")
    monkeypatch.setattr(aou, "ENV_FILE", env)
    aou.workspace_env()
    import os
    assert os.environ["RUNS_DIR"] == "/x/rapid"
