"""kit.aou: the dry-run cost guard."""
import pandas as pd
import pytest

from kit import aou


def test_guarded_query_caps_bytes_billed_instead_of_refusing(monkeypatch, capsys):
    """Dry runs report a clustered table's full size, so they can't refuse: BigQuery's
    maximum_bytes_billed is the hard cap (a query over it fails, uncharged)."""
    seen = {}
    monkeypatch.setattr(aou, "dry_run_bytes", lambda c, s, p=None: int(2.85e12))

    def fake_query(c, s, p=None, *, max_bytes_billed=None):
        seen["cap"] = max_bytes_billed
        return pd.DataFrame({"x": [1]})

    monkeypatch.setattr(aou, "query", fake_query)
    assert aou.guarded_query(object(), "SELECT 1", max_tb=1.0)["x"].tolist() == [1]
    assert seen["cap"] == int(1e12)
    assert "2.85 TB" in capsys.readouterr().err


def test_query_sets_the_cap_on_the_job():
    pytest.importorskip("google.cloud.bigquery")
    seen = {}

    class Job:
        def result(self):
            class R:
                def to_dataframe(self):
                    return pd.DataFrame({"x": [1]})
            return R()

    class Client:
        def query(self, sql, job_config):
            seen["cfg"] = job_config
            return Job()

    aou.query(Client(), "SELECT @n", {"n": ("INT64", 1)}, max_bytes_billed=123)
    assert seen["cfg"].maximum_bytes_billed == 123
    aou.query(Client(), "SELECT 1")
    assert seen["cfg"].maximum_bytes_billed is None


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
