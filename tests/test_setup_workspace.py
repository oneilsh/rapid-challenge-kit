"""kit.setup_workspace: .workspace_env with RUNS_DIR."""
import pytest

from kit import setup_workspace as sw

FOUND = {"GOOGLE_CLOUD_PROJECT": "bill", "WORKSPACE_CDR": "p.ds",
         "WORKSPACE_BUCKET": "gs://b"}


@pytest.fixture(autouse=True)
def no_wb(monkeypatch):
    monkeypatch.setattr(sw, "discover", lambda: dict(FOUND))


def test_writes_runs_dir(tmp_path):
    out = tmp_path / ".workspace_env"
    assert sw.main(["--out", str(out), "--runs-dir", "/w/b/rapid"]) == 0
    assert "export RUNS_DIR='/w/b/rapid'" in out.read_text()
    assert "export WORKSPACE_CDR='p.ds'" in out.read_text()


def test_keeps_an_existing_runs_dir(tmp_path):
    out = tmp_path / ".workspace_env"
    out.write_text("export RUNS_DIR='/old/rapid'\n")
    assert sw.main(["--out", str(out)]) == 0
    assert "export RUNS_DIR='/old/rapid'" in out.read_text()


def test_requires_runs_dir_the_first_time(tmp_path, capsys):
    assert sw.main(["--out", str(tmp_path / ".workspace_env")]) != 0
    assert "RUNS_DIR" in capsys.readouterr().err
