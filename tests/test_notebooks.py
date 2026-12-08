"""kit.notebooks: run a jupytext notebook headlessly with parameters."""
import json
from pathlib import Path

import pytest

from kit import notebooks, runs

FIXTURE = Path(__file__).parent / "fixtures" / "hello_nb.py"


def test_parse_params_types():
    assert notebooks.parse_params(["n=50", "tb=1.5", "side=train", "v=2023-10-01"]) == {
        "n": 50, "tb": 1.5, "side": "train", "v": "2023-10-01"}


def test_require_clean_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(runs, "git_state", lambda repo: {"commit": "abc1234", "dirty": True})
    assert notebooks.main(["--stage", "score", "--notebook", str(FIXTURE),
                           "--require-clean"]) != 0
    assert not (tmp_path / "runs").exists()


def test_run_notebook_passes_params(tmp_path):
    pytest.importorskip("papermill")
    nb = notebooks.run_notebook(FIXTURE, tmp_path, {"name": "hi", "out": str(tmp_path)})
    assert nb.suffix == ".ipynb" and (tmp_path / "hi.txt").exists()


def test_main_runs_and_records_ok(tmp_path, monkeypatch):
    pytest.importorskip("papermill")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    assert notebooks.main(["--stage", "hello", "--notebook", str(FIXTURE),
                           "-p", f"out={tmp_path}"]) == 0
    (run_dir,) = (tmp_path / "runs" / "hello").iterdir()
    assert json.loads((run_dir / "run.json").read_text())["status"] == "ok"
    assert (run_dir / "hello_nb.ipynb").exists()


def test_main_shows_the_notebooks_printed_output(tmp_path, monkeypatch, capfd):
    pytest.importorskip("papermill")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    assert notebooks.main(["--stage", "hello", "--notebook", str(FIXTURE),
                           "-p", f"out={tmp_path}"]) == 0
    assert "hello-output" in capfd.readouterr().out


def test_main_ends_with_the_summary_and_hides_future_warnings(tmp_path, monkeypatch, capfd):
    pytest.importorskip("papermill")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    assert notebooks.main(["--stage", "hello", "--notebook", str(FIXTURE),
                           "-p", f"out={tmp_path}"]) == 0
    out, err = capfd.readouterr()
    assert out.rstrip().endswith("key-line: hello")
    assert "summary" in out.splitlines()[-2]
    assert "noisy-library-warning" not in out + err


def test_require_clean_names_the_changed_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(runs, "git_state", lambda repo: {
        "commit": "abc1234", "dirty": True, "changes": ["?? build/", " M Makefile"]})
    assert notebooks.main(["--stage", "score", "--notebook", str(FIXTURE),
                           "--require-clean"]) != 0
    err = capsys.readouterr().err
    assert "?? build/" in err and " M Makefile" in err
