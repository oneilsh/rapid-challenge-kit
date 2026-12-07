"""kit.runs: run folders, run manifests, immutable version folders."""
import json

import pytest

from kit import runs


def test_new_version_dir_refuses_existing(tmp_path):
    runs.new_version_dir(tmp_path, "v1")
    (tmp_path / "v1" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        runs.new_version_dir(tmp_path, "v1")
    assert (tmp_path / "v1" / "keep.txt").read_text() == "x"


def test_new_run_writes_manifest(tmp_path, git_repo):
    d = runs.new_run(tmp_path, "derive", {"side": "train"}, git_repo)
    m = json.loads((d / "run.json").read_text())
    assert d.parent == tmp_path / "runs" / "derive"
    assert m["params"] == {"side": "train"} and m["dirty"] is False and len(m["commit"]) >= 7
    assert {"python", "pandas", "pyarrow", "sklearn"} <= set(m["versions"])


def test_git_state_sees_dirty_tree(git_repo):
    (git_repo / "f.txt").write_text("changed")
    assert runs.git_state(git_repo)["dirty"] is True


def test_finish_run_records_status(tmp_path, git_repo):
    d = runs.new_run(tmp_path, "score", {}, git_repo)
    runs.finish_run(d, "ok")
    m = json.loads((d / "run.json").read_text())
    assert m["status"] == "ok" and "finished" in m


def test_manifest_round_trip(tmp_path):
    runs.write_manifest(tmp_path, {"cutoff": "2023-10-01"})
    assert runs.read_manifest(tmp_path) == {"cutoff": "2023-10-01"}
