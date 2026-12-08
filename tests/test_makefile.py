"""The make targets expand to the right commands (make -n: nothing runs)."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _make(*args):
    return subprocess.run(["make", "-n", *args], capture_output=True, text=True, cwd=ROOT)


@pytest.mark.parametrize("target,needles", [
    ("derive VERSION=v", ["--stage derive", "side=train", "version=v", "cutoff=2023-10-01"]),
    ("derive-holdout VERSION=h TRAIN=v", ["side=holdout", "train_version=v"]),
    ("baseline TRAIN=v", ["--stage baseline", "mode=train", "/challenge/derived/",
                          "/teams/baseline/v/model"]),
    ("score HOLDOUT=h", ["--stage score", "--require-clean", "/organizer/derived/"]),
    ("setup RUNS_DIR=/tmp/x", ["kit.setup_workspace", "--runs-dir=/tmp/x",
                               "set-url --push origin DISABLED", "pre-commit"]),
    ("deps", ["pip install --user", "papermill", "jupytext", "-e", "grpcio>=1.83"]),
    ("scratch", ["/scratch/"]),
    ("smoke", ["limit_persons=50", "SMOKE PASS", "SMOKE FAIL"]),
    ("summary STAGE=baseline", ["/runs/baseline/", "summary.md"]),
])
def test_make_targets_expand(target, needles):
    out = _make(*target.split())
    assert out.returncode == 0, out.stderr
    for n in needles:
        assert n in out.stdout, n


def test_params_reach_the_notebook_runner():
    out = _make("derive", "VERSION=v", "PARAMS=-p max_tb=2")
    assert "-p max_tb=2" in out.stdout


@pytest.mark.parametrize("target,var", [("derive", "VERSION"), ("derive-holdout VERSION=h", "TRAIN"),
                                        ("baseline", "TRAIN"), ("score", "HOLDOUT"),
                                        ("summary", "STAGE")])
def test_make_targets_require_their_variables(target, var):
    out = _make(*target.split())
    assert out.returncode != 0 and var in out.stderr
