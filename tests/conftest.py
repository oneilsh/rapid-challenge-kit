import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def git_repo(tmp_path):
    """A throwaway git repo with one commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (repo / "f.txt").write_text("x")
    run("add", "f.txt")
    run("commit", "-qm", "one")
    return repo
