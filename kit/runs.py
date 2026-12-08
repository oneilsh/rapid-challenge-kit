"""Run folders, run manifests and immutable version folders.

Every `make` stage runs in its own folder, `RUNS_DIR/runs/<stage>/<YYYYmmdd-HHMMSS>-<sha>/`,
with a `run.json` that records what produced it (commit, dirty flag, parameters, package
versions, start and end). Derived-table versions are folders that are created once and
never overwritten.
"""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

RUN_JSON = "run.json"
MANIFEST = "manifest.json"
SUMMARY = "summary.md"   # a run's key lines (masked), printed again at its end
_PACKAGES = {"pandas": "pandas", "pyarrow": "pyarrow", "sklearn": "scikit-learn"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def git_state(repo: Path) -> dict:
    """{"commit": short sha, "dirty": any change to tracked files or any untracked,
    not-ignored file, "changes": those `git status --porcelain` lines}."""
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True,
                                    capture_output=True, text=True).stdout
    changes = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return {"commit": git("rev-parse", "--short", "HEAD").strip(),
            "dirty": bool(changes), "changes": changes}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for key, dist in _PACKAGES.items():
        try:
            out[key] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[key] = None
    return out


def new_run(runs_dir: Path, stage: str, params: dict, repo: Path) -> Path:
    """Create this run's folder and write its run.json."""
    state = git_state(repo)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = Path(runs_dir) / "runs" / stage / f"{stamp}-{state['commit']}"
    d.mkdir(parents=True)
    (d / RUN_JSON).write_text(json.dumps(
        {"stage": stage, "params": params, "commit": state["commit"],
         "dirty": state["dirty"], "changes": state.get("changes", []), "started": _now(),
         "versions": _versions()}, indent=2, default=str))
    return d


def finish_run(run_dir: Path, status: str) -> None:
    p = Path(run_dir) / RUN_JSON
    m = json.loads(p.read_text())
    m.update(finished=_now(), status=status)
    p.write_text(json.dumps(m, indent=2, default=str))


def note(run_dir, text: str) -> None:
    """Print a key line, and append it to the run's summary.md (when there is a run
    folder: scratch use has none). Only masked, non-identifying text belongs here."""
    print(text, flush=True)
    if run_dir:
        with open(Path(run_dir) / SUMMARY, "a") as f:
            f.write(text + "\n")


def new_version_dir(base: Path, version: str) -> Path:
    """Create `base/version`; refuse (FileExistsError) if it exists, so a version is
    never overwritten."""
    d = Path(base) / version
    d.parent.mkdir(parents=True, exist_ok=True)
    d.mkdir()          # raises FileExistsError
    return d


def write_manifest(d: Path, data: dict) -> None:
    (Path(d) / MANIFEST).write_text(json.dumps(data, indent=2, default=str))


def read_manifest(d: Path) -> dict:
    return json.loads((Path(d) / MANIFEST).read_text())
