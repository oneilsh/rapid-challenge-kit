"""Run a jupytext percent-format notebook headlessly, with parameters.

The repo keeps notebooks as `.py` files (no outputs can reach git). A run converts one
to `<run_dir>/<stem>.ipynb` and executes it there with papermill, so the executed
notebook, outputs included, stays in the run folder in the workspace bucket.

CLI (what the make targets call):
    python -m kit.notebooks --stage S --notebook P [--require-clean] [-p key=value ...]
It reads RUNS_DIR from the environment, creates the run folder (kit.runs.new_run),
passes the parameters plus `run_dir`, and records ok / failed in run.json.
"""
from __future__ import annotations

import argparse
import os
import sys  # also where executed notebooks' printed output goes (run_notebook)
from pathlib import Path

from kit import runs

REPO = Path(__file__).resolve().parents[1]


def _value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def parse_params(pairs) -> dict:
    """["k=v", ...] -> {k: v}, with v as int, else float, else str."""
    out = {}
    for pair in pairs or []:
        k, sep, v = pair.partition("=")
        if not sep:
            raise SystemExit(f"parameter {pair!r} is not key=value")
        out[k] = _value(v)
    return out


def run_notebook(src: Path, run_dir: Path, params: dict) -> Path:
    """Convert `src` to `run_dir/<stem>.ipynb` and execute it in place (cwd = run_dir)."""
    import jupytext
    import papermill as pm
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    nb_path = run_dir / f"{Path(src).stem}.ipynb"
    jupytext.write(jupytext.read(src), nb_path)
    pm.execute_notebook(str(nb_path), str(nb_path), parameters=params,
                        kernel_name="python3", cwd=str(run_dir), progress_bar=False,
                        stdout_file=sys.stdout, stderr_file=sys.stderr)
    return nb_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run a notebook as a recorded stage.")
    p.add_argument("--stage", required=True)
    p.add_argument("--notebook", required=True)
    p.add_argument("--require-clean", action="store_true",
                   help="refuse to run from a clone with uncommitted changes")
    p.add_argument("-p", "--param", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    runs_dir = os.environ.get("RUNS_DIR")
    if not runs_dir:
        print("RUNS_DIR is not set (source .workspace_env; the make targets do)",
              file=sys.stderr)
        return 2
    params = parse_params(args.param)
    state = runs.git_state(REPO) if args.require_clean else None
    if state and state["dirty"]:
        changes = state.get("changes", [])
        print(f"{REPO} has uncommitted changes; {args.stage} needs a clean clone. "
              f"git status --porcelain:\n  " + "\n  ".join(changes[:20])
              + ("\n  ..." if len(changes) > 20 else "")
              + "\nRemove them, or `git checkout -- <file>` for edits (this clone is "
              "pull-only).", file=sys.stderr)
        return 3
    # Library FutureWarnings (e.g. google-api-core's grpcio notice) bury the output that
    # matters; the kernel inherits this.
    os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
    run_dir = runs.new_run(Path(runs_dir), args.stage, params, REPO)
    print(f"[run] {run_dir}", flush=True)
    try:
        run_notebook(Path(args.notebook), run_dir, {**params, "run_dir": str(run_dir)})
    except Exception as e:  # noqa: BLE001 (any notebook failure is a failed run)
        runs.finish_run(run_dir, "failed")
        print(f"[run] FAILED: {type(e).__name__}: {e}\n[run] see {run_dir}", file=sys.stderr)
        return 1
    runs.finish_run(run_dir, "ok")
    print(f"[run] ok: {run_dir}", flush=True)
    summary = run_dir / runs.SUMMARY
    if summary.exists():
        print(f"\n---- summary ({args.stage}; again with: make summary STAGE={args.stage}) ----")
        print(summary.read_text().rstrip(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
