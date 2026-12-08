# Workflow

## Laptop and Workbench

The CDR is only reachable from the Workbench, and nothing should be pushed from there.
So:

1. **Laptop:** edit, `make test` (BigQuery faked), commit, push.
2. **Workbench VM** (JupyterLab terminal): `git pull`, then `make <stage>`.
3. Paste the masked output (or the last lines of a failing log) back into the
   conversation. Every count is already masked.

`make setup` makes the VM clone **pull-only**: `git remote set-url --push origin
DISABLED`, and a pre-commit hook that refuses commits. It also writes `.workspace_env`
with the workspace project, CDR, buckets and `RUNS_DIR`. `RUNS_DIR` is required the first
time, and the target lists the bucket mounts under `~/workspace/`.

`make deps` installs, with `pip install --user`:
- the BigQuery client stack, upgraded together;
- pyarrow, scikit-learn, jupytext, papermill and ipykernel;
- this repo, as an editable install, so `kit` and `challenges` import from anywhere.

## Finding the output that matters

Each stage prints its key lines (all masked) once more as a block at the very end,
under `---- summary ----`, and keeps them in `summary.md` in its run folder. To see them
again later:

```bash
make summary STAGE=baseline     # or derive, score, smoke-score, ...
```

## Run folders

Every stage runs a notebook from the clone through `python -m kit.notebooks`, in a new
folder:

```
RUNS_DIR/runs/<stage>/<YYYYmmdd-HHMMSS>-<commit>/
  run.json          stage, parameters, commit, dirty flag, package versions, start, end, status
  summary.md        the stage's key lines (masked)
  <notebook>.ipynb  the executed notebook, outputs included (stays in the bucket)
```

`make score` refuses to run from a clone with uncommitted changes, so every score can be
traced to a commit. Derived tables live in their own version folders (see
`derived-tables.md`). The baseline's model goes to `RUNS_DIR/teams/baseline/<train
version>/model/`.

## Notebooks in JupyterLab: work on copies

Never open the clone's notebooks in JupyterLab. Autosave rewrites them, which breaks
`git pull` and blocks `make score`. Instead:

```bash
make scratch     # copies the notebooks to RUNS_DIR/scratch/<time>/
```

Open the copies there: right-click, then Open With, then Notebook. This needs jupytext,
from `make deps`; restart JupyterLab once after installing it. The copies import `kit`
and `challenges` from the clone, and read `.workspace_env` themselves. Set the parameters
in the first code cell. Changes worth keeping come back as pasted code, with no outputs,
and are folded into the repo on the laptop.

## Smoke runs

`make smoke` runs the whole pipeline on the lowest 50 person_ids among diagnosed persons with Fitbit data, under
`RUNS_DIR/smoke/`: derive train, derive holdout, fit the baseline, then score. It prints
`SMOKE PASS`, or `SMOKE FAIL: <stage>` with the run folder to look in. With 50 persons the
score report will usually say there are too few positives for metrics. That's expected;
the run tests the plumbing.

## Costs

Every query carries a hard cap, `max_tb` (default 1.0 TB): BigQuery's
`maximum_bytes_billed`, so a query that would bill more fails without being charged. The
dry run printed before each query is an estimate and an upper bound. Filtering a table
clustered on person_id by a fixed list of ids reads only those persons' blocks: the
cohort's daily heart rate reads 0.23 TB of the 2.85 TB `heart_rate_intraday`. Raise it for one stage with `PARAMS='-p max_tb=2'`, e.g.
`make derive VERSION=v PARAMS='-p max_tb=2'`.
