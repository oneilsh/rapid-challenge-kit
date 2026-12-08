# rapid-challenge-kit

Organizer tools for RAPID challenges on the All of Us Researcher Workbench, starting with
a proof of concept for the wearables challenge: predict an ED or inpatient episode in the
next 30 days from Fitbit data, in participants with a rare autoimmune disease.

Inside one Controlled Tier workspace on V9, with the V8 data cutoff (2023-10-01) standing
in for the V10 holdout, it:

1. **derives** the challenge tables (cohort, diseases, episodes, prediction dates, labels,
   daily heart rate) as versioned Parquet in the workspace bucket: a train side for teams
   and a holdout side for organizers;
2. runs a **fake team submission**, the personal-baseline heuristic (the past week's
   resting heart rate and steps against the person's own previous two months), the way a
   team's code would run;
3. **scores** it: validates the predictions table, then pooled AUPRC with a
   person-bootstrap 95% interval, the Brier score, and AUPRC by recent wear and per
   disease, with small counts masked.

Everything stays in the Workbench. See `docs/` for the details:

| doc | what |
|---|---|
| [docs/workflow.md](docs/workflow.md) | how work moves between a laptop and the Workbench, run folders, summaries, scratch notebooks, smoke runs, costs |
| [docs/derived-tables.md](docs/derived-tables.md) | every table, its columns, definitions and folder layout |
| [docs/submission-format.md](docs/submission-format.md) | what a submission is, its parameters and output, the checks it must pass, and the score report |
| [docs/superpowers/specs/](docs/superpowers/specs/) | the original design (with notes on where the build differs) |

## The loop

Code is edited locally and pushed. The Workbench clone only pulls.

```
laptop:     edit, make test, git push
Workbench:  git pull, make <stage>, paste back the ---- summary ---- block
```

## On the Workbench

### Where things live (the proof-of-concept workspace)

| what | where |
|---|---|
| this repo's clone (pull-only) | `~/repos/rapid-challenge-kit` |
| workspace bucket mount | `~/workspace/persistent-storage-bucket/` |
| `RUNS_DIR`, all outputs | `~/workspace/persistent-storage-bucket/rapid/` |

`~` is `/home/jupyter` on a plain Jupyter VM. The bucket mount survives VM deletion;
the clone does not, but it holds nothing that isn't on GitHub. Under `RUNS_DIR`:

| folder | what |
|---|---|
| `challenge/derived/<cdr>/<version>/` | train-side tables (what teams get) |
| `organizer/derived/<cdr>/<version>/` | holdout tables (organizers only); its `inputs/` is what a submission may see |
| `teams/baseline/<train version>/model/` | the baseline submission's model |
| `runs/<stage>/<time>-<commit>/` | one folder per run: `run.json`, `summary.md`, the executed notebook (and for scoring, the predictions and `score-report.md`) |
| `smoke/` | `challenge/`, `organizer/`, `teams/` and `cache/` again, for `make smoke` |
| `scratch/<time>/` | notebook copies from `make scratch`, to open in JupyterLab |
| `cache/mondo/` | the downloaded Mondo release |

In another workspace, substitute its bucket mount (`ls ~/workspace`) in the commands
below.

### First time

In a JupyterLab terminal:

```bash
mkdir -p ~/repos && cd ~/repos
git clone https://github.com/oneilsh/rapid-challenge-kit && cd rapid-challenge-kit
make setup RUNS_DIR=$HOME/workspace/persistent-storage-bucket/rapid   # add CDR=<project>.<dataset> if not found
make deps
make smoke                                       # expect SMOKE PASS
```

`make setup` saves `RUNS_DIR` in `.workspace_env`, so later commands don't need it, and
makes the clone pull-only.

### A full run

```bash
cd ~/repos/rapid-challenge-kit && git pull
make derive VERSION=poc-20261208
make derive-holdout VERSION=poc-20261208-holdout TRAIN=poc-20261208
make baseline TRAIN=poc-20261208
make score HOLDOUT=poc-20261208-holdout          # prints the score report
```

Version names can't be reused: pick a new one for each derive. Each stage ends with a
`---- summary ----` block; `make summary STAGE=score` (or `derive`, `baseline`) prints
the latest one again. A full derive (both sides) costs a few dollars of BigQuery, mostly
the daily heart-rate scan (0.23 TB per side); every query has a hard 1 TB cap.
`make help` lists every target.

### First results (V9, 2026-12-08)

The baseline is near chance: pooled AUPRC 0.028 (95% CI 0.024–0.032) on 616,693 holdout
person-days, of which 2.6% are positive; the steps-only version scored 0.027.

## Layout

| path | what |
|---|---|
| `kit/` | generic: BigQuery with a hard cost cap, masking, run folders and summaries, the notebook runner, the predictions validator, workspace setup |
| `challenges/wearables/` | the wearables challenge: cohort map, SQL, derived tables, baseline, scoring |
| `challenges/wearables/notebooks/` | the three stages as jupytext `.py` notebooks |
| `challenges/wearables/submission/` | the baseline's `requirements.txt` and `declaration.json` |
| `tests/` | local tests (BigQuery faked): `make test` |

Code copied from [rapid-challenges](https://github.com/oneilsh/rapid-challenges) names its
source file and commit.
