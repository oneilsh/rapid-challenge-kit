# rapid-challenge-kit

Organizer tools for RAPID challenges on the All of Us Researcher Workbench, starting with
a proof of concept for the wearables challenge: predict an ED or inpatient episode in the
next 30 days from Fitbit data, in participants with a rare autoimmune disease.

Inside one Controlled Tier workspace on V9, with the V8 data cutoff (2023-10-01) standing
in for the V10 holdout, it:

1. **derives** the challenge tables (cohort, diseases, episodes, prediction dates, labels)
   as versioned Parquet in the workspace bucket: a train side for teams and a holdout side
   for organizers;
2. runs a **fake team submission** (the personal-baseline heuristic) the way a team's code
   would run;
3. **scores** it: validates the predictions table, then AUPRC with a person-bootstrap 95%
   interval, Brier score, and per-disease and per-wear results, with small counts masked.

Everything stays in the Workbench. See `docs/` for the details:

| doc | what |
|---|---|
| [docs/workflow.md](docs/workflow.md) | how work moves between a laptop and the Workbench, run folders, scratch notebooks, smoke runs |
| [docs/derived-tables.md](docs/derived-tables.md) | every table, its columns, definitions and folder layout |
| [docs/submission-format.md](docs/submission-format.md) | what a submission is, its parameters and output, and the checks it must pass |
| [docs/superpowers/specs/](docs/superpowers/specs/) | the design |

## The loop

Code is edited locally and pushed. The Workbench clone only pulls.

```
laptop:     edit, make test, git push
Workbench:  git pull, make <stage>, paste back the masked output
```

## First time on the Workbench VM

In a JupyterLab terminal:

```bash
git clone https://github.com/oneilsh/rapid-challenge-kit && cd rapid-challenge-kit
make setup RUNS_DIR=~/workspace/<bucket>/rapid   # add CDR=<project>.<dataset> if not found
make deps
make smoke                                       # expect SMOKE PASS
```

Then the real run:

```bash
make derive VERSION=poc-20261208
make derive-holdout VERSION=poc-20261208-holdout TRAIN=poc-20261208
make baseline TRAIN=poc-20261208
make score HOLDOUT=poc-20261208-holdout          # prints the score report
```

`make help` lists every target.

## Layout

| path | what |
|---|---|
| `kit/` | generic: BigQuery with a cost guard, masking, run folders, the notebook runner, the predictions validator, workspace setup |
| `challenges/wearables/` | the wearables challenge: cohort map, SQL, derived tables, baseline, scoring |
| `challenges/wearables/notebooks/` | the three stages as jupytext `.py` notebooks |
| `challenges/wearables/submission/` | the baseline's `requirements.txt` and `declaration.json` |
| `tests/` | local tests (BigQuery faked): `make test` |

Code copied from [rapid-challenges](https://github.com/oneilsh/rapid-challenges) names its
source file and commit.
