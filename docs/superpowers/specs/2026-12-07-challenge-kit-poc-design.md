# Challenge kit proof of concept: design

Date: 2026-12-07. Status: approved, built and run (2026-12-08).

> **Where the build differs from this design** (the current docs in `README.md` and
> `docs/` describe what exists):
> - The CDR's Fitbit tables have no resting heart rate, so the derive also builds a
>   `daily_heart_rate` table from `heart_rate_intraday`, and the baseline uses its
>   `hr_p05`.
> - The holdout keeps what a submission may see (`prediction_dates`, `daily_heart_rate`)
>   in an `inputs/` subfolder, and the submission takes an `inputs` folder parameter
>   instead of a `prediction_dates` path.
> - The cost guard is a hard cap (`maximum_bytes_billed`), not a dry-run refusal.
> - The holdout has no `site` column yet.
> - The score report names only diseases with at least 20 persons, without counts.
> - Each stage keeps its key lines in `summary.md`; `make summary STAGE=...` reprints
>   them.

## Intent

The wearables challenge proposal (`docs/challenge-wearables-autoimmune.md`) says
organizers prepare the cohort, prediction dates and outcome labels, and teams submit
code and models in workspace buckets. Organizers then run each submission and score it.
None of that exists yet. This proof of concept builds the organizer side and one fake
team submission, from start to finish, in one Controlled Tier workspace on V9. The V8
data cutoff stands in for the V10 holdout.

Why now: Phase 0 runs from December 2026 to March 2027. Seeing the organizer and team
experience working is the fastest way to find out what the submission format, the derived
tables and the scoring pipeline need, before the rules are written. The other two
All of Us challenges (synthetic genomics and diagnostic acceleration) copied the same
Technical Implementation template, so whatever works here is a candidate for them too.

## Goals

1. **Organizer data prep** writes the derived tables as versioned Parquet in a workspace
   bucket: the cohort, the disease assignments, the prediction dates, the episodes and the
   outcome labels, split into a train side (before the cutoff) and a holdout side (from
   the cutoff on).
2. **A fake team submission** runs the personal-baseline heuristic from the proposal (past
   week's resting heart rate and steps compared with the person's own previous two
   months). It reads only the train-side tables and the CDR. Given a table of prediction
   dates, it writes a predictions table to its own bucket folder.
3. **Organizer scoring** runs the submission on the holdout prediction dates and checks
   its output. It then scores it against the holdout labels and writes a score report in
   which every count is masked.
4. **The infrastructure for working cleanly**: the conventions, scripts and docs that keep
   real data out of git and make every run reproducible and easy to report back (see
   "Working cleanly" below).

Success: on the Workbench VM, `make derive`, `make baseline` and `make score` run in
order from a fresh clone, and produce a score report.

## Non-goals (for now)

- Copying between workspaces or workspaces owned by different users. Buckets are well
  understood; this test waits until the organizer and team experience is further along.
- R and RStudio. R users will come, but the first version is Python only. The derived
  tables are Parquet, which R reads with `arrow`.
- Team helpers beyond what the baseline needs. An "as of this date" data filter is a
  likely next step.
- EHR, survey and CHEL baselines; HealthKit.
- Containers, Nextflow and dsub. Nextflow on Google Batch is ruled out (no internet).
- Leaderboards, LLM code screening, query history, data collections.
- The secondary metrics beyond those listed under Scoring.

## Anti-goals

- Participant-level data in git, in any form: notebook outputs, tables, logs, figures.
- Pushing from the Workbench. The VM clone only pulls; results come back by copy and
  paste.
- Derived tables overwritten in place, so that a score can no longer be traced to the
  tables it used.
- A scoring run that depends on whatever was left in a notebook kernel.

## Constraints

- The CDR is only reachable from the Workbench. Locally, only pure functions and SQL
  building can be tested (with BigQuery faked), as in this repo.
- BigQuery, not Spark. Heavy joins stay in SQL; small lookup tables go in as array query
  parameters (the CDR is read-only); only small results come into pandas. Person ID lists
  for the cohort (about 2,800 people) are small enough to pass as parameters.
- Everything stays in the Workbench: nothing is designed for export, and sharing results
  is a later conversation. During development the user pastes reports and errors back
  to Claude, so reports and logs mask counts by default (1–19 → `<20`, 0 stays 0; no
  percentage, ratio or difference computed from a masked count).
- Outputs go under `RUNS_DIR` in the bucket mount (`$HOME/workspace/<bucket>/...`),
  never into the repo tree.

## Approaches considered

**Notebook format.** (a) `.ipynb` in git with outputs stripped: the most familiar to
teams, but a missed strip leaks data, diffs are noisy, and running in place on the VM
dirties tracked files and breaks `git pull`. (b) jupytext percent-format `.py`
notebooks: git never holds outputs, diffs read as code, JupyterLab opens them as
notebooks with jupytext installed, and `make` runs them headlessly, saving the executed
`.ipynb` with its outputs to the run folder. (c) plain scripts with demo notebooks:
easiest to drive but not notebook-first. **Chosen: (b)**, because the VM clone is
pull-only and (b) never modifies tracked files there.

**Where derived tables live.** (a) Parquet in a workspace bucket, one folder per
version. (b) A BigQuery dataset owned by the workspace, which teams could join to the
CDR in SQL, but creating and sharing one is untested. **Chosen: (a)**. Add (b) later if
teams need it.

**Repo.** A new public repo, `oneilsh/rapid-challenge-kit`, to move to the program's
GitHub organization later. The audits repo's rules are about aggregate counts that
leave the Workbench. This repo's derived tables are participant-level and stay inside
the Workbench, and its scoring code is meant to be public and reusable by the other
challenges. Shared helpers are copied from `rapid-challenges` with a provenance line
(source file and commit), not imported.

## Design

### Layout

```
rapid-challenge-kit/
  kit/                        generic helpers (any challenge)
    aou.py                    workspace env, BigQuery query / dry run   (copied)
    egress.py                 cell / mask_counts                       (copied)
    runs.py                   run folders, run manifests, immutability checks
    notebooks.py              run a jupytext notebook headlessly with parameters
    validate.py               check a predictions table against a schema and key set
  challenges/wearables/
    cohort.py                 Mondo → SNOMED disease map, cohort SQL      (copied)
    episodes.py               episode + inpatient-stay SQL (from wearables_events)
    derive.py                 derived-table SQL and split logic
    baseline.py               heuristic features + calibration
    score.py                  metrics, bootstrap, masked report
    notebooks/
      01_derive.py            organizer: build the derived tables
      02_baseline_submission.py   fake team: predictions for given dates
      03_score.py             organizer: validate, score, report
  tests/                      local, no BigQuery (synthetic fixtures)
  docs/                       workflow, derived-table reference, submission format
  Makefile  CLAUDE.md  README.md  pyproject.toml
```

Notebooks hold the narrative and call into the modules, so the logic is tested locally
and the notebooks stay short.

### Derived tables

The derive runs in two steps, as the real challenge will: `01_derive` with `side=train`
builds what teams get on V9, and later `side=holdout` builds the holdout as V10 would,
pointing to the train version it extends. (Our call: it rehearses the V10 flow and
keeps every score traceable to both versions.)

- Train: `<bucket>/rapid/challenge/derived/<cdr>/<version>/`, readable by teams.
- Holdout: `<bucket>/rapid/organizer/derived/<cdr>/<version>/`, organizers only.

`<version>` is a short name plus date (e.g. `poc-20261208`). Each version folder has a
`manifest.json` (git commit, CDR, cutoff, parameters, creation time, and for the
holdout the train version it extends). A version is never overwritten: the code refuses
if the folder exists.

Teams' tables contain only what V9 would show them: persons diagnosed and wearing before
the cutoff, and dates before it. Everything about the holdout, including persons who are
new after the cutoff, stays in the organizer folder. A submission sees holdout prediction
dates only through its `prediction_dates` parameter at scoring time. (Our call: the same
visibility teams will have in the real challenge.)

| table | side | grain | columns (first cut) |
|---|---|---|---|
| `cohort` | train | person | person_id, first_dx_date, first_fitbit_date |
| `diseases` | train | person × disease | person_id, mondo_id, disease_name, first_dx_date |
| `episodes` | train | episode | person_id, episode_start, is_ed, is_inpatient |
| `prediction_dates` | train | person-day | person_id, prediction_date, wear_days_30 |
| `labels` | train | person-day | person_id, prediction_date, label |
| `cohort` | holdout | person | as train, plus known (diagnosed and wearing before the cutoff) |
| `diseases` | holdout | person × disease | as train |
| `prediction_dates` | holdout | person-day | person_id, prediction_date |
| `labels` | holdout | person-day | person_id, prediction_date, label, wear_days_30, site |

Definitions, from the proposal (Challenge Structure) and the events audit:
- **Cohort**: a rare autoimmune diagnosis (Mondo autoimmune subtree, rare per Orphanet,
  GARD, NORD or Mondo, exact SNOMED mapping) and Fitbit daily-summary data. Same as
  `make wearables-events-split` in the audits repo. A Fitbit day is a day with a
  daily-summary row, and the first diagnosis is the earliest among the person's
  diseases, as in the audit. Persons new after the cutoff go only into the holdout.
- **Prediction date**: a day after the first diagnosis with at least 14 Fitbit days in
  the 30 days before it.
- **Episode**: ED or inpatient visit starts no more than 7 days apart; an inpatient
  visit counts only as part of a stay (the `--ip-overnight` rule).
- **Label**: 1 if an episode starts within the 30 days after the prediction date.
- **Split**: cutoff 2023-10-01 (V8 data cutoff, the audits repo's default). Holdout
  prediction dates are on or after the cutoff. Train prediction dates end 30 days before
  the cutoff, so no train label looks past it.

Builder's calls, to be written into `docs/derived-tables.md`: whether the label window is
days 1–30 or 0–29 after the date; whether to drop prediction dates that fall inside an
ongoing episode; the exact Fitbit columns for resting heart rate and steps.

### Submission interface

A submission is a folder (in the PoC, the repo's `02_baseline_submission.py` plus a
`model/` folder in the team's bucket area) with:
- an entry notebook taking parameters `prediction_dates` (path to a Parquet table of
  person_id, prediction_date), `output` (path to write predictions), and `cdr`;
- `requirements.txt`, installed with `pip install --user` before running;
- `declaration.json`: data combination, VM type, GPU (none), expected runtime and memory.

Output: Parquet with exactly person_id, prediction_date, probability. `kit/validate.py`
rejects missing or extra rows, extra columns, nulls, and probabilities outside [0, 1].

The baseline fits its calibration (a logistic regression on the heuristic score) on
the train `labels` and saves it to `model/`. At scoring time it only loads the model and
computes features from Fitbit data dated before each prediction date.

### Scoring

`03_score` runs the submission notebook on the holdout `prediction_dates` (into a fresh run
folder), validates the output, then computes:
- pooled AUPRC with a 95% CI from 1,000 bootstrap resamples of persons;
- Brier score;
- AUPRC per named disease and by recent wear (14–20 vs 21+ days), where counts allow;
- counts of persons, person-days and positive labels, masked.

The report (`score-report.md`) stays in the run folder. Its counts are masked so it can
be pasted back during development.

### Working cleanly

- **Pull-only clone.** `make setup` on the VM disables pushing on that clone
  (`git remote set-url --push origin DISABLED`) and installs a pre-commit hook that
  refuses commits there. Code changes are made locally and pushed; the VM only pulls.
- **Interactive work on copies.** Notebooks are never opened inside the clone (JupyterLab
  autosave would rewrite them). `make scratch` copies the notebooks into
  `RUNS_DIR/scratch/<date>/`, set up to import the clone's modules, and interactive work
  happens there. Changes worth keeping come back as pasted code (no outputs) and are
  folded into the repo locally. `make` runs always use the clone's notebooks.
- **Runs.** Every `make` stage writes to `RUNS_DIR/<stage>/<run-id>/`, where run-id is a
  timestamp and short commit. Each run folder holds `run.json` (commit, dirty flag,
  CDR, parameters, input table version, package versions, start and end), the executed
  notebook, and a log. Scoring refuses to run from a dirty tree.
- **Cost guard.** Every query is dry-run first and a run stops over a `--max-tb`
  budget, as in the audits repo's HealthKit audit.
- **Tests.** Locally, `make test` covers SQL building (with BigQuery faked), the split
  and label logic, the validator and the metrics on synthetic data, and a dry run of
  the notebook runner on a synthetic notebook. On the VM, `make smoke` runs each stage on
  a handful of persons and prints only pass or fail.
- **Docs.** `README.md` (what this is, the local → push → VM pull → make → paste loop),
  `CLAUDE.md` (the rules above for Claude sessions, including: nothing leaves the
  Workbench except what the user pastes back), `docs/derived-tables.md` (schemas,
  definitions, versions), `docs/submission-format.md` (the interface above).

## Left to the builder

Module boundaries within `kit/` and `challenges/wearables/`, test fixtures, the run-id
format, the exact Makefile target names beyond `setup`, `deps`, `derive`, `baseline`,
`score`, `scratch`, `smoke` and `test`, and the heuristic's exact form, within the
proposal's description.
