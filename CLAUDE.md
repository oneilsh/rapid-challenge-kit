# CLAUDE.md

Organizer kit for RAPID challenges on the All of Us Workbench. See README.md and docs/.

## Rules

- **Nothing leaves the Workbench** except what the user pastes back while developing.
  Every count a notebook prints or a report writes goes through `kit.egress.cell`
  (1–19 → `<20`, 0 stays 0). Never print a percentage, ratio or difference computed from
  a masked count, and never print table heads or person-level rows. Where rows split a
  total (e.g. wear bins), a masked part hides its siblings' counts. Don't print counts
  that can be subtracted from each other (person counts of several tables, disease rows
  under a pooled row), and don't name a group (e.g. a disease) with fewer than 20 persons:
  naming it says someone has it.
- **Print key lines with `kit.runs.note(run_dir, ...)`**, so they land in the run's
  `summary.md` and in the block printed at the end of the stage.
- **No participant-level data in git.** Notebooks are jupytext percent-format `.py` files
  only; `.gitignore` blocks `*.ipynb`, `*.parquet`, `*.csv`, `*.tsv`, `data/`, `runs/`,
  `.ipynb_checkpoints/`, `build/`. Every output goes under `RUNS_DIR` (the workspace
  bucket mount), never into the clone.
- **The Workbench clone is pull-only** (`make setup` disables push and blocks commits).
  Make changes locally, test, commit and push; the user runs `git pull && make …` on the
  VM and pastes back masked output.
- **Can't run locally.** The CDR is only reachable from the Workbench. Locally, test pure
  functions and SQL building with BigQuery faked (`make test`).
- **BigQuery, not Spark.** Every query goes through `kit.aou.guarded_query`: a hard cap
  of `max_tb` via `maximum_bytes_billed` (a query over it fails uncharged), after a
  printed dry-run estimate. Join to cohort CTEs rather than `IN (SELECT …)`; pass lists as
  array parameters (the CDR is read-only); on tables clustered by person_id (e.g.
  `heart_rate_intraday`) filter with `person_id IN UNNEST(@pids)`, not a join, so only
  those persons' blocks are read. Only cohort-sized rows come into pandas.
- **Notebook parameter cells** take one assignment per line with no inline comments
  (papermill skips lines it can't parse); put comments on their own lines.
- **Derived-table versions are never overwritten.** A new definition is a new version.
- **Copied code** keeps a provenance line naming the source repo, file and commit.
