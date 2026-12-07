# CLAUDE.md

Organizer kit for RAPID challenges on the All of Us Workbench. See README.md and docs/.

## Rules

- **Nothing leaves the Workbench** except what the user pastes back while developing.
  Every count a notebook prints or a report writes goes through `kit.egress.cell`
  (1–19 → `<20`, 0 stays 0). Never print a percentage, ratio or difference computed from
  a masked count, and never print table heads or person-level rows. Where rows split a
  total (e.g. wear bins), a masked part hides its siblings' counts.
- **No participant-level data in git.** Notebooks are jupytext percent-format `.py` files
  only; `.gitignore` blocks `*.ipynb`, `*.parquet`, `*.csv`, `*.tsv`, `data/`, `runs/`.
  Every output goes under `RUNS_DIR` (the workspace bucket mount), never into the clone.
- **The Workbench clone is pull-only** (`make setup` disables push and blocks commits).
  Make changes locally, test, commit and push; the user runs `git pull && make …` on the
  VM and pastes back masked output.
- **Can't run locally.** The CDR is only reachable from the Workbench. Locally, test pure
  functions and SQL building with BigQuery faked (`make test`).
- **BigQuery, not Spark.** Every query goes through `kit.aou.guarded_query` (dry run,
  refuse over `max_tb`). Join to cohort CTEs rather than `IN (SELECT …)`; pass lists as
  array parameters (the CDR is read-only); only cohort-sized rows come into pandas.
- **Derived-table versions are never overwritten.** A new definition is a new version.
- **Copied code** keeps a provenance line naming the source repo, file and commit.
