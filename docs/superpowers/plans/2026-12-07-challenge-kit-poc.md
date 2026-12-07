# Challenge Kit Proof of Concept Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new repo, `rapid-challenge-kit`, whose `make` targets build the wearables challenge's derived tables (train, then holdout), run a fake team submission (the personal-baseline heuristic), and score it, all inside one All of Us Workbench workspace on V9, with the V8 cutoff standing in for V10.

**Architecture:** Generic helpers in `kit/` (BigQuery, masking, run folders, notebook runner, output validator). Wearables logic in `challenges/wearables/` as plain, locally testable functions. SQL only pulls cohort-sized rows. Prediction dates, labels, features and metrics are computed in pandas. Three jupytext percent-format notebooks hold the narrative and call those functions. `make` runs them headlessly with papermill, and each run gets its own folder in the workspace bucket.

**Tech Stack:** Python ≥ 3.10, pandas, pyarrow, scikit-learn, google-cloud-bigquery (VM only), jupytext, papermill, pytest, sqlglot (tests), uv locally.

**Spec:** `docs/superpowers/specs/2026-12-07-challenge-kit-poc-design.md`

## Global Constraints

- Nothing leaves the Workbench. The user pastes reports and errors back during development, so every count printed or written by a notebook or report goes through `kit.egress.cell` (1–19 → `<20`, 0 stays 0). No percentage, ratio or difference computed from a masked count.
- No participant-level data in git: no `.ipynb` files, Parquet, CSV or TSV files, logs, or figures in the repo tree. `.gitignore` blocks `*.ipynb`, `*.parquet`, `*.csv`, `*.tsv`, `data/`, `runs/`.
- Outputs go only under `RUNS_DIR` (a folder in the workspace bucket mount, `$HOME/workspace/<bucket>/...`), never into the clone.
- The VM clone is pull-only: `make setup` disables push and installs a pre-commit hook that refuses commits.
- BigQuery, not Spark. Every query goes through `kit.aou.guarded_query` (dry run first, refuse over `max_tb`, default 1.0 TB per query). The CDR is read-only, so lists go in as array query parameters.
- Code copied from `rapid-challenges` keeps a provenance line: `Copied from rapid-challenges <path> (commit 01dba90).`
- Cutoff default `2023-10-01`. Prediction date: a day after the first diagnosis with ≥ 14 Fitbit days in the 30 days before it (days d−30 … d−1). Label: an episode starts on days d … d+29. Episode: ED or inpatient visit starts ≤ 7 days apart, with inpatient counting only as part of a stay (the audits' `--ip-overnight` rule). Cohort: Mondo `MONDO:0007179` subtree, flags `orphanet_rare,gard_rare,nord_rare,mondo_rare`, exact SNOMED mapping, OMOP descendants, Mondo release `2026-06-02`. A Fitbit day is a day with a daily-summary row.
- A derived-table version folder is never overwritten.

## Review Focus

1. **A prediction date with no usable baseline window** (a person who just started wearing, or missing heart rate). Expect finite features and a finite probability, never NaN. Pinned in Task 6.
2. **Train dates near the cutoff.** Expect no train prediction date after cutoff − 30 days, and no train row (episode, diagnosis, wear day) on or after the cutoff. Pinned in Task 4.
3. **Re-running a derive with an existing version name.** Expect a refusal before any query runs, and the existing folder left untouched. Pinned in Tasks 2 and 5.
4. **A predictions table with duplicate keys, string or timestamp dates, or NaN probabilities.** Expect the validator to normalise date types, and to reject duplicates and NaN probabilities with a message listing each problem. Pinned in Task 7.
5. **Small subgroups in the score report** (a disease with < 20 persons or < 20 positives). Expect counts shown as `<20` and no AUPRC for that row. Pinned in Task 7.

---

### Task 1: Create the repo and copy the shared helpers

**Files:**
- Create (new repo at `~/Documents/projects/tislab/rapid/rapid-challenge-kit`): `pyproject.toml`, `.gitignore`, `README.md` (stub: one paragraph plus "see docs/"), `kit/__init__.py`, `kit/aou.py`, `kit/egress.py`, `challenges/__init__.py`, `challenges/wearables/__init__.py`, `tests/test_egress.py`, `tests/test_aou.py`
- Move: the spec and this plan from `rapid-challenges/docs/superpowers/` to the same paths in the new repo (`git rm` them in `rapid-challenges`, and leave a one-line pointer in that repo's README)

**Interfaces:**
- Produces: `kit.aou.workspace_env() -> tuple[str, str]`, `bq_client(billing: str)`, `query(client, sql: str, params: dict | None = None) -> pd.DataFrame`, `dry_run_bytes(client, sql, params=None) -> int`, `download_cached(version: str, filename: str, cache_dir: Path) -> Path`, plus new `guarded_query(client, sql: str, params: dict | None = None, *, max_tb: float = 1.0) -> pd.DataFrame`. `kit.egress.EGRESS_FLOOR = 20`, `cell(n, floor=20) -> str`, `mask_counts(df, cols, floor=20) -> pd.DataFrame`.

- [ ] **Step 1: Create the GitHub repo and clone it**

Run: `gh repo create oneilsh/rapid-challenge-kit --public --description "RAPID challenge organizer kit for the All of Us Workbench (proof of concept)" --clone` from `~/Documents/projects/tislab/rapid/`.
Expected: the repo exists and the clone is empty.

- [ ] **Step 2: Scaffold the project**

`pyproject.toml`: project name `rapid-challenge-kit`, `requires-python = ">=3.10"`, dependencies `pandas`, `pyarrow`, `scikit-learn`, build backend setuptools with packages `kit*` and `challenges*` (installable with `pip install --user -e .` on the VM). Dev group: `pytest`, `sqlglot`, `jupytext`, `papermill`, `ipykernel`. `[tool.pytest.ini_options] testpaths = ["tests"]`. `.gitignore`: as in Global Constraints, plus `.workspace_env`, `__pycache__/`, `.venv/`.

- [ ] **Step 3: Copy `aou.py`, `egress.py` and `test_egress.py`** from `rapid-challenges/rapidaudit/` and `tests/`, renaming imports to `kit.*` and adding the provenance line to each module docstring.

- [ ] **Step 4: Write the failing test for `guarded_query`**

```python
def test_guarded_query_refuses_over_budget(monkeypatch):
    monkeypatch.setattr(aou, "dry_run_bytes", lambda c, s, p=None: int(2.5e12))
    monkeypatch.setattr(aou, "query", lambda c, s, p=None: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="2.50 TB"):
        aou.guarded_query(object(), "SELECT 1", max_tb=1.0)

def test_guarded_query_runs_under_budget(monkeypatch):
    monkeypatch.setattr(aou, "dry_run_bytes", lambda c, s, p=None: int(1e9))
    monkeypatch.setattr(aou, "query", lambda c, s, p=None: pd.DataFrame({"x": [1]}))
    assert aou.guarded_query(object(), "SELECT 1")["x"].tolist() == [1]
```

- [ ] **Step 5: Run `uv run pytest tests/test_aou.py -v`.** Expected: FAIL (no `guarded_query`).

- [ ] **Step 6: Implement `guarded_query`** in `kit/aou.py`. It prints `[bq] dry run: X.XX TB` to stderr, raises `SystemExit` naming the size if it's over `max_tb`, and otherwise calls `query`.

- [ ] **Step 7: Run `uv run pytest -v`.** Expected: all pass.

- [ ] **Step 8: Commit and push** (`git add -A && git commit -m "Scaffold kit: copied BigQuery and egress helpers, guarded_query" && git push -u origin main`). Commit the spec and plan move in `rapid-challenges` too.

---

### Task 2: Run folders, version folders and the notebook runner

**Files:**
- Create: `kit/runs.py`, `kit/notebooks.py`, `tests/test_runs.py`, `tests/test_notebooks.py`, `tests/fixtures/hello_nb.py` (a percent-format notebook: a `parameters`-tagged cell `name = "x"`, and a cell that writes `Path(out) / f"{name}.txt"`)

**Interfaces:**
- Produces:
  - `kit.runs.git_state(repo: Path) -> dict`, with keys `commit` (short sha) and `dirty` (bool).
  - `new_run(runs_dir: Path, stage: str, params: dict, repo: Path) -> Path`. Creates `runs_dir/runs/<stage>/<YYYYmmdd-HHMMSS>-<sha>/` and writes `run.json` with `stage`, `params`, `commit`, `dirty`, `started`, and `versions` (python, pandas, pyarrow, sklearn).
  - `finish_run(run_dir: Path, status: str) -> None`. Adds `finished` and `status` to `run.json`.
  - `new_version_dir(base: Path, version: str) -> Path`. Raises `FileExistsError` if `base/version` exists, otherwise creates it.
  - `write_manifest(d: Path, data: dict) -> None` and `read_manifest(d: Path) -> dict`, both on `manifest.json`.
  - `kit.notebooks.run_notebook(src: Path, run_dir: Path, params: dict) -> Path`. Converts with jupytext to `run_dir/<stem>.ipynb`, executes it in place with papermill (kernel `python3`, `cwd=run_dir`), and returns the path.
  - `kit.notebooks.main(argv) -> int`. CLI: `python -m kit.notebooks --stage S --notebook P [--require-clean] [-p key=value ...]`, reading `RUNS_DIR` from the environment. It calls `new_run`, then `run_notebook` with params plus `run_dir`, then `finish_run` with `ok` or `failed`. It exits non-zero on failure and prints the run folder.

- [ ] **Step 1: Write failing tests**

```python
def test_new_version_dir_refuses_existing(tmp_path):
    runs.new_version_dir(tmp_path, "v1")
    (tmp_path / "v1" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        runs.new_version_dir(tmp_path, "v1")
    assert (tmp_path / "v1" / "keep.txt").read_text() == "x"

def test_new_run_writes_manifest(tmp_path):   # repo = a tmp git repo with one commit
    d = runs.new_run(tmp_path, "derive", {"side": "train"}, repo)
    m = json.loads((d / "run.json").read_text())
    assert d.parent == tmp_path / "runs" / "derive"
    assert m["params"] == {"side": "train"} and m["dirty"] is False and len(m["commit"]) >= 7

def test_require_clean_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "git_state", lambda repo: {"commit": "abc1234", "dirty": True})
    assert notebooks.main(["--stage", "score", "--notebook", str(FIXTURE), "--require-clean"]) != 0

def test_run_notebook_passes_params(tmp_path):   # skip if papermill/ipykernel missing
    nb = notebooks.run_notebook(FIXTURE, tmp_path, {"name": "hi", "out": str(tmp_path)})
    assert nb.suffix == ".ipynb" and (tmp_path / "hi.txt").exists()
```

- [ ] **Step 2: Run `uv run pytest tests/test_runs.py tests/test_notebooks.py -v`.** Expected: FAIL (modules missing).
- [ ] **Step 3: Implement `kit/runs.py` and `kit/notebooks.py`** to the interfaces above. `git_state` uses `git rev-parse --short HEAD` and `git status --porcelain`.
- [ ] **Step 4: Run the same tests.** Expected: PASS.
- [ ] **Step 5: Commit** ("Run folders, immutable version folders, headless notebook runner").

---

### Task 3: Cohort map and SQL

**Files:**
- Create: `challenges/wearables/cohort.py` (copied), `challenges/wearables/mondo_to_omop_mapping.py` (copied verbatim, with its provenance kept and extended), `challenges/wearables/sql.py`, `tests/test_cohort.py` (copied and trimmed from `rapid-challenges/tests/test_wearables_rare.py`: only the tests of the copied functions), `tests/test_mondo_to_omop_mapping.py` (copied), `tests/test_sql.py`

**Interfaces:**
- Consumes: `kit.aou.query` and `download_cached`.
- Produces:
  - `cohort.SOURCE_FLAGS`.
  - `cohort.AUTOIMMUNE = {"roots": ["MONDO:0007179"], "flags": ["orphanet_rare", "gard_rare", "nord_rare", "mondo_rare"], "exact": True}`.
  - `cohort.build_rare_map(client, cdr, *, flags, roots, exact, mondo_version, cache_dir) -> SimpleNamespace(rmap, names, review, adj)`. Copied with its helpers (`subtree`, `candidate_nodes`, `exact_snomed_mapping`, `mapping_review`, `rare_concept_map`). Its queries go through `guarded_query`.
  - `sql.FITBIT_DAILY = (("activity_summary", ("date",)), ("heart_rate_summary", ("date",)), ("sleep_daily_summary", ("sleep_date", "date")))`.
  - `sql.wear_union_sql(cdr, columns_by_table: dict) -> str`.
  - `sql.cohort_ctes(cdr, wear_sql) -> str`. A WITH clause built from the audits' `timing_ctes` (with descendants), plus the `events_ctes` episode logic with no site join, restricted to the pooled `ALL` row, so episodes are per person. Params: `@mondo`, `@cid`, `@min_dx_dates` (1), `@washout` (7), `@ip_overnight` (TRUE).
  - Selects:
    - `sql.DX_SELECT` returns person_id, mondo_id, first_dx.
    - `sql.WEAR_SELECT` returns person_id, d, distinct over daily tables.
    - `sql.EPISODES_SELECT` returns person_id, episode_start, is_ed, is_inpatient, with episodes that are neither dropped.
    - `sql.DATA_END_SELECT` returns `data_end`: the max `visit_start_date` across `visit_occurrence` that is ≤ `CURRENT_DATE()`.
  - `sql.cohort_params(rmap) -> dict`.

- [ ] **Step 1: Copy the cohort code and its tests**, with provenance lines (`audits/wearables_rare.py`, `rapidaudit/mondo_to_omop_mapping.py`, commit 01dba90). Run `uv run pytest tests/test_cohort.py tests/test_mondo_to_omop_mapping.py -v`. Expected: PASS.
- [ ] **Step 2: Write the failing SQL tests**

```python
@pytest.mark.parametrize("select", ["DX_SELECT", "WEAR_SELECT", "EPISODES_SELECT"])
def test_selects_parse_as_bigquery(select):
    cols = {"activity_summary": {"date"}, "heart_rate_summary": {"date"}}
    ctes = sql.cohort_ctes("p.ds", sql.wear_union_sql("p.ds", cols))
    sqlglot.parse_one(ctes + getattr(sql, select), read="bigquery")

def test_episodes_use_stay_rule_and_pooled_row():
    ctes = sql.cohort_ctes("p.ds", "SELECT 1")
    assert "@ip_overnight" in ctes and "'ALL'" in sql.EPISODES_SELECT

def test_cohort_params_types():
    rmap = pd.DataFrame({"mondo_id": ["MONDO:1"], "standard_concept_id": [42]})
    p = sql.cohort_params(rmap)
    assert p["cid"] == ("INT64", [42]) and p["ip_overnight"] == ("BOOL", True)
```

- [ ] **Step 3: Run `uv run pytest tests/test_sql.py -v`.** Expected: FAIL.
- [ ] **Step 4: Implement `sql.py`.** Port the CTEs, keeping the audits' JOIN-to-cohort filter (BigQuery rejects the correlated `IN` form).
- [ ] **Step 5: Run `uv run pytest -v`.** Expected: PASS.
- [ ] **Step 6: Commit** ("Wearables cohort map and SQL (ported from the events audit)").

---

### Task 4: Prediction dates, labels and the split

**Files:**
- Create: `challenges/wearables/derive.py` (pure part), `tests/test_derive.py`

**Interfaces:**
- Produces:
  - Constants `CUTOFF = "2023-10-01"`, `MIN_WEAR = 14`, `LOOKBACK = 30`, `HORIZON = 30`.
  - `Raw` (a dataclass) with fields:
    - `dx`: person_id, mondo_id, disease_name, first_dx
    - `wear`: person_id, d
    - `episodes`: person_id, episode_start, is_ed, is_inpatient
    - `data_end: date`
  - `prediction_dates(wear, first_dx: pd.Series, start: date | None, end: date) -> DataFrame[person_id, prediction_date, wear_days_30]`. `first_dx` is indexed by person_id.
  - `add_labels(pred, episodes) -> pred + label` (int 0/1).
  - `train_tables(raw: Raw, cutoff: date) -> dict[str, DataFrame]`, with keys `cohort`, `diseases`, `episodes`, `prediction_dates`, `labels`.
  - `holdout_tables(raw: Raw, cutoff: date) -> dict`, with the same keys except `episodes`. Holdout `cohort` adds `known`. Holdout `labels` adds `wear_days_30`.
  - All dates are `datetime.date` and `person_id` is int64.
- Rules:
  - **Train side:**
    - Rows dated before the cutoff only (`dx`, `wear` and `episodes`).
    - A person is in the train cohort if they have a first diagnosis and a wear day before the cutoff.
    - Prediction dates run up to `cutoff − 30` days, so `d + 29 < cutoff`.
  - **Holdout side:**
    - All persons and all rows.
    - Prediction dates run from `cutoff` to `data_end − 29`.
    - `known` = first diagnosis and first wear day both before the cutoff.
  - **Both sides:**
    - A prediction date is strictly after the pooled first diagnosis (the earliest across diseases).
    - `wear_days_30` counts wear days in d−30 … d−1.
    - Dates inside an ongoing episode are kept. Say so in `docs/derived-tables.md` (Task 8).
    - The spec's holdout `site` column is left out, because the proof-of-concept scoring doesn't use it.

- [ ] **Step 1: Write failing tests** on a synthetic `Raw`:
  - Person 1: first diagnosis 2023-01-01; wears daily 2023-01-01 … 2024-03-01; episodes on 2023-06-15 and 2023-10-20.
  - Person 2: first diagnosis 2023-11-01; wears daily from 2023-11-01.
  - `data_end` 2024-03-31.

```python
def test_prediction_dates_need_14_of_30():
    # Person 1, first day with 14 wear days in d-30..d-1 is 2023-01-15
    assert pred_p1["prediction_date"].min() == date(2023, 1, 15)

def test_label_window_is_d_through_d_plus_29():
    lab = derive.add_labels(pred, raw.episodes).set_index(["person_id", "prediction_date"])["label"]
    assert lab[(1, date(2023, 5, 17))] == 1 and lab[(1, date(2023, 5, 16))] == 0   # 2023-06-15 - 29
    assert lab[(1, date(2023, 6, 15))] == 1 and lab[(1, date(2023, 6, 16))] == 0

def test_train_side_never_looks_past_cutoff():
    t = derive.train_tables(raw, date(2023, 10, 1))
    assert t["prediction_dates"]["prediction_date"].max() <= date(2023, 9, 1)
    assert t["episodes"]["episode_start"].max() < date(2023, 10, 1)
    assert set(t["cohort"]["person_id"]) == {1}          # person 2 is new after the cutoff

def test_holdout_side_has_new_persons_and_known_flag():
    h = derive.holdout_tables(raw, date(2023, 10, 1))
    assert h["cohort"].set_index("person_id")["known"].to_dict() == {1: True, 2: False}
    assert h["prediction_dates"]["prediction_date"].min() >= date(2023, 10, 1)
    assert h["prediction_dates"]["prediction_date"].max() <= date(2024, 3, 2)   # data_end - 29
```

- [ ] **Step 2: Run `uv run pytest tests/test_derive.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement.** For each person, build a daily 0/1 wear series from first diagnosis − 30 to `end`. A rolling 30-day sum shifted by one day gives `wear_days_30`. Labels come from a per-person `searchsorted` of the episode starts.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** ("Derived-table logic: prediction dates, labels, train/holdout split").

---

### Task 5: The derive step and notebook 01

**Files:**
- Modify: `challenges/wearables/derive.py` (add the BigQuery part)
- Create: `challenges/wearables/notebooks/01_derive.py`, `tests/test_derive_build.py`

**Interfaces:**
- Consumes: `cohort.build_rare_map`, the `sql.*` selects, `guarded_query`, `kit.runs.new_version_dir`, `write_manifest` and `read_manifest`, and Task 4's functions.
- Produces:
  - `fetch_raw(client, cdr, *, mondo_version, cache_dir, max_tb, limit_persons: int | None = None) -> Raw`. `limit_persons` keeps the lowest N person_ids, for smoke runs.
  - `build_side(client, cdr, *, side: str, cutoff: date, runs_dir: Path, version: str, train_version: str | None = None, limit_persons=None, max_tb=1.0, mondo_version="2026-06-02", cache_dir: Path) -> Path`. The steps:
    1. Train side → `runs_dir/challenge/derived/<cdr dataset>/<version>/`. Holdout side → `runs_dir/organizer/derived/<cdr dataset>/<version>/`.
    2. Calls `new_version_dir` before any query.
    3. Holdout requires `train_version` and checks that its manifest exists and that its cutoff matches.
    4. Writes one `<table>.parquet` per table and `manifest.json` (side, cutoff, cdr, version, train_version, commit, the rule constants, Mondo version, created).
    5. Returns the folder.
  - `summary_lines(tables: dict) -> list[str]`: masked row and person counts per table, for the notebook to print.
- Notebook `01_derive.py` parameters: `side="train"`, `version=""`, `train_version=""`, `cutoff="2023-10-01"`, `limit_persons=0` (0 means no limit), `max_tb=1.0`, `runs_dir=""` (default: the `RUNS_DIR` environment variable), `run_dir=""`. It prints `summary_lines` only, with no table heads.

- [ ] **Step 1: Write failing tests** using a fake `guarded_query` that returns the Task 4 synthetic frames per select (match on the select text), modelled on `rapid-challenges/tests/test_wearables_rare.py::_run_fake_main`.

```python
def test_build_train_writes_tables_and_manifest(tmp_path, fake_bq):
    d = derive.build_side(fake_bq, "p.ds", side="train", cutoff=date(2023, 10, 1),
                          runs_dir=tmp_path, version="t1", cache_dir=tmp_path)
    assert d == tmp_path / "challenge" / "derived" / "ds" / "t1"
    assert {p.name for p in d.glob("*.parquet")} == {"cohort.parquet", "diseases.parquet",
            "episodes.parquet", "prediction_dates.parquet", "labels.parquet"}
    assert read_manifest(d)["cutoff"] == "2023-10-01"

def test_existing_version_refused_before_querying(tmp_path, fake_bq):
    (tmp_path / "challenge" / "derived" / "ds" / "t1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        derive.build_side(...same args...)
    assert fake_bq.calls == 0

def test_holdout_requires_matching_train_version(tmp_path, fake_bq):
    with pytest.raises(SystemExit, match="train_version"):
        derive.build_side(fake_bq, "p.ds", side="holdout", ..., version="h1")

def test_summary_lines_mask_small_counts():
    assert "<20" in "\n".join(derive.summary_lines({"cohort": small_cohort_of_3}))
```

- [ ] **Step 2: Run `uv run pytest tests/test_derive_build.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `fetch_raw`, `build_side`, `summary_lines` and the notebook.** The notebook's first code cell is the `parameters` cell. Later cells call `workspace_env`, `bq_client` and `build_side`, then print the folder and `summary_lines`.
- [ ] **Step 4: Run `uv run pytest -v`, and run `uv run jupytext --to ipynb --output /tmp/x.ipynb challenges/wearables/notebooks/01_derive.py`.** Expected: PASS, and the conversion succeeds.
- [ ] **Step 5: Commit** ("Derive step: versioned Parquet tables, notebook 01").

---

### Task 6: The baseline submission and notebook 02

**Files:**
- Create: `challenges/wearables/baseline.py`, `challenges/wearables/notebooks/02_baseline_submission.py`, `challenges/wearables/submission/requirements.txt` (`pandas`, `pyarrow`, `scikit-learn`), `challenges/wearables/submission/declaration.json` (`{"combination": "wearables", "vm": "n1-standard-4", "gpu": null, "expected_runtime_min": 30, "memory_gb": 15}`), `tests/test_baseline.py`

**Interfaces:**
- Consumes: `guarded_query`, and `sql.FITBIT_DAILY` for discovering columns.
- Produces:
  - `RHR_CANDIDATES = (("activity_summary", "resting_heart_rate"), ("heart_rate_summary", "resting_heart_rate"))`.
  - `daily_sql(cdr, rhr: tuple | None) -> str`. Returns person_id, d, steps, rhr; rhr is NULL when `rhr` is None. Persons come in via `@pids ARRAY<INT64>` and are joined, not filtered with `IN`.
  - `find_rhr(client, cdr) -> tuple | None`. Uses INFORMATION_SCHEMA and prints which column it chose, or "steps only".
  - `fetch_daily(client, cdr, person_ids, max_tb) -> DataFrame`.
  - `features(daily, dates) -> DataFrame[person_id, prediction_date, rhr_delta, steps_delta]`. The week is d−7 … d−1 and the baseline is d−67 … d−8. Each delta is (week mean − baseline mean) / baseline sd. A delta is 0.0 when the week has < 3 days, the baseline has < 14 days, or the sd is 0. It is never NaN.
  - `fit(feats, labels) -> sklearn LogisticRegression` on [rhr_delta, steps_delta].
  - `save_model(model, d: Path, meta: dict)` and `load_model(d) -> (model, meta)`, using `model.json` with coefficients, intercept and meta. No pickle.
  - `predict(model, feats) -> DataFrame[person_id, prediction_date, probability]`.
- Notebook `02_baseline_submission.py` parameters: `mode="predict"` (`"train"` or `"predict"`), `derived=""` (train version folder), `model_dir=""`, `prediction_dates=""`, `output=""`, `cdr=""` (default from `workspace_env`), `max_tb=1.0`, `run_dir=""`.
  - Train mode reads `derived/labels.parquet`, fits, and saves to `model_dir`.
  - Predict mode reads `prediction_dates`, loads the model, and writes `output`.
  - It only ever reads Fitbit rows dated before each prediction date, which the feature windows guarantee.

- [ ] **Step 1: Write failing tests**

```python
def test_features_use_only_past_days():
    daily = make_daily(person=1, start=date(2023, 1, 1), days=120, steps=1000)
    daily.loc[daily.d >= date(2023, 4, 1), "steps"] = 99999          # the day itself and after
    f = baseline.features(daily, pd.DataFrame({"person_id": [1], "prediction_date": [date(2023, 4, 1)]}))
    assert f["steps_delta"].iloc[0] == 0.0

def test_features_never_nan_without_history():
    f = baseline.features(make_daily(1, date(2023, 1, 1), 5, 1000), dates_on(1, date(2023, 1, 6)))
    assert f[["rhr_delta", "steps_delta"]].notna().all().all()

def test_model_round_trip(tmp_path):
    m = baseline.fit(feats, labels); baseline.save_model(m, tmp_path, {"rhr": None})
    m2, meta = baseline.load_model(tmp_path)
    assert np.allclose(baseline.predict(m, feats)["probability"], baseline.predict(m2, feats)["probability"])

def test_daily_sql_parses_with_and_without_rhr():
    for rhr in (None, ("activity_summary", "resting_heart_rate")):
        sqlglot.parse_one(baseline.daily_sql("p.ds", rhr), read="bigquery")
```

- [ ] **Step 2: Run `uv run pytest tests/test_baseline.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `baseline.py` and the notebook.**
- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.
- [ ] **Step 5: Commit** ("Baseline submission: heuristic features, logistic calibration, notebook 02").

---

### Task 7: Validator, scoring and notebook 03

**Files:**
- Create: `kit/validate.py`, `challenges/wearables/score.py`, `challenges/wearables/notebooks/03_score.py`, `tests/test_validate.py`, `tests/test_score.py`

**Interfaces:**
- Consumes: `kit.notebooks.run_notebook`, `kit.egress.cell`, and the holdout `labels`, `prediction_dates`, `cohort` and `diseases` tables.
- Produces:
  - `kit.validate.PRED_COLUMNS = ("person_id", "prediction_date", "probability")`.
  - `validate_predictions(pred, expected) -> DataFrame`. It normalizes `prediction_date` to `date` and `person_id` to int64. It raises `ValueError` listing every problem: missing columns, extra columns, duplicate keys, missing or extra keys against `expected`, null values, probabilities outside [0, 1]. Counts in the message are masked with `cell`.
  - `score.auprc(y, p) -> float` (sklearn `average_precision_score`).
  - `score.brier(y, p) -> float`.
  - `score.bootstrap_ci(df, n=1000, seed=0) -> tuple[float, float]`, resampling persons with replacement, 2.5% and 97.5%.
  - `score.score_report(pred, labels, diseases) -> str` (markdown). It contains:
    1. A header with the counts of persons, person-days and positives, masked.
    2. Pooled AUPRC with its CI.
    3. The Brier score.
    4. Rows per named disease and per wear bin (`14–20`, `21+`). A row shows AUPRC only when it has ≥ 20 persons and ≥ 20 positives; otherwise it shows `—`, with its counts masked.
  - The minimum sizes are constants `MIN_PERSONS = 20` and `MIN_POS = 20`.
- Notebook `03_score.py` parameters: `holdout=""` (holdout version folder), `submission_nb=""` (default the repo's `02_baseline_submission.py`), `model_dir=""`, `run_dir=""`, `max_tb=1.0`.
  1. It installs the submission's `requirements.txt` with `pip install --user -r`, then runs the submission in predict mode with `run_notebook`, into `run_dir/submission/`, passing the holdout `prediction_dates.parquet` and `output=run_dir/predictions.parquet`.
  2. It validates the output.
  3. It writes `run_dir/score-report.md` and prints it.

- [ ] **Step 1: Write failing tests**

```python
def test_validator_lists_every_problem():
    bad = expected.assign(probability=0.5).iloc[1:]
    bad = pd.concat([bad, bad.iloc[:1]]).assign(extra=1)
    bad.loc[bad.index[0], "probability"] = float("nan")
    with pytest.raises(ValueError) as e:
        validate.validate_predictions(bad, expected)
    msg = str(e.value)
    assert all(s in msg for s in ("extra columns", "duplicate", "missing", "null"))

def test_validator_normalises_dates():
    pred = expected.assign(probability=0.1,
                           prediction_date=pd.to_datetime(expected.prediction_date).astype(str))
    assert validate.validate_predictions(pred, expected)["prediction_date"].map(type).eq(date).all()

def test_bootstrap_is_deterministic_and_by_person():
    assert score.bootstrap_ci(df, n=200, seed=1) == score.bootstrap_ci(df, n=200, seed=1)

def test_report_masks_small_disease_rows():
    rep = score.score_report(pred, labels, diseases_with_one_small_disease)
    small_row = next(l for l in rep.splitlines() if "Small disease" in l)
    assert "<20" in small_row and "—" in small_row
```

- [ ] **Step 2: Run `uv run pytest tests/test_validate.py tests/test_score.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement both modules and the notebook.**
- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.
- [ ] **Step 5: Commit** ("Validator, scoring with person bootstrap, masked report, notebook 03").

---

### Task 8: Makefile, VM setup, scratch, smoke and docs

**Files:**
- Create: `Makefile`, `kit/setup_workspace.py` (copied from `rapid-challenges/rapidaudit/setup_workspace.py`, with provenance), `CLAUDE.md`, `README.md` (full), `docs/derived-tables.md`, `docs/submission-format.md`, `docs/workflow.md`, `tests/test_makefile.py`

**Interfaces:**
- Consumes: everything above.
- Make targets (`RUN = . .workspace_env && python3 -m kit.notebooks`):
  - `setup`:
    1. Writes `.workspace_env` via `kit/setup_workspace.py`, with optional `CDR=`. It also records `RUNS_DIR` (required on the first run; if it's missing, the target lists `~/workspace/*` and stops).
    2. Runs `git remote set-url --push origin DISABLED`.
    3. Installs `.git/hooks/pre-commit`, which prints "This Workbench clone is pull-only: make changes locally and push from there." and exits 1.
  - `deps`: `pip install --user --upgrade google-cloud-bigquery google-api-core google-cloud-core db-dtypes pyarrow scikit-learn jupytext papermill ipykernel`, then `pip install --user -e .`.
  - `test`: `uv run pytest -q` (local).
  - `derive VERSION=<name>`: stage `derive`, side train.
  - `derive-holdout VERSION=<name> TRAIN=<name>`: same stage, side holdout.
  - `baseline TRAIN=<name>`: train mode. The model goes to `RUNS_DIR/teams/baseline/model/`.
  - `score HOLDOUT=<name>`: uses `--require-clean`, with the model from `RUNS_DIR/teams/baseline/model/`.
  - `scratch`: copies `challenges/wearables/notebooks/*.py` to `RUNS_DIR/scratch/<YYYYmmdd-HHMMSS>/` and prints the path. The notebooks import `kit` and `challenges` through the editable install, so they work from anywhere.
  - `smoke`: runs derive train and holdout with `limit_persons=50` and versions `smoke-<timestamp>` under `RUNS_DIR/smoke/` (passed as the `runs_dir` parameter), then baseline, then score. It prints `SMOKE PASS` or `SMOKE FAIL: <stage> (see <run folder>)`.
  - `help`.
  - Every target that needs the bucket first checks that the folder containing `RUNS_DIR` exists, as in `rapid-challenges`.

- [ ] **Step 1: Write a failing test** that runs `make -n` for each target with dummy variables and checks the expanded commands:

```python
@pytest.mark.parametrize("target,needle", [
    ("derive VERSION=v", "--stage derive"), ("derive-holdout VERSION=h TRAIN=v", "side=holdout"),
    ("score HOLDOUT=h", "--require-clean"), ("setup RUNS_DIR=/tmp/x", "set-url --push origin DISABLED")])
def test_make_targets_expand(target, needle):
    out = subprocess.run(["make", "-n", *target.split()], capture_output=True, text=True, cwd=ROOT)
    assert needle in out.stdout
```

- [ ] **Step 2: Run `uv run pytest tests/test_makefile.py -v`.** Expected: FAIL.
- [ ] **Step 3: Write the Makefile and copy `setup_workspace.py`.**
- [ ] **Step 4: Run `uv run pytest -v`.** Expected: PASS.
- [ ] **Step 5: Write the docs.**
  - `README.md`: what the repo is, the loop (edit locally → push → `git pull` on the VM → `make …` → paste masked output back), and the first-time VM steps (`make setup RUNS_DIR=…`, `make deps`, `make smoke`).
  - `CLAUDE.md`: the Global Constraints above as rules, plus "can't run locally: the user runs `make` on the Workbench and pastes back masked output".
  - `docs/derived-tables.md`: every table, its columns and side, the definitions from Global Constraints, that dates inside an ongoing episode are kept, the folder layout, and version immutability.
  - `docs/submission-format.md`: the notebook parameters, `requirements.txt`, `declaration.json`, the output columns, and the validator's rules.
  - `docs/workflow.md`: pull-only clone, run folders and `run.json`, scratch copies, smoke.
- [ ] **Step 6: Commit and push** ("Makefile, pull-only VM setup, scratch and smoke targets, docs").

---

### Task 9: First run on the Workbench (the user, guided)

No code. This is a checklist for the user, in the order to run it; each step's output is pasted back.

- [ ] On the VM: `git clone https://github.com/oneilsh/rapid-challenge-kit && cd rapid-challenge-kit && make setup RUNS_DIR=~/workspace/<bucket>/rapid && make deps`
- [ ] `make smoke`. Expected: `SMOKE PASS`. If it fails, paste the failing stage's last 40 log lines. Fix locally, push, `git pull`, and repeat.
- [ ] `make derive VERSION=poc-<date>`, then `make derive-holdout VERSION=poc-<date>-holdout TRAIN=poc-<date>`. Paste the masked summaries.
- [ ] `make baseline TRAIN=poc-<date>`, then `make score HOLDOUT=poc-<date>-holdout`. Paste `score-report.md`.
- [ ] Check that `make scratch` notebooks open in JupyterLab as notebooks (jupytext) and run.
