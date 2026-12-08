"""The wearables challenge's derived tables: cohort, diseases, episodes, prediction dates
and labels, split at a cutoff into a train side (what teams get) and a holdout side
(organizers only).

Definitions (proposal, Challenge Structure):
- prediction date: a day strictly after the person's first diagnosis (earliest across
  their diseases) with >= MIN_WEAR Fitbit days in the LOOKBACK days before it (d-30..d-1);
- label: 1 if an episode starts on days d..d+HORIZON-1;
- train side: only rows dated before the cutoff; persons diagnosed and wearing before
  it; prediction dates up to cutoff - HORIZON days, so no label looks past the cutoff;
- holdout side: every person and row; prediction dates from the cutoff to
  data_end - (HORIZON - 1); `known` = diagnosed and wearing before the cutoff.
Prediction dates inside an ongoing episode are kept.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from challenges.wearables import sql
from challenges.wearables.cohort import AUTOIMMUNE, build_rare_map
from kit.aou import guarded_query
from kit.egress import cell
from kit.runs import git_state, new_version_dir, read_manifest, write_manifest

REPO = Path(__file__).resolve().parents[2]
MONDO_VERSION = "2026-06-02"

CUTOFF = "2023-10-01"
MIN_WEAR = 14
LOOKBACK = 30
HORIZON = 30
HR_COLS = ["person_id", "date", "hr_p05", "hr_day_median", "hr_minutes"]


@dataclass
class Raw:
    dx: pd.DataFrame        # person_id, mondo_id, disease_name, first_dx
    wear: pd.DataFrame      # person_id, d
    episodes: pd.DataFrame  # person_id, episode_start, is_ed, is_inpatient
    data_end: date
    daily_hr: pd.DataFrame = field(  # HR_COLS: per person-day heart rate
        default_factory=lambda: pd.DataFrame(columns=HR_COLS))


def _as_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def prediction_dates(wear: pd.DataFrame, first_dx: pd.Series, start: date | None,
                     end: date) -> pd.DataFrame:
    """(person_id, prediction_date, wear_days_30) for persons in `first_dx` (indexed by
    person_id), dates in [start, end] (start None = no lower bound)."""
    out = []
    w = wear.assign(d=pd.to_datetime(wear["d"]))
    end_ts = pd.Timestamp(end)
    for pid, days in w.groupby("person_id")["d"]:
        if pid not in first_dx.index:
            continue
        dx = pd.Timestamp(first_dx[pid])
        lo = dx + pd.Timedelta(days=1)
        if start is not None:
            lo = max(lo, pd.Timestamp(start))
        hi = min(end_ts, days.max() + pd.Timedelta(days=LOOKBACK))
        if lo > hi:
            continue
        idx = pd.date_range(min(days.min(), lo - pd.Timedelta(days=LOOKBACK)), hi, freq="D")
        worn = pd.Series(0, index=idx)
        inside = pd.DatetimeIndex(days.unique())
        worn[inside[(inside >= idx[0]) & (inside <= idx[-1])]] = 1
        n30 = worn.rolling(LOOKBACK, min_periods=1).sum().shift(1).fillna(0).astype(int)
        n30 = n30[(n30.index >= lo) & (n30 >= MIN_WEAR)]
        out.append(pd.DataFrame({"person_id": pid, "prediction_date": n30.index.date,
                                 "wear_days_30": n30.values}))
    if not out:
        return pd.DataFrame({"person_id": pd.Series(dtype="int64"),
                             "prediction_date": pd.Series(dtype=object),
                             "wear_days_30": pd.Series(dtype="int64")})
    res = pd.concat(out, ignore_index=True)
    return res.astype({"person_id": "int64", "wear_days_30": "int64"})


def add_labels(pred: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """`pred` plus `label`: 1 if one of the person's episodes starts on d..d+HORIZON-1."""
    starts = {pid: np.sort(pd.to_datetime(g).values.astype("datetime64[D]"))
              for pid, g in episodes.groupby("person_id")["episode_start"]}
    d = pd.to_datetime(pred["prediction_date"]).values.astype("datetime64[D]")
    label = np.zeros(len(pred), dtype=int)
    for pid, ix in pred.groupby("person_id").indices.items():
        s = starts.get(pid)
        if s is None or not len(s):
            continue
        k = np.searchsorted(s, d[ix], side="left")
        nxt = s[np.minimum(k, len(s) - 1)]
        label[ix] = ((k < len(s)) & (nxt <= d[ix] + np.timedelta64(HORIZON - 1, "D"))).astype(int)
    return pred.assign(label=label)


def _norm(raw: Raw) -> Raw:
    dx = raw.dx.assign(first_dx=_as_dates(raw.dx["first_dx"]))
    wear = raw.wear.assign(d=_as_dates(raw.wear["d"]))
    ep = raw.episodes.assign(episode_start=_as_dates(raw.episodes["episode_start"]))
    hr = raw.daily_hr[HR_COLS].assign(date=_as_dates(raw.daily_hr["date"]))
    for f in (dx, wear, ep, hr):
        f["person_id"] = f["person_id"].astype("int64")
    return Raw(dx=dx, wear=wear, episodes=ep, data_end=pd.Timestamp(raw.data_end).date(),
               daily_hr=hr)


def _cohort(dx: pd.DataFrame, wear: pd.DataFrame) -> pd.DataFrame:
    persons = sorted(set(dx["person_id"]) & set(wear["person_id"]))
    first_dx = dx.groupby("person_id")["first_dx"].min()
    first_fit = wear.groupby("person_id")["d"].min()
    return pd.DataFrame({"person_id": pd.Series(persons, dtype="int64"),
                         "first_dx_date": [first_dx[p] for p in persons],
                         "first_fitbit_date": [first_fit[p] for p in persons]})


def _diseases(dx: pd.DataFrame, persons) -> pd.DataFrame:
    d = dx[dx["person_id"].isin(persons)]
    return (d.rename(columns={"first_dx": "first_dx_date"})
            [["person_id", "mondo_id", "disease_name", "first_dx_date"]]
            .sort_values(["person_id", "mondo_id"]).reset_index(drop=True))


def train_tables(raw: Raw, cutoff: date) -> dict:
    raw = _norm(raw)
    dx = raw.dx[raw.dx["first_dx"] < cutoff]
    wear = raw.wear[raw.wear["d"] < cutoff]
    ep = raw.episodes[raw.episodes["episode_start"] < cutoff]
    cohort = _cohort(dx, wear)
    persons = set(cohort["person_id"])
    wear = wear[wear["person_id"].isin(persons)]
    ep = ep[ep["person_id"].isin(persons)].sort_values(["person_id", "episode_start"])
    pred = prediction_dates(wear, cohort.set_index("person_id")["first_dx_date"], None,
                            cutoff - timedelta(days=HORIZON))
    labels = add_labels(pred, ep)[["person_id", "prediction_date", "label"]]
    hr = raw.daily_hr
    hr = hr[(hr["date"] < cutoff) & hr["person_id"].isin(persons)]
    return {"cohort": cohort, "diseases": _diseases(dx, persons),
            "episodes": ep[["person_id", "episode_start", "is_ed", "is_inpatient"]]
            .reset_index(drop=True),
            "prediction_dates": pred, "labels": labels,
            "daily_heart_rate": hr.sort_values(["person_id", "date"]).reset_index(drop=True)}


def holdout_tables(raw: Raw, cutoff: date) -> dict:
    raw = _norm(raw)
    cohort = _cohort(raw.dx, raw.wear)
    cohort["known"] = ((pd.Series(cohort["first_dx_date"]) < cutoff)
                       & (pd.Series(cohort["first_fitbit_date"]) < cutoff))
    persons = set(cohort["person_id"])
    pred = prediction_dates(raw.wear[raw.wear["person_id"].isin(persons)],
                            cohort.set_index("person_id")["first_dx_date"], cutoff,
                            raw.data_end - timedelta(days=HORIZON - 1))
    labels = add_labels(pred, raw.episodes)
    hr = raw.daily_hr[raw.daily_hr["person_id"].isin(persons)]
    # inputs/ holds what a submission may see at scoring time; the rest is organizers'.
    return {"cohort": cohort, "diseases": _diseases(raw.dx, persons),
            "labels": labels[["person_id", "prediction_date", "label", "wear_days_30"]],
            "inputs/prediction_dates": pred[["person_id", "prediction_date"]],
            "inputs/daily_heart_rate": hr.sort_values(["person_id", "date"])
            .reset_index(drop=True)}


def fetch_raw(client, cdr: str, *, mondo_version: str = MONDO_VERSION, cache_dir: Path,
              max_tb: float = 1.0, limit_persons: int | None = None,
              scope: dict = AUTOIMMUNE) -> Raw:
    """Pull the cohort's diagnoses, Fitbit days and episodes (all dates) from the CDR."""
    rm = build_rare_map(client, cdr, flags=scope["flags"], roots=scope["roots"],
                        exact=scope["exact"], mondo_version=mondo_version,
                        cache_dir=Path(cache_dir))
    cols = guarded_query(client, sql.COLUMNS_SELECT.format(cdr=cdr),
                         {"tables": ("STRING", [t for t, _ in sql.FITBIT_DAILY])},
                         max_tb=max_tb)
    by_table = cols.groupby("table_name")["column_name"].apply(set).to_dict()
    ctes = sql.cohort_ctes(cdr, sql.wear_union_sql(cdr, by_table))
    params = sql.cohort_params(rm.rmap, limit_persons or 0)
    q = lambda body: guarded_query(client, ctes + body, params, max_tb=max_tb)
    dx = q(sql.DX_SELECT)
    dx["disease_name"] = dx["mondo_id"].map(lambda m: rm.names.get(m, m))
    wear = q(sql.WEAR_SELECT)
    episodes = q(sql.EPISODES_SELECT)
    pids = sorted(int(p) for p in set(dx["person_id"]))
    daily_hr = guarded_query(client, sql.DAILY_HR_SELECT.format(cdr=cdr),
                             {"pids": ("INT64", pids)}, max_tb=max_tb)
    data_end = guarded_query(client, sql.DATA_END_SELECT.format(cdr=cdr),
                             max_tb=max_tb)["data_end"].iloc[0]
    return Raw(dx=dx[["person_id", "mondo_id", "disease_name", "first_dx"]], wear=wear,
               episodes=episodes, data_end=pd.Timestamp(data_end).date(),
               daily_hr=daily_hr)


def _side_base(runs_dir: Path, side: str, cdr: str) -> Path:
    area = {"train": "challenge", "holdout": "organizer"}[side]
    return Path(runs_dir) / area / "derived" / cdr.split(".")[-1]


def build_side(client, cdr: str, *, side: str, cutoff: date, runs_dir: Path, version: str,
               train_version: str | None = None, limit_persons: int | None = None,
               max_tb: float = 1.0, mondo_version: str = MONDO_VERSION, cache_dir: Path,
               scope: dict = AUTOIMMUNE) -> Path:
    """Build one side's tables into a new version folder and return it. Train tables go
    to RUNS_DIR/challenge/derived/<cdr>/<version>/ (teams' view), holdout tables to
    RUNS_DIR/organizer/derived/<cdr>/<version>/ (organizers only). Refuses an existing
    version, and a holdout without a train version of the same cutoff, before querying;
    a failed build removes its folder."""
    version = str(version) if version is not None else ""
    train_version = str(train_version) if train_version else None
    if side not in ("train", "holdout"):
        raise SystemExit(f"side must be train or holdout, not {side!r}")
    if not version:
        raise SystemExit("version is required")
    if side == "holdout":
        if not train_version:
            raise SystemExit("a holdout build needs train_version (the train version it "
                             "extends)")
        tdir = _side_base(runs_dir, "train", cdr) / train_version
        if not (tdir / "manifest.json").exists():
            raise SystemExit(f"train_version {train_version!r} not found at {tdir}")
        if read_manifest(tdir)["cutoff"] != cutoff.isoformat():
            raise SystemExit(f"cutoff {cutoff} differs from train_version "
                             f"{train_version!r} ({read_manifest(tdir)['cutoff']})")
    d = new_version_dir(_side_base(runs_dir, side, cdr), version)
    try:
        raw = fetch_raw(client, cdr, mondo_version=mondo_version, cache_dir=cache_dir,
                        max_tb=max_tb, limit_persons=limit_persons, scope=scope)
        tables = (train_tables if side == "train" else holdout_tables)(raw, cutoff)
        for name, df in tables.items():
            path = d / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
        write_manifest(d, {
            "side": side, "version": version, "train_version": train_version,
            "cutoff": cutoff.isoformat(), "cdr": cdr, "data_end": raw.data_end.isoformat(),
            "commit": git_state(REPO)["commit"], "mondo_version": mondo_version,
            "scope": scope, "limit_persons": limit_persons,
            "rules": {"min_wear": MIN_WEAR, "lookback": LOOKBACK, "horizon": HORIZON,
                      "washout": 7, "ip_overnight": True},
            "tables": sorted(tables), "created": datetime.now().isoformat(timespec="seconds")})
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return d


def summary_lines(tables: dict) -> list[str]:
    """Masked counts per table, for printing: rows (and positives for labels), and persons
    for the cohort only (person counts of several tables could be differenced)."""
    lines = []
    for name, df in tables.items():
        line = f"{name}: {cell(len(df))} rows"
        if name == "cohort":
            line += f", {cell(df['person_id'].nunique())} persons"
        if "label" in df.columns:
            line += f", {cell(int(df['label'].sum()))} positive"
        lines.append(line)
    return lines
