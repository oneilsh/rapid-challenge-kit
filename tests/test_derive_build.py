"""derive.build_side / fetch_raw with BigQuery faked, and notebook 01."""
from datetime import date, timedelta

import pandas as pd
import pytest

from challenges.wearables import cohort, derive, sql
from kit.runs import read_manifest
from tests import fakes

CUT = date(2023, 10, 1)


class FakeBQ:
    """Answers the derive queries with the test_derive example (persons 1 and 2 with
    MONDO:A), plus the fake Mondo vocabulary."""
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def __call__(self, client, q, params=None, *, max_tb=1.0):
        self.calls += 1
        if self.fail_on and self.fail_on in q:
            raise RuntimeError("boom")
        v = fakes.vocab_answer(q)
        if v is not None:
            return v
        if "heart_rate_intraday" in q:
            assert params["pids"][1] == [1, 2]
            days = [date(2023, 1, 1) + timedelta(i) for i in range(426)]
            return pd.DataFrame({"person_id": 1, "date": days, "hr_p05": 55.0,
                                 "hr_day_median": 70.0, "hr_minutes": 900})
        if "INFORMATION_SCHEMA" in q:
            return pd.DataFrame({"table_name": ["activity_summary"], "column_name": ["date"]})
        ends = lambda body: q.rstrip().endswith(body.strip())
        if ends(sql.DX_SELECT):
            assert params["limit_persons"][1] >= 0
            return pd.DataFrame({"person_id": [1, 2], "mondo_id": ["MONDO:A"] * 2,
                                 "first_dx": [date(2023, 1, 1), date(2023, 11, 1)]})
        if ends(sql.WEAR_SELECT):
            d1 = [date(2023, 1, 1) + timedelta(i) for i in range(426)]
            d2 = [date(2023, 11, 1) + timedelta(i) for i in range(152)]
            return pd.DataFrame({"person_id": [1] * len(d1) + [2] * len(d2), "d": d1 + d2})
        if ends(sql.EPISODES_SELECT):
            return pd.DataFrame({"person_id": [1, 1],
                                 "episode_start": [date(2023, 6, 15), date(2023, 10, 20)],
                                 "is_ed": [True, False], "is_inpatient": [False, True]})
        if "data_end" in q:
            return pd.DataFrame({"data_end": [date(2024, 3, 31)]})
        raise AssertionError(f"unexpected query: {q[-200:]}")


@pytest.fixture
def fake_bq(tmp_path, monkeypatch):
    bq = FakeBQ()
    files = fakes.mondo_files(tmp_path)
    monkeypatch.setattr(derive, "guarded_query", bq)
    monkeypatch.setattr(cohort, "guarded_query", bq)
    monkeypatch.setattr(cohort, "download_cached", lambda v, f, c: files[f])
    return bq


def _build(tmp_path, side="train", version="t1", **kw):
    return derive.build_side(object(), "p.ds", side=side, cutoff=CUT, runs_dir=tmp_path / "runs",
                             version=version, cache_dir=tmp_path, scope=fakes.AI_SCOPE, **kw)


def test_build_train_writes_tables_and_manifest(tmp_path, fake_bq):
    d = _build(tmp_path)
    assert d == tmp_path / "runs" / "challenge" / "derived" / "ds" / "t1"
    assert {p.name for p in d.glob("*.parquet")} == {
        "cohort.parquet", "diseases.parquet", "episodes.parquet",
        "prediction_dates.parquet", "labels.parquet", "daily_heart_rate.parquet"}
    m = read_manifest(d)
    assert m["cutoff"] == "2023-10-01" and m["side"] == "train" and m["cdr"] == "p.ds"
    dis = pd.read_parquet(d / "diseases.parquet")
    assert dis["disease_name"].tolist() == ["disease A"]
    assert pd.read_parquet(d / "labels.parquet")["prediction_date"].max() <= date(2023, 9, 1)


def test_build_holdout_goes_to_organizer_folder_and_links_train(tmp_path, fake_bq):
    _build(tmp_path)
    h = _build(tmp_path, side="holdout", version="h1", train_version="t1")
    assert h == tmp_path / "runs" / "organizer" / "derived" / "ds" / "h1"
    assert read_manifest(h)["train_version"] == "t1"
    assert set(pd.read_parquet(h / "cohort.parquet")["person_id"]) == {1, 2}


def test_existing_version_refused_before_querying(tmp_path, fake_bq):
    (tmp_path / "runs" / "challenge" / "derived" / "ds" / "t1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        _build(tmp_path)
    assert fake_bq.calls == 0


def test_holdout_requires_train_version(tmp_path, fake_bq):
    with pytest.raises(SystemExit, match="train_version"):
        _build(tmp_path, side="holdout", version="h1")
    with pytest.raises(SystemExit, match="train_version"):
        _build(tmp_path, side="holdout", version="h1", train_version="missing")
    assert fake_bq.calls == 0


def test_holdout_refuses_a_different_cutoff(tmp_path, fake_bq):
    _build(tmp_path)
    with pytest.raises(SystemExit, match="cutoff"):
        derive.build_side(object(), "p.ds", side="holdout", cutoff=date(2024, 1, 1),
                          runs_dir=tmp_path / "runs", version="h1", train_version="t1",
                          cache_dir=tmp_path, scope=fakes.AI_SCOPE)


def test_failed_build_leaves_no_version_folder(tmp_path, monkeypatch):
    bq = FakeBQ(fail_on="episode_start")
    files = fakes.mondo_files(tmp_path)
    monkeypatch.setattr(derive, "guarded_query", bq)
    monkeypatch.setattr(cohort, "guarded_query", bq)
    monkeypatch.setattr(cohort, "download_cached", lambda v, f, c: files[f])
    with pytest.raises(RuntimeError):
        _build(tmp_path)
    assert not (tmp_path / "runs" / "challenge" / "derived" / "ds" / "t1").exists()


def test_summary_lines_mask_small_counts():
    small = pd.DataFrame({"person_id": [1, 2, 3]})
    lines = derive.summary_lines({"cohort": small, "labels": small.assign(label=[0, 1, 0])})
    assert all("<20" in l for l in lines) and not any(" 3 " in l for l in lines)


def test_numeric_version_names_work(tmp_path, fake_bq):
    """make passes VERSION=20261208 as an int (the runner parses numbers)."""
    d = _build(tmp_path, version=20261208)
    assert d.name == "20261208"
    h = _build(tmp_path, side="holdout", version=20261209, train_version=20261208)
    assert h.name == "20261209"


def test_summary_lines_print_persons_for_the_cohort_only():
    """Person counts of several tables could be differenced to reveal a small group."""
    big = pd.DataFrame({"person_id": range(100), "label": [0, 1] * 50})
    lines = derive.summary_lines({"cohort": big, "labels": big, "episodes": big})
    assert sum("persons" in l for l in lines) == 1 and "persons" in lines[0]


def test_holdout_puts_what_a_submission_may_see_in_inputs(tmp_path, fake_bq):
    _build(tmp_path)
    h = _build(tmp_path, side="holdout", version="h1", train_version="t1")
    assert {p.name for p in h.glob("*.parquet")} == {"cohort.parquet", "diseases.parquet",
                                                     "labels.parquet"}
    assert {p.name for p in (h / "inputs").glob("*.parquet")} == {
        "prediction_dates.parquet", "daily_heart_rate.parquet"}
