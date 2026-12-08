"""challenges.wearables.baseline: personal-baseline features, calibration, model files."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from challenges.wearables import baseline


def make_daily(person, start, days, steps=None, rhr=None):
    """`days` consecutive days; steps alternate 900 / 1100 (mean 1000, sd 100) unless
    given; rhr likewise 59 / 61 unless given (None = no heart-rate data)."""
    d = [start + timedelta(i) for i in range(days)]
    alt = np.array([-1, 1] * (days // 2 + 1))[:days]
    st = 1000 + 100 * alt if steps is None else np.full(days, steps)
    hr = 60 + alt if rhr is None else (np.full(days, np.nan) if rhr is False else np.full(days, rhr))
    return pd.DataFrame({"person_id": person, "d": d, "steps": st.astype(float),
                         "rhr": hr.astype(float)})


def dates_on(person, *ds):
    return pd.DataFrame({"person_id": [person] * len(ds), "prediction_date": list(ds)})


def test_features_use_only_past_days():
    daily = make_daily(1, date(2023, 1, 1), 120)
    daily.loc[daily.d >= date(2023, 4, 1), ["steps", "rhr"]] = 99999   # the day itself and after
    f = baseline.features(daily, dates_on(1, date(2023, 4, 1)))
    assert abs(f["steps_delta"].iloc[0]) < 1 and abs(f["rhr_delta"].iloc[0]) < 1


def test_features_see_a_drop_in_steps_last_week():
    daily = make_daily(1, date(2023, 1, 1), 120)
    daily.loc[daily.d >= date(2023, 3, 25), "steps"] = 300.0        # d-7 .. d-1 of 2023-04-01
    f = baseline.features(daily, dates_on(1, date(2023, 4, 1)))
    assert f["steps_delta"].iloc[0] < -5


def test_features_never_nan_without_history():
    f = baseline.features(make_daily(1, date(2023, 1, 1), 5, rhr=False),
                          dates_on(1, date(2023, 1, 6), date(2023, 6, 1)))
    assert f[["rhr_delta", "steps_delta"]].notna().all().all()
    assert (f[["rhr_delta", "steps_delta"]] == 0).all().all()
    assert list(f.columns) == ["person_id", "prediction_date", "rhr_delta", "steps_delta"]


def test_features_keep_every_requested_date_in_order():
    dates = pd.concat([dates_on(2, date(2023, 3, 1)), dates_on(1, date(2023, 4, 1))])
    f = baseline.features(make_daily(1, date(2023, 1, 1), 120), dates)
    assert f[["person_id", "prediction_date"]].values.tolist() == [
        [2, date(2023, 3, 1)], [1, date(2023, 4, 1)]]


def _train_set(n=200, seed=0):
    rng = np.random.default_rng(seed)
    feats = pd.DataFrame({"person_id": np.arange(n), "prediction_date": date(2023, 5, 1),
                          "rhr_delta": rng.normal(size=n), "steps_delta": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-2 + 1.5 * feats.rhr_delta - 1.0 * feats.steps_delta)))
    labels = feats[["person_id", "prediction_date"]].assign(label=(rng.random(n) < p).astype(int))
    return feats, labels


def test_model_round_trip(tmp_path):
    feats, labels = _train_set()
    m = baseline.fit(feats, labels)
    baseline.save_model(m, tmp_path, {"rhr": None})
    m2, meta = baseline.load_model(tmp_path)
    assert meta == {"rhr": None}
    assert np.allclose(baseline.predict(m, feats)["probability"],
                       baseline.predict(m2, feats)["probability"])
    assert not list(tmp_path.glob("*.pkl"))


def test_fit_learns_the_direction_of_the_signal():
    feats, labels = _train_set(2000)
    m = baseline.fit(feats, labels)
    assert m.coef_[0][0] > 0 and m.coef_[0][1] < 0


def test_fit_with_one_class_gives_finite_probabilities():
    feats, labels = _train_set(50)
    m = baseline.fit(feats, labels.assign(label=0))
    p = baseline.predict(m, feats)["probability"]
    assert np.isfinite(p).all() and (p < 0.05).all()


def test_steps_sql_parses_and_filters_by_constant_list():
    sqlglot = pytest.importorskip("sqlglot")
    q = baseline.steps_sql("p.ds")
    sqlglot.parse_one(q, read="bigquery")
    assert "`p.ds.activity_summary`" in q and "@pids" in q


def test_daily_inputs_join_steps_and_heart_rate():
    steps = pd.DataFrame({"person_id": [1, 1], "d": [date(2023, 1, 1), date(2023, 1, 2)],
                          "steps": [1000, 2000]})
    hr = pd.DataFrame({"person_id": [1, 1], "date": [date(2023, 1, 2), date(2023, 1, 3)],
                       "hr_p05": [55.0, 56.0], "hr_day_median": [70.0, 71.0],
                       "hr_minutes": [900, 800]})
    d = baseline.daily_inputs(steps, hr).sort_values("d").reset_index(drop=True)
    assert list(d.columns) == ["person_id", "d", "steps", "rhr"]
    assert d["d"].tolist() == [date(2023, 1, 1), date(2023, 1, 2), date(2023, 1, 3)]
    assert d["rhr"].tolist()[1:] == [55.0, 56.0] and np.isnan(d["rhr"].iloc[0])
    assert np.isnan(d["steps"].iloc[2])


def test_daily_inputs_without_heart_rate():
    steps = pd.DataFrame({"person_id": [1], "d": [date(2023, 1, 1)], "steps": [1000]})
    hr = pd.DataFrame(columns=["person_id", "date", "hr_p05", "hr_day_median", "hr_minutes"])
    d = baseline.daily_inputs(steps, hr)
    assert len(d) == 1 and np.isnan(d["rhr"].iloc[0])


def test_features_accept_nullable_bigquery_types():
    """BigQuery's to_dataframe gives Int64 / Float64 with <NA>; reindexing adds more."""
    daily = make_daily(1, date(2023, 1, 1), 120)
    daily["steps"] = daily["steps"].round().astype("Int64")
    daily["rhr"] = daily["rhr"].astype("Float64")
    daily.loc[daily.index[:10], "steps"] = pd.NA
    daily.loc[daily.index[:10], "rhr"] = pd.NA
    f = baseline.features(daily, dates_on(1, date(2023, 4, 1)))
    assert f[["rhr_delta", "steps_delta"]].notna().all().all()
