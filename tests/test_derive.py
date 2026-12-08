"""challenges.wearables.derive: prediction dates, labels, the train / holdout split.

Person 1: diagnosed 2023-01-01, wears daily 2023-01-01 .. 2024-03-01, episodes 2023-06-15
(ED) and 2023-10-20 (inpatient). Person 2: diagnosed 2023-11-01, wears daily from then.
Data end 2024-03-31. Cutoff 2023-10-01."""
from datetime import date, timedelta

import pandas as pd
import pytest

from challenges.wearables import derive

CUT = date(2023, 10, 1)


def _days(start, end):
    n = (end - start).days + 1
    return [start + timedelta(i) for i in range(n)]


@pytest.fixture
def raw():
    end = date(2024, 3, 31)
    wear = pd.DataFrame(
        [(1, d) for d in _days(date(2023, 1, 1), date(2024, 3, 1))]
        + [(2, d) for d in _days(date(2023, 11, 1), end)], columns=["person_id", "d"])
    dx = pd.DataFrame([(1, "MONDO:1", "Disease one", date(2023, 1, 1)),
                       (2, "MONDO:1", "Disease one", date(2023, 11, 1))],
                      columns=["person_id", "mondo_id", "disease_name", "first_dx"])
    ep = pd.DataFrame([(1, date(2023, 6, 15), True, False), (1, date(2023, 10, 20), False, True)],
                      columns=["person_id", "episode_start", "is_ed", "is_inpatient"])
    hr = pd.DataFrame([(p, d, 55.0, 70.0, 900) for p, d in wear.itertuples(index=False)],
                      columns=["person_id", "date", "hr_p05", "hr_day_median", "hr_minutes"])
    return derive.Raw(dx=dx, wear=wear, episodes=ep, data_end=end, daily_hr=hr)


def _first_dx(raw):
    return raw.dx.groupby("person_id")["first_dx"].min()


def test_prediction_dates_need_14_of_30(raw):
    pred = derive.prediction_dates(raw.wear, _first_dx(raw), None, date(2024, 3, 2))
    p1 = pred[pred.person_id == 1]
    assert p1["prediction_date"].min() == date(2023, 1, 15)
    assert p1.set_index("prediction_date").loc[date(2023, 1, 15), "wear_days_30"] == 14
    assert p1.set_index("prediction_date").loc[date(2023, 3, 1), "wear_days_30"] == 30


def test_prediction_dates_stop_when_wear_stops(raw):
    pred = derive.prediction_dates(raw.wear, _first_dx(raw), None, date(2024, 3, 31))
    p1 = pred[pred.person_id == 1]["prediction_date"]
    assert p1.max() == date(2024, 3, 18)        # 2024-02-17..2024-03-01 = 14 wear days (leap year)


def test_prediction_dates_are_strictly_after_first_dx():
    wear = pd.DataFrame({"person_id": [5] * 60,
                         "d": _days(date(2023, 1, 1), date(2023, 3, 1))})
    pred = derive.prediction_dates(wear, pd.Series({5: date(2023, 2, 20)}), None,
                                   date(2023, 3, 1))
    assert pred["prediction_date"].min() == date(2023, 2, 21)


def test_label_window_is_d_through_d_plus_29(raw):
    pred = derive.prediction_dates(raw.wear, _first_dx(raw), None, date(2024, 3, 2))
    lab = derive.add_labels(pred, raw.episodes).set_index(
        ["person_id", "prediction_date"])["label"]
    assert lab[(1, date(2023, 5, 17))] == 1 and lab[(1, date(2023, 5, 16))] == 0
    assert lab[(1, date(2023, 6, 15))] == 1 and lab[(1, date(2023, 6, 16))] == 0


def test_train_side_never_looks_past_cutoff(raw):
    t = derive.train_tables(raw, CUT)
    assert set(t) == {"cohort", "diseases", "episodes", "prediction_dates", "labels",
                      "daily_heart_rate"}
    assert t["prediction_dates"]["prediction_date"].max() <= date(2023, 9, 1)
    assert t["episodes"]["episode_start"].max() < CUT
    assert set(t["cohort"]["person_id"]) == {1}          # person 2 is new after the cutoff
    assert (t["diseases"]["first_dx_date"] < CUT).all()
    assert list(t["labels"].columns) == ["person_id", "prediction_date", "label"]
    assert list(t["cohort"].columns) == ["person_id", "first_dx_date", "first_fitbit_date"]


def test_holdout_side_has_new_persons_and_known_flag(raw):
    h = derive.holdout_tables(raw, CUT)
    assert set(h) == {"cohort", "diseases", "labels", "inputs/prediction_dates",
                      "inputs/daily_heart_rate"}
    assert h["cohort"].set_index("person_id")["known"].to_dict() == {1: True, 2: False}
    hp = h["inputs/prediction_dates"]
    assert hp["prediction_date"].min() >= CUT
    assert hp["prediction_date"].max() <= date(2024, 3, 2)   # data_end - 29
    assert list(hp.columns) == ["person_id", "prediction_date"]
    assert list(h["labels"].columns) == ["person_id", "prediction_date", "label", "wear_days_30"]
    lab = h["labels"].set_index(["person_id", "prediction_date"])["label"]
    assert lab[(1, date(2023, 10, 20))] == 1 and lab[(2, date(2023, 11, 15))] == 0


def test_tables_use_date_and_int64_types(raw):
    t = derive.train_tables(raw, CUT)
    for name, df in t.items():
        assert df["person_id"].dtype == "int64", name
    assert isinstance(t["labels"]["prediction_date"].iloc[0], date)


HR_COLS = ["person_id", "date", "hr_p05", "hr_day_median", "hr_minutes"]


def test_train_daily_heart_rate_stops_before_the_cutoff(raw):
    t = derive.train_tables(raw, CUT)["daily_heart_rate"]
    assert list(t.columns) == HR_COLS
    assert t["date"].max() < CUT and set(t["person_id"]) == {1}


def test_holdout_inputs_carry_heart_rate_after_the_cutoff(raw):
    h = derive.holdout_tables(raw, CUT)["inputs/daily_heart_rate"]
    assert list(h.columns) == HR_COLS
    assert h["date"].max() > CUT and set(h["person_id"]) == {1, 2}


def test_tables_work_without_heart_rate_data(raw):
    raw.daily_hr = raw.daily_hr.iloc[:0]
    assert derive.train_tables(raw, CUT)["daily_heart_rate"].empty
