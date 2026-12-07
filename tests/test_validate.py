"""kit.validate: the predictions-table check."""
from datetime import date

import pandas as pd
import pytest

from kit import validate


@pytest.fixture
def expected():
    return pd.DataFrame({"person_id": [1, 1, 2],
                         "prediction_date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 1)]})


def test_validator_accepts_a_good_table_and_sorts_it(expected):
    pred = expected.iloc[::-1].assign(probability=[0.1, 0.2, 0.3])
    out = validate.validate_predictions(pred, expected)
    assert list(out.columns) == list(validate.PRED_COLUMNS)
    assert out["person_id"].tolist() == [1, 1, 2]


def test_validator_lists_every_problem(expected):
    bad = expected.assign(probability=0.5).iloc[1:]
    bad = pd.concat([bad, bad.iloc[:1]]).assign(extra=1).reset_index(drop=True)
    bad.loc[0, "probability"] = float("nan")
    with pytest.raises(ValueError) as e:
        validate.validate_predictions(bad, expected)
    msg = str(e.value)
    assert all(s in msg for s in ("extra columns", "duplicate", "missing rows", "null"))


def test_validator_rejects_out_of_range_and_extra_rows(expected):
    pred = pd.concat([expected, pd.DataFrame({"person_id": [9],
                                              "prediction_date": [date(2024, 1, 1)]})])
    pred = pred.assign(probability=[0.1, 1.5, 0.2, 0.3])
    with pytest.raises(ValueError, match=r"outside \[0, 1\][\s\S]*extra rows|extra rows[\s\S]*outside"):
        validate.validate_predictions(pred, expected)


def test_validator_names_missing_columns(expected):
    with pytest.raises(ValueError, match="missing columns: probability"):
        validate.validate_predictions(expected, expected)


def test_validator_normalises_dates(expected):
    pred = expected.assign(probability=0.1,
                           prediction_date=pd.to_datetime(expected.prediction_date).astype(str))
    out = validate.validate_predictions(pred, expected)
    assert out["prediction_date"].map(type).eq(date).all()
    ts = expected.assign(probability=0.1, prediction_date=pd.to_datetime(expected.prediction_date))
    assert validate.validate_predictions(ts, expected)["prediction_date"].map(type).eq(date).all()


def test_validator_masks_counts_in_messages(expected):
    pred = expected.assign(probability=2.0)
    with pytest.raises(ValueError, match="<20") as e:
        validate.validate_predictions(pred, expected)
    assert " 3 " not in str(e.value)
