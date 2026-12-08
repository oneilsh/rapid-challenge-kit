"""challenges.wearables.sql: the cohort, wear-day and episode SQL."""
import pandas as pd
import pytest

from challenges.wearables import sql

sqlglot = pytest.importorskip("sqlglot")
COLS = {"activity_summary": {"date", "steps"}, "heart_rate_summary": {"date"}}


@pytest.mark.parametrize("select", ["DX_SELECT", "WEAR_SELECT", "EPISODES_SELECT"])
def test_selects_parse_as_bigquery(select):
    ctes = sql.cohort_ctes("p.ds", sql.wear_union_sql("p.ds", COLS))
    sqlglot.parse_one(ctes + getattr(sql, select), read="bigquery")


def test_data_end_select_parses():
    sqlglot.parse_one(sql.DATA_END_SELECT.format(cdr="p.ds"), read="bigquery")


def test_episodes_use_stay_rule_and_pooled_row():
    ctes = sql.cohort_ctes("p.ds", "SELECT 1")
    assert "@ip_overnight" in ctes and "'ALL'" in sql.EPISODES_SELECT


def test_wear_union_uses_present_daily_tables_joined_to_cohort():
    w = sql.wear_union_sql("p.ds", {"activity_summary": {"date"},
                                    "sleep_daily_summary": {"sleep_date"}})
    assert "`p.ds.activity_summary`" in w and "CAST(t.sleep_date AS DATE)" in w
    assert "heart_rate_summary" not in w and "JOIN dx_persons" in w and " IN (" not in w


def test_wear_union_without_tables_stops():
    with pytest.raises(SystemExit):
        sql.wear_union_sql("p.ds", {})


def test_cohort_params_types():
    rmap = pd.DataFrame({"mondo_id": ["MONDO:1"], "standard_concept_id": [42]})
    p = sql.cohort_params(rmap)
    assert p["cid"] == ("INT64", [42]) and p["ip_overnight"] == ("BOOL", True)
    assert p["washout"] == ("INT64", 7) and p["min_dx_dates"] == ("INT64", 1)
    assert p["limit_persons"] == ("INT64", 0)
    assert sql.cohort_params(rmap, limit_persons=50)["limit_persons"] == ("INT64", 50)


def test_limit_picks_persons_with_fitbit_data():
    """@limit_persons must apply after the Fitbit join: few diagnosed persons wear one."""
    ctes = sql.cohort_ctes("p.ds", sql.wear_union_sql("p.ds", COLS))
    assert "JOIN dx_persons c" in sql.wear_union_sql("p.ds", COLS)
    cohort_def = ctes[ctes.index("cohort AS ("):]
    cohort_def = cohort_def[:cohort_def.index("),\n")]
    assert "wear_all" in cohort_def and "@limit_persons" in cohort_def


def test_daily_hr_select_filters_on_the_clustering_column():
    q = sql.DAILY_HR_SELECT.format(cdr="p.ds")
    sqlglot.parse_one(q, read="bigquery")
    assert "`p.ds.heart_rate_intraday`" in q and "person_id IN UNNEST(@pids)" in q
    assert "JOIN" not in q                      # a join would not prune clustered blocks
    for col in ("hr_p05", "hr_day_median", "hr_minutes", " AS date"):
        assert col in q
