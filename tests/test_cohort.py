"""Cohort map helpers (copied from rapid-challenges tests/test_wearables_rare.py, commit eb75d84)."""
import pandas as pd

from challenges.wearables import cohort as dw


def _mapping():
    return pd.DataFrame({
        "mondo_id": ["M:1", "M:1", "M:2", "M:3"],
        "standard_concept_id": [10, 11, 20, 30],
        "rare": [1, 1, 1, 0], "gard_rare": [1, 1, 0, 0], "orphanet_rare": [0, 0, 1, 0],
        "nord_rare": [0, 0, 0, 0], "inferred_rare": [0, 0, 0, 0], "mondo_rare": [0, 0, 0, 0]})


def test_rare_concept_map_filters_by_any_flag():
    r = dw.rare_concept_map(_mapping(), ["rare"])
    assert set(r["mondo_id"]) == {"M:1", "M:2"} and len(r) == 3
    g = dw.rare_concept_map(_mapping(), ["gard_rare"])
    assert set(g["mondo_id"]) == {"M:1"}


def test_exact_snomed_mapping_uses_only_standard_condition_snomed():
    same_as = pd.DataFrame({"mondo_id": ["M:1", "M:2", "M:3"],
                            "concept_code": ["111", "222", "A21.3"],
                            "vocabulary_id": ["SNOMED", "SNOMED", "ICD10CM"]})
    concept = pd.DataFrame(
        [(1, "SLE", "SNOMED", "Condition", "111", "S"),
         (2, "old code", "SNOMED", "Condition", "222", None),
         (3, "GI tularemia", "ICD10CM", "Condition", "A21.3", None)],
        columns=["concept_id", "concept_name", "vocabulary_id", "domain_id",
                 "concept_code", "standard_concept"])
    m = dw.exact_snomed_mapping(same_as, concept).set_index("mondo_id")
    assert list(m.index) == ["M:1", "M:2"]                    # ICD10CM never used
    assert m.loc["M:1", "status"] == "used" and m.loc["M:1", "standard_concept_id"] == 1
    assert m.loc["M:2", "status"] == "snomed_not_standard_condition"
    assert pd.isna(m.loc["M:2", "standard_concept_id"])


def test_candidate_nodes_filters_by_flags_and_subtree():
    subsets = pd.DataFrame({"id": ["M:root", "M:a", "M:b", "M:t1d"],
                            "orphanet_rare": [0, 1, 0, 0], "gard_rare": [0, 0, 1, 0],
                            "inferred_rare": [1, 0, 0, 1]})
    adj = {"M:root": ["M:a", "M:t1d"], "M:a": []}
    under = dw.subtree(adj, ["M:root"])
    c = dw.candidate_nodes(subsets, ["orphanet_rare", "gard_rare"], under)
    assert list(c["mondo_id"]) == ["M:a"]                     # M:b outside, M:t1d not rare


def test_mapping_review_lists_unmapped_candidates():
    cands = pd.DataFrame({"mondo_id": ["M:1", "M:2"], "orphanet_rare": [1, 1],
                          "gard_rare": [1, 0]})
    mapping = pd.DataFrame({"mondo_id": ["M:1"], "xref": ["SNOMED:111"],
                            "source_concept_name": ["SLE"], "standard_concept_id": [1],
                            "standard_concept_name": ["SLE"], "status": ["used"]})
    r = dw.mapping_review(cands, mapping, {"M:1": "lupus"}, none_status="no_snomed_xref")
    r = r.set_index("mondo_id")
    assert r.loc["M:1", "sources"] == "orphanet,gard" and r.loc["M:1", "name"] == "lupus"
    assert r.loc["M:2", "status"] == "no_snomed_xref"


def test_build_rare_map_exact_under_subtree_uses_guarded_query(tmp_path, monkeypatch):
    from tests import fakes
    files = fakes.mondo_files(tmp_path)
    calls = []

    def fake_guarded(client, sql, params=None, *, max_tb=1.0):
        calls.append(sql)
        return fakes.vocab_answer(sql)

    monkeypatch.setattr(dw, "guarded_query", fake_guarded)
    monkeypatch.setattr(dw, "download_cached", lambda v, f, c: files[f])
    rm = dw.build_rare_map(object(), "p.ds", flags=fakes.AI_SCOPE["flags"],
                           roots=fakes.AI_SCOPE["roots"], exact=True,
                           mondo_version="x", cache_dir=tmp_path)
    assert rm.rmap[["mondo_id", "standard_concept_id"]].values.tolist() == [["MONDO:A", 123]]
    assert rm.names["MONDO:A"] == "disease A" and len(calls) == 2


def test_autoimmune_scope_matches_the_audits():
    assert dw.AUTOIMMUNE == {"roots": ["MONDO:0007179"],
                             "flags": ["orphanet_rare", "gard_rare", "nord_rare", "mondo_rare"],
                             "exact": True}
