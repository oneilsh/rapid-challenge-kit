"""Shared test fakes: a tiny Mondo release and CDR concept slice (from rapid-challenges
tests/test_wearables_rare.py::_run_fake_main, commit eb75d84). MONDO:AI (autoimmune, not
rare) has children A (rare, standard SNOMED 123) and C (rare, ICD10CM xref only); B is
rare and outside the subtree."""
import pandas as pd

SC = "biolink:subclass_of"
NODES = pd.DataFrame(
    [("MONDO:0700096", "biolink:Disease", "human disease", None, None),
     ("MONDO:AI", "biolink:Disease", "autoimmune thing", None, None),
     ("MONDO:A", "biolink:Disease", "disease A",
      "http://identifiers.org/snomedct/123", "rare|orphanet_rare"),
     ("MONDO:B", "biolink:Disease", "disease B",
      "http://identifiers.org/snomedct/456", "rare|gard_rare"),
     ("MONDO:C", "biolink:Disease", "disease C",
      "http://purl.bioontology.org/ontology/ICD10CM/X1", "rare|gard_rare")],
    columns=["id", "category", "name", "same_as", "subsets"])
EDGES = pd.DataFrame([("MONDO:AI", "MONDO:0700096", SC), ("MONDO:A", "MONDO:AI", SC),
                      ("MONDO:C", "MONDO:AI", SC), ("MONDO:B", "MONDO:0700096", SC)],
                     columns=["subject", "object", "predicate"])
CONCEPT = pd.DataFrame(
    [(2, "src B", "SNOMED", "Condition", "456", None),
     (20, "Std B", "SNOMED", "Condition", "20", "S"),
     (3, "icd C", "ICD10CM", "Condition", "X1", None),
     (30, "Std broad", "SNOMED", "Condition", "30", "S"),
     (123, "Std A exact", "SNOMED", "Condition", "123", "S")],
    columns=["concept_id", "concept_name", "vocabulary_id", "domain_id",
             "concept_code", "standard_concept"])
MAPS_TO = pd.DataFrame({"concept_id_1": [123, 2, 3], "concept_id_2": [123, 20, 30],
                        "relationship_id": ["Maps to"] * 3})
AI_SCOPE = {"roots": ["MONDO:AI"], "flags": ["orphanet_rare", "gard_rare"], "exact": True}


def mondo_files(tmp_path) -> dict:
    files = {"mondo_nodes.tsv": tmp_path / "n.tsv", "mondo_edges.tsv": tmp_path / "e.tsv"}
    NODES.to_csv(files["mondo_nodes.tsv"], sep="\t", index=False)
    EDGES.to_csv(files["mondo_edges.tsv"], sep="\t", index=False)
    return files


def vocab_answer(sql):
    """The fake BigQuery's answer to build_rare_map's two vocabulary queries, else None."""
    if "SELECT * FROM mt" in sql:
        return MAPS_TO
    if "UNION DISTINCT" in sql:
        return CONCEPT
    return None
