"""Rare-disease cohort map: Mondo rare nodes -> OMOP standard Condition concepts.

Copied from rapid-challenges audits/wearables_rare.py (commit eb75d84): `subtree`,
`candidate_nodes`, `exact_snomed_mapping`, `mapping_review`, `rare_concept_map` and
`build_rare_map`, unchanged except that queries go through `kit.aou.guarded_query`.
`AUTOIMMUNE` holds the wearables challenge's disease selection (the audits'
`make wearables-events` autoimmune scope).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from kit.aou import download_cached, guarded_query
from challenges.wearables.mondo_to_omop_mapping import (_descendants, _disease_child_adjacency,
                                                        _disease_nodes, _subsets_table,
                                                        build_mondo_to_omop, seed_source_xrefs)

SOURCE_FLAGS = ("rare", "orphanet_rare", "gard_rare", "nord_rare", "inferred_rare",
                "mondo_rare")
_SOURCE_FLAGS = SOURCE_FLAGS
AUTOIMMUNE = {"roots": ["MONDO:0007179"],
              "flags": ["orphanet_rare", "gard_rare", "nord_rare", "mondo_rare"],
              "exact": True}


def subtree(child_adj, roots) -> set:
    """The Mondo `roots` and all their disease descendants."""
    out = set(roots)
    for r in roots:
        out |= _descendants(child_adj, r)
    return out


def candidate_nodes(subsets: pd.DataFrame, flags, under=None) -> pd.DataFrame:
    """Rows of the Mondo rare-subset table (`_subsets_table`) carrying ANY of `flags`,
    restricted to the `under` id set when given."""
    have = [f for f in flags if f in subsets.columns]
    c = subsets[subsets[have].sum(axis=1) > 0]
    if under is not None:
        c = c[c["id"].isin(under)]
    return c.rename(columns={"id": "mondo_id"}).reset_index(drop=True)


def exact_snomed_mapping(same_as: pd.DataFrame, concept: pd.DataFrame) -> pd.DataFrame:
    """The strict mapping: a Mondo node's own SNOMED `same_as` xref, used only when that
    code is itself a standard Condition concept (no 'Maps to' hop, so no ICD/MeSH code
    split into several targets, one of them broad). One row per SNOMED xref, with
    `status` 'used' or 'snomed_not_standard_condition'."""
    sn = same_as[same_as["vocabulary_id"] == "SNOMED"]
    m = sn.merge(concept[concept["vocabulary_id"] == "SNOMED"],
                 on=["concept_code", "vocabulary_id"], how="left")
    ok = (m["standard_concept"] == "S") & (m["domain_id"] == "Condition")
    return pd.DataFrame({
        "mondo_id": m["mondo_id"], "xref": "SNOMED:" + m["concept_code"].astype(str),
        "source_concept_name": m["concept_name"],
        "standard_concept_id": m["concept_id"].where(ok),
        "standard_concept_name": m["concept_name"].where(ok),
        "status": ok.map({True: "used", False: "snomed_not_standard_condition"})})


def mapping_review(cands: pd.DataFrame, mapping: pd.DataFrame, names: dict, *,
                   none_status: str) -> pd.DataFrame:
    """One row per (candidate Mondo node, xref -> standard concept) for eyeballing the
    mapping; candidates with no mapping row get `none_status`. No person counts."""
    flags = [f for f in _SOURCE_FLAGS[1:] if f in cands.columns]
    r = cands[["mondo_id", *flags]].merge(mapping, on="mondo_id", how="left")
    r["status"] = r["status"].fillna(none_status)
    r.insert(1, "name", r["mondo_id"].map(lambda m: names.get(m, m)))
    r.insert(2, "sources", r[flags].apply(
        lambda row: ",".join(f.replace("_rare", "") for f in flags if row[f]), axis=1))
    cols = ["mondo_id", "name", "sources", "xref", "source_concept_name",
            "standard_concept_id", "standard_concept_name", "status"]
    r["standard_concept_id"] = r["standard_concept_id"].astype("Int64")
    return r[cols].sort_values(["status", "name"]).reset_index(drop=True)


def rare_concept_map(mapping: pd.DataFrame, flags) -> pd.DataFrame:
    """(mondo_id, standard_concept_id) rows for Mondo nodes carrying ANY of `flags`,
    with one 0/1 column per known source flag (so the report can split by source)."""
    flags = list(flags)
    have = [f for f in _SOURCE_FLAGS if f in mapping.columns]
    m = mapping.copy()
    for f in have:
        m[f] = m[f].fillna(0).astype(int)
    sel = m[[f for f in flags if f in m.columns]].sum(axis=1) > 0
    out = (m.loc[sel, ["mondo_id", "standard_concept_id", *have]]
           .drop_duplicates(["mondo_id", "standard_concept_id"]))
    out["standard_concept_id"] = out["standard_concept_id"].astype("int64")
    return out.reset_index(drop=True)


def build_rare_map(client, cdr: str, *, flags, roots, exact: bool, mondo_version: str,
                   cache_dir: Path) -> SimpleNamespace:
    """Mondo rare nodes (any of `flags`, under `roots` if given) -> OMOP standard
    Condition concepts, by the mondo2omop recipe or, if `exact`, each node's own standard
    SNOMED concept. Only the concepts the Mondo xrefs can hit, plus their 'Maps to'
    targets, are fetched. Returns `rmap` (rare_concept_map), `names` (Mondo id -> label),
    `review` (mapping_review) and `adj` (Mondo disease child adjacency)."""
    cache = Path(cache_dir)
    edges = pd.read_csv(download_cached(mondo_version, "mondo_edges.tsv", cache),
                        sep="\t", low_memory=False)
    nodes = pd.read_csv(download_cached(mondo_version, "mondo_nodes.tsv", cache),
                        sep="\t", low_memory=False)
    same_as = seed_source_xrefs(mondo_edges_df=edges, mondo_nodes_df=nodes,
                                restrict_mondo_ids=set(nodes["id"]))
    keys = sorted(set(same_as["vocabulary_id"] + "|" + same_as["concept_code"].astype(str)))
    src_cte = f"""
WITH src AS (
  SELECT concept_id, concept_name, vocabulary_id, domain_id, concept_code, standard_concept
  FROM `{cdr}.concept`
  WHERE vocabulary_id IN ('SNOMED', 'ICD10CM', 'MeSH')
    AND CONCAT(vocabulary_id, '|', concept_code) IN UNNEST(@keys)),
mt AS (
  SELECT concept_id_1, concept_id_2, relationship_id
  FROM `{cdr}.concept_relationship`
  WHERE relationship_id = 'Maps to' AND concept_id_1 IN (SELECT concept_id FROM src))
"""
    kp = {"keys": ("STRING", keys)}
    cr_pd = guarded_query(client, src_cte + "SELECT * FROM mt", kp)
    concept_pd = guarded_query(client, src_cte + f"""
SELECT * FROM src
UNION DISTINCT
SELECT concept_id, concept_name, vocabulary_id, domain_id, concept_code, standard_concept
FROM `{cdr}.concept`
WHERE vocabulary_id IN ('SNOMED', 'ICD10CM', 'MeSH')
  AND concept_id IN (SELECT concept_id_2 FROM mt)""", kp)
    print(f"[wear] {len(keys):,} Mondo xrefs -> {len(concept_pd):,} concepts, "
          f"{len(cr_pd):,} 'Maps to' rows", flush=True)
    adj = _disease_child_adjacency(edges, nodes)
    subsets = _subsets_table(_disease_nodes(nodes, adj))
    cands = candidate_nodes(subsets, flags, subtree(adj, roots) if roots else None)
    if exact:
        review_map = exact_snomed_mapping(same_as, concept_pd)
        mapping = (review_map[review_map["status"] == "used"]
                   .merge(subsets.rename(columns={"id": "mondo_id"}), on="mondo_id"))
    else:
        mapping = build_mondo_to_omop(mondo_edges_df=edges, mondo_nodes_df=nodes,
                                      concept_df=concept_pd, concept_relationship_df=cr_pd)
        review_map = pd.DataFrame({
            "mondo_id": mapping["mondo_id"],
            "xref": mapping["vocabulary_id"] + ":" + mapping["concept_code"].astype(str),
            "source_concept_name": mapping["concept_name"],
            "standard_concept_id": mapping["standard_concept_id"],
            "standard_concept_name": mapping["standard_concept_name"], "status": "used"})
    mapping = mapping[mapping["mondo_id"].isin(cands["mondo_id"])]
    rmap = rare_concept_map(mapping, flags)
    if rmap.empty:
        raise SystemExit("[wear] no rare Mondo node mapped under these options")
    names = dict(zip(nodes["id"], nodes["name"].astype(str)))
    review = mapping_review(cands, review_map, names, none_status=(
        "no_snomed_xref" if exact else "no_mappable_xref"))
    print(f"[wear] {len(cands):,} candidate rare nodes; mapping status: "
          f"{review.drop_duplicates('mondo_id')['status'].value_counts().to_dict()}",
          flush=True)
    return SimpleNamespace(rmap=rmap, names=names, review=review, adj=adj)
