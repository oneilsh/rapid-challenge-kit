"""AoU Workbench I/O: the workspace env, BigQuery queries against the CDR, and the cached
Mondo download.

Copied from rapid-challenges rapidaudit/aou.py (commit eb75d84).

`download_cached` is copied from CHARMPheno analysis/cloud/anchor_selection_cloud.py
(`_download_cached`, commit 220ed138).
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

_MONDO_RELEASE = (
    "https://github.com/monarch-initiative/mondo/releases/download/v{v}/{f}"
)


def workspace_env() -> tuple[str, str]:
    """(WORKSPACE_CDR, GOOGLE_CLOUD_PROJECT), or exit if `.workspace_env` wasn't sourced."""
    cdr, billing = os.environ.get("WORKSPACE_CDR"), os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not cdr or not billing:
        raise SystemExit("WORKSPACE_CDR and GOOGLE_CLOUD_PROJECT must be set (source "
                         ".workspace_env; the make targets do)")
    return cdr, billing


def download_cached(version: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{version}_{filename}"
    if dest.exists() and dest.stat().st_size > 0:
        sys.stderr.write(f"[mondo] cache hit {dest}\n")
        return dest
    url = _MONDO_RELEASE.format(v=version, f=filename)
    sys.stderr.write(f"[mondo] downloading {url}\n")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 (trusted Monarch release URL)
    return dest


def bq_client(billing_project: str):
    from google.cloud import bigquery
    return bigquery.Client(project=billing_project)


def query(client, sql: str, params: dict | None = None):
    """Run `sql` and return a pandas DataFrame. `params` maps name -> (type, value);
    a list/tuple value becomes an ARRAY<type> parameter, anything else a scalar."""
    from google.cloud import bigquery
    qp = [bigquery.ArrayQueryParameter(k, t, list(v)) if isinstance(v, (list, tuple))
          else bigquery.ScalarQueryParameter(k, t, v)
          for k, (t, v) in (params or {}).items()]
    job = client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=qp))
    return job.result().to_dataframe()


def dry_run_bytes(client, sql: str, params: dict | None = None) -> int:
    """Bytes BigQuery would bill for `sql` (a dry run: nothing is read or charged)."""
    from google.cloud import bigquery
    qp = [bigquery.ArrayQueryParameter(k, t, list(v)) if isinstance(v, (list, tuple))
          else bigquery.ScalarQueryParameter(k, t, v)
          for k, (t, v) in (params or {}).items()]
    job = client.query(sql, job_config=bigquery.QueryJobConfig(
        query_parameters=qp, dry_run=True, use_query_cache=False))
    return int(job.total_bytes_processed or 0)


def guarded_query(client, sql: str, params: dict | None = None, *,
                  max_tb: float = 1.0):
    """`query`, after a dry run: refuse (SystemExit) if BigQuery would bill more than
    `max_tb` terabytes for it."""
    tb = dry_run_bytes(client, sql, params) / 1e12
    sys.stderr.write(f"[bq] dry run: {tb:.2f} TB\n")
    if tb > max_tb:
        raise SystemExit(f"[bq] query would scan {tb:.2f} TB, over the {max_tb:.2f} TB "
                         "budget (raise max_tb to allow it)")
    return query(client, sql, params)
