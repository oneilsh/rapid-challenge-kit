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


# Written by `make setup` in the clone's root. Notebooks opened in JupyterLab (scratch
# copies) don't inherit make's environment, so `workspace_env` reads this file when the
# variables are missing.
ENV_FILE = Path(__file__).resolve().parents[1] / ".workspace_env"


def load_env_file(path: Path) -> None:
    """Set each `export KEY=VALUE` line of `path` in os.environ, unless already set."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        key, sep, val = line.partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def workspace_env() -> tuple[str, str]:
    """(WORKSPACE_CDR, GOOGLE_CLOUD_PROJECT), from the environment or `.workspace_env`;
    exit if neither has them."""
    if not all(os.environ.get(k) for k in ("WORKSPACE_CDR", "GOOGLE_CLOUD_PROJECT", "RUNS_DIR")):
        load_env_file(ENV_FILE)
    cdr, billing = os.environ.get("WORKSPACE_CDR"), os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not cdr or not billing:
        raise SystemExit("WORKSPACE_CDR and GOOGLE_CLOUD_PROJECT must be set (run `make "
                         "setup` in the clone, which writes .workspace_env)")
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


def query(client, sql: str, params: dict | None = None, *,
          max_bytes_billed: int | None = None):
    """Run `sql` and return a pandas DataFrame. `params` maps name -> (type, value);
    a list/tuple value becomes an ARRAY<type> parameter, anything else a scalar. With
    `max_bytes_billed`, BigQuery fails the query (uncharged) if it would bill more."""
    from google.cloud import bigquery
    qp = [bigquery.ArrayQueryParameter(k, t, list(v)) if isinstance(v, (list, tuple))
          else bigquery.ScalarQueryParameter(k, t, v)
          for k, (t, v) in (params or {}).items()]
    cfg = bigquery.QueryJobConfig(query_parameters=qp)
    if max_bytes_billed is not None:
        cfg.maximum_bytes_billed = int(max_bytes_billed)
    job = client.query(sql, job_config=cfg)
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
    """`query` with a hard cost cap: BigQuery fails it, uncharged, if it would bill more
    than `max_tb` terabytes. The dry run is printed as an upper bound only: it reports a
    clustered table's full size even when a filter on the clustering column (e.g.
    person_id IN UNNEST(@pids) on heart_rate_intraday) reads a small part of it."""
    tb = dry_run_bytes(client, sql, params) / 1e12
    sys.stderr.write(f"[bq] dry run (upper bound): {tb:.2f} TB; cap {max_tb:.2f} TB\n")
    return query(client, sql, params, max_bytes_billed=int(max_tb * 1e12))
