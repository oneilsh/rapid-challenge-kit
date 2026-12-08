"""Every repo notebook is a jupytext percent-format .py with a `parameters` cell."""
from pathlib import Path

import pytest

jupytext = pytest.importorskip("jupytext")
NOTEBOOKS = sorted((Path(__file__).parents[1] / "challenges").rglob("notebooks/*.py"))


def test_there_are_notebooks():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_parameters_cell(path):
    nb = jupytext.read(path)
    tagged = [c for c in nb.cells if "parameters" in c.metadata.get("tags", [])]
    assert len(tagged) == 1 and tagged[0].cell_type == "code"
    assert "run_dir" in tagged[0].source


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_papermill_reads_every_parameter(path, tmp_path):
    """papermill skips parameter lines it can't parse (it warned on an inline comment
    containing '='), so every assigned name must come back from inspect_notebook."""
    pm = pytest.importorskip("papermill")
    nb = jupytext.read(path)
    src = next(c for c in nb.cells if "parameters" in c.metadata.get("tags", [])).source
    names = {l.split("=")[0].strip() for l in src.splitlines() if "=" in l and not l.startswith("#")}
    ipynb = tmp_path / "nb.ipynb"
    jupytext.write(nb, ipynb)
    assert set(pm.inspect_notebook(str(ipynb))) == names
