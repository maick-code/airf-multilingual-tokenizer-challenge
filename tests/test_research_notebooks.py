from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def test_research_notebooks_exist_and_parse():
    names = {
        "01_data_exploration.ipynb",
        "02_reproduce_submission.ipynb",
        "03_ablations_and_uncertainty.ipynb",
    }
    paths = {path.name: path for path in NOTEBOOK_DIR.glob("*.ipynb")}
    assert names <= set(paths)
    for name in sorted(names):
        payload = json.loads(paths[name].read_text(encoding="utf-8"))
        assert payload["nbformat"] == 4
        assert payload["cells"]


@pytest.mark.parametrize(
    "path",
    sorted(NOTEBOOK_DIR.glob("*.ipynb")),
    ids=lambda path: path.name,
)
def test_research_notebook_code_cells_compile(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(payload["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"{path.name}:cell{index}", "exec")
