"""Exercise the released v4 tools against the public evidence (no GPU or raw EEG)."""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, cwd):
    result = subprocess.run(
        [sys.executable, str(script), *map(str, args)], cwd=cwd,
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    # The command writes paper artifacts relative to its own tree. Run on a
    # disposable copy so tests never overwrite the checkout's published files.
    target = tmp_path_factory.mktemp("paper")
    for relative in (
        "analysis", "figures", "results/v4_2a", "results/v4_002",
        "results/v4_physionet",
    ):
        shutil.copytree(ROOT / relative, target / relative)
    run("analysis/build_paper_evidence.py", cwd=target)
    return target


def test_published_table_rebuilds(rebuilt):
    relative = "manuscript/tables/table_main.tex"
    # read_text normalizes Git's platform-dependent line endings.
    assert (rebuilt / relative).read_text(encoding="utf-8") == (
        ROOT / relative
    ).read_text(encoding="utf-8")


def test_main_grid_rebuilds_for_all_three_datasets(rebuilt):
    bundle = json.loads((rebuilt / "results/v4_stats.json").read_text(encoding="utf-8"))
    assert [(row["dataset"], row["n_subjects"]) for row in bundle] == [
        ("BCI IV 2a", 9), ("BNCI2014-002", 14), ("PhysionetMI", 105),
    ]
    for row in bundle:
        assert {"EA", "SUP", "EASUP"} <= {
            effect["condition"] for effect in row["deltas"]["rows"]
        }


@pytest.mark.parametrize("name", ["fig_v4_effects", "fig_regroup"])
def test_supplementary_plot_rebuilds(rebuilt, name):
    assert (rebuilt / "manuscript/figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("script,name", [
    ("figures/fig_ab/fig_ab.py", "figure1"),
    ("figures/gen_fig_design.py", "figure2"),
])
def test_current_paper_figure_rebuilds(tmp_path, script, name):
    shutil.copytree(ROOT / "figures", tmp_path / "figures")
    (tmp_path / "manuscript/figures").mkdir(parents=True)
    run(script, cwd=tmp_path)
    assert (tmp_path / "manuscript/figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


def assert_same_statistics(actual, expected, path="stats"):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            assert_same_statistics(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (left, right) in enumerate(zip(actual, expected)):
            assert_same_statistics(left, right, f"{path}[{i}]")
    elif isinstance(expected, float):
        # BLAS/SciPy may round the last few digits differently.
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-14), path
    else:
        assert actual == expected, path


def test_extended_statistics_rebuild_from_public_logs(tmp_path):
    output = tmp_path / "extended.json"
    run("analysis/extended_stats.py", "--out", output, cwd=ROOT)
    actual = json.loads(output.read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "results/extended/stats.json").read_text(encoding="utf-8"))
    assert all(not family["missing"] for family in actual["results"])
    assert all(row["complete"] for family in actual["results"] for row in family["rows"])
    assert_same_statistics(actual, expected)
