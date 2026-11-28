"""Cross-calibration matrix: reads artefacts, never invents them."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.cross_calibration import (  # noqa: E402
    LAYOUT,
    STRATEGIES,
    CrossCalibrationError,
    build_html,
    collect,
)

METRIC_FIELDS = ["strategy", "alpha", "condition", "evaluation_mode",
                 "observed_FMR", "observed_FNMR", "meets_alpha_on_test",
                 "genuine_trials", "impostor_trials"]


def _write_cell(d: Path, fmr: float, fnmr: float, mode: str = "end_to_end") -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / "test_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        w.writeheader()
        for s in STRATEGIES:
            w.writerow({"strategy": s, "alpha": "0.01", "condition": "POOLED",
                        "evaluation_mode": mode, "observed_FMR": f"{fmr}",
                        "observed_FNMR": f"{fnmr}",
                        "meets_alpha_on_test": str(fmr <= 0.01),
                        "genuine_trials": "3000", "impostor_trials": "5000"})
    with (d / "statistical_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "lo", "hi", "point",
                                           "median", "level", "n"])
        w.writeheader()
        for s in STRATEGIES:
            for q, v in (("FMR", fmr), ("FNMR", fnmr)):
                w.writerow({"quantity": f"{s}_{q}", "lo": v * 0.9, "hi": v * 1.1,
                            "point": v, "median": v, "level": "0.95", "n": "1000"})


@pytest.fixture()
def tree(tmp_path) -> Path:
    for i, cell in enumerate(LAYOUT):
        _write_cell(tmp_path / cell.directory, 0.001 * (i + 1), 0.1 * (i + 1))
    return tmp_path


def test_every_declared_cell_and_strategy_is_collected(tree):
    rows = collect(0.01, tree)
    assert len(rows) == len(LAYOUT) * len(STRATEGIES)
    assert {(r["calibration_source"], r["benchmark"]) for r in rows} == {
        (c.calibration, c.benchmark) for c in LAYOUT}


def test_numbers_come_from_the_csv_not_from_the_layout(tree):
    rows = {(r["benchmark"], r["calibration_source"]): r
            for r in collect(0.01, tree) if r["strategy"] == "global"}
    first = LAYOUT[0]
    r = rows[(first.benchmark, first.calibration)]
    assert r["observed_FMR"] == pytest.approx(0.001)
    assert r["FNMR_ci_hi"] == pytest.approx(0.1 * 1.1)


def test_leakage_flag_is_carried_through_to_the_html(tree):
    html = build_html(collect(0.01, tree), 0.01)
    leaky = [c for c in LAYOUT if not c.leakage_free]
    assert leaky, "the layout is expected to declare at least one leaky cell"
    assert "identity leakage" in html


def test_missing_evaluation_names_the_command_to_run(tree):
    (tree / LAYOUT[-1].directory / "test_metrics.csv").unlink()
    with pytest.raises(CrossCalibrationError) as exc:
        collect(0.01, tree)
    assert "evaluate-test" in str(exc.value)


def test_missing_bootstrap_names_the_command_to_run(tree):
    (tree / LAYOUT[-1].directory / "statistical_summary.csv").unlink()
    with pytest.raises(CrossCalibrationError) as exc:
        collect(0.01, tree)
    assert "bootstrap" in str(exc.value)


def test_recognition_only_is_accepted_when_end_to_end_is_absent(tmp_path):
    for cell in LAYOUT:
        _write_cell(tmp_path / cell.directory, 0.005, 0.2, mode="recognition_only")
    rows = collect(0.01, tmp_path)
    assert {r["evaluation_mode"] for r in rows} == {"recognition_only"}
