"""Do frozen quality bins still separate anything on a dataset they did not see?

These tests pin the two claims the module is allowed to make: the occupancy
figures come from the artefacts, and "collapsed" means exactly the stated rule
and nothing looser.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import QualityBins  # noqa: E402
from research.quality_transfer import (  # noqa: E402
    FIELDS,
    LAYOUT,
    QualityTransferError,
    collect,
    load_bins,
    load_quality_values,
    occupancy,
    write_csv,
)

SCORE_FIELDS = ["pair_id", "split", "condition", "label", "reference_identity",
                "probe_identity", "similarity_score", "processing_success",
                "probe_blur_score"]


def _bins(edges: list[float]) -> QualityBins:
    labels = ["low", "medium", "high"][:len(edges) + 1]
    return QualityBins(feature="probe_blur_score", edges=edges, labels=labels,
                       initial_bin_count=len(labels), final_bin_count=len(labels),
                       quantile_method="numpy.quantile(method='linear')",
                       initial_edges=edges)


def _write_bins(d: Path, edges: list[float]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "quality_bin_definition.json").write_text(
        json.dumps(_bins(edges).as_dict(), indent=2), encoding="utf-8")


def _write_scores(d: Path, split: str, quality: list[float]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{split}_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        w.writeheader()
        for k, q in enumerate(quality):
            w.writerow({"pair_id": f"p{k}", "split": split, "condition": "clean",
                        "label": k % 2, "reference_identity": "a",
                        "probe_identity": "b", "similarity_score": "0.5",
                        "processing_success": "1", "probe_blur_score": q})


# --------------------------------------------------------------------------- #
def test_bins_round_trip_from_the_frozen_definition(tmp_path):
    _write_bins(tmp_path, [10.0, 100.0])
    bins = load_bins(tmp_path)
    assert bins.feature == "probe_blur_score"
    assert bins.edges == [10.0, 100.0]
    assert bins.labels == ["low", "medium", "high"]


def test_missing_bin_definition_names_the_command_that_creates_it(tmp_path):
    with pytest.raises(QualityTransferError, match="calibrate-quality"):
        load_bins(tmp_path)


def test_missing_quality_column_is_an_error_not_an_empty_result(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    with (d / "test_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair_id"])
        w.writeheader()
        w.writerow({"pair_id": "p0"})
    with pytest.raises(QualityTransferError, match="no column"):
        load_quality_values(d, "test", "probe_blur_score")


def test_unparseable_and_infinite_values_are_skipped(tmp_path):
    d = tmp_path / "x"
    _write_scores(d, "test", [1.0, 2.0])
    text = (d / "test_scores.csv").read_text(encoding="utf-8").splitlines()
    text.append("p9,test,clean,1,a,b,0.5,1,")            # blank quality
    (d / "test_scores.csv").write_text("\n".join(text) + "\n", encoding="utf-8")
    assert load_quality_values(d, "test", "probe_blur_score").size == 2


# --------------------------------------------------------------------------- #
def test_matching_edges_give_a_balanced_occupancy():
    values = np.arange(300, dtype=float)
    occ = occupancy(values, _bins([100.0, 200.0]))
    assert occ["max_share"] == pytest.approx(1 / 3, abs=0.01)
    assert occ["effective_bins"] == pytest.approx(3.0, abs=0.01)
    assert occ["collapsed"] is False


def test_edges_far_above_the_data_collapse_every_observation_into_one_bin():
    values = np.arange(300, dtype=float)          # all below the first edge
    occ = occupancy(values, _bins([5000.0, 9000.0]))
    assert occ["shares"]["low"] == pytest.approx(1.0)
    assert occ["effective_bins"] == pytest.approx(1.0)
    assert occ["collapsed"] is True


def test_effective_bins_equals_the_bin_count_only_when_use_is_equal():
    """The property that makes exp(H) the right summary."""
    for k, edges in ((2, [100.0]), (3, [100.0, 200.0])):
        values = np.arange(300, dtype=float) if k == 3 else np.arange(200, dtype=float)
        assert occupancy(values, _bins(edges))["effective_bins"] == \
            pytest.approx(float(k), abs=0.02)


def test_a_lopsided_split_is_collapsed_even_though_two_bins_are_non_empty():
    """98.8/1.2 is two bins by a naive count and one bin in behaviour.

    This is the exact shape the cross-domain pairings produce, and calling it
    'not collapsed' would hide the finding the module exists to report.
    """
    values = np.concatenate([np.zeros(988), np.full(12, 500.0)])
    occ = occupancy(values, _bins([100.0, 1000.0]))
    assert occ["bins_at_min_share"] == 2          # naive count says two
    assert occ["effective_bins"] < 1.2            # behaviour says one
    assert occ["collapsed"] is True


def test_the_collapse_threshold_is_a_declared_parameter_not_a_hidden_constant():
    values = np.concatenate([np.zeros(700), np.full(300, 500.0)])
    bins = _bins([100.0, 1000.0])
    assert occupancy(values, bins, collapse_below=1.5)["collapsed"] is False
    assert occupancy(values, bins, collapse_below=2.0)["collapsed"] is True


def test_shares_sum_to_one_and_counts_sum_to_the_observations():
    values = np.linspace(0.0, 1000.0, 257)
    occ = occupancy(values, _bins([100.0, 200.0]))
    assert sum(occ["shares"].values()) == pytest.approx(1.0)
    assert sum(occ["counts"].values()) == occ["observations"] == values.size


# --------------------------------------------------------------------------- #
@pytest.fixture()
def tree(tmp_path) -> Path:
    """A synthetic outputs tree matching the declared LAYOUT."""
    for p in {c.bins_dir for c in LAYOUT}:
        _write_bins(tmp_path / p, [10.0, 100.0] if p == "main_experiment"
                    else [500.0, 1200.0])
    for c in LAYOUT:
        d = tmp_path / c.target_dir
        if (d / f"{c.split}_scores.csv").exists():
            continue
        low = c.target_dir == "survface_experiment"
        _write_scores(d, c.split,
                      list(np.linspace(300.0, 3000.0, 90)) if low
                      else list(np.linspace(1.0, 200.0, 90)))
    return tmp_path


def test_collect_covers_every_declared_pairing(tree):
    rows = collect(tree)
    pairs = {(r["bins_fitted_on"], r["applied_to"]) for r in rows}
    assert pairs == {(c.bins_label, c.target_label) for c in LAYOUT}


def test_cross_domain_pairings_collapse_while_in_domain_ones_do_not(tree):
    rows = {(r["bins_fitted_on"], r["applied_to"]): r for r in collect(tree)}
    assert rows[("LFW dev", "LFW")]["collapsed"] is False
    assert rows[("LFW dev", "QMUL-SurvFace")]["collapsed"] is True
    assert rows[("SurvFace-train dev", "LFW")]["collapsed"] is True


def test_written_csv_has_the_declared_header_and_one_row_per_bin(tree):
    rows = collect(tree)
    out = tree / "quality_bin_transfer.csv"
    write_csv(rows, out)
    with out.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == FIELDS
        assert len(list(reader)) == len(rows)


def test_numbers_come_from_the_score_files_not_from_the_layout(tree):
    """Change the data, the table must change with it."""
    before = {(r["bins_fitted_on"], r["applied_to"], r["bin"]): r["share"]
              for r in collect(tree)}
    _write_scores(tree / "main_experiment", "test", [1.0] * 90)
    after = {(r["bins_fitted_on"], r["applied_to"], r["bin"]): r["share"]
             for r in collect(tree)}
    assert before[("LFW dev", "LFW", "low")] != after[("LFW dev", "LFW", "low")]
    assert after[("LFW dev", "LFW", "low")] == pytest.approx(1.0)
