"""XQLFW adapter: schema, labels, path resolution, hashing, leakage guard.

These tests build a synthetic mini-XQLFW (a zip of real encoded JPEGs plus an
LFW-format protocol file), so the suite runs without the 195 MB download.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.protocol import PAIR_FIELDS  # noqa: E402
from research.xqlfw_prepare import (  # noqa: E402
    XqlfwAssets,
    XqlfwError,
    XqlfwLeakageError,
    assert_no_calibration_overlap,
    build_image_index,
    build_pairs,
    identities_of,
    locate_assets,
    parse_pairs_file,
    read_identities,
    save_xqlfw_pairs,
)

IDENTITIES = ["Alice_Smith", "Bob_Jones", "Carol_White"]


# =========================================================================== #
# fixtures
# =========================================================================== #
def _jpeg(seed: int) -> bytes:
    import cv2

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def mini_xqlfw(tmp_path: Path) -> Path:
    """A raw-dir containing xqlfw_pairs.txt and a small xqlfw.zip."""
    raw = tmp_path / "xqlfw"
    raw.mkdir()

    zpath = raw / "xqlfw.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        n = 0
        for ident in IDENTITIES:
            for idx in (1, 2):
                zf.writestr(f"xqlfw/{ident}/{ident}_{idx:04d}.jpg", _jpeg(n))
                n += 1

    (raw / "xqlfw_pairs.txt").write_text(
        "\n".join([
            "1 3",
            "Alice_Smith\t1\t2",                     # genuine
            "Bob_Jones\t1\t2",                       # genuine
            "Carol_White\t1\t2",                     # genuine
            "Alice_Smith\t1\tBob_Jones\t2",          # impostor
            "Bob_Jones\t1\tCarol_White\t2",          # impostor
            "Alice_Smith\t2\tCarol_White\t1",        # impostor
        ]) + "\n",
        encoding="utf-8",
    )
    return raw


@pytest.fixture()
def built(mini_xqlfw):
    assets = locate_assets(mini_xqlfw)
    raw = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
    index = build_image_index(assets)

    def reader(path: str) -> bytes:
        zpath, member = path.split("::", 1)
        with zipfile.ZipFile(Path(zpath)) as zf:
            return zf.read(member)

    pairs, report = build_pairs(raw, index, seed=7, reader=reader)
    return assets, pairs, report, reader


# =========================================================================== #
# asset discovery / graceful failure
# =========================================================================== #
def test_missing_dataset_names_the_exact_paths_and_urls(tmp_path):
    with pytest.raises(XqlfwError) as exc:
        locate_assets(tmp_path / "nothing_here")
    msg = str(exc.value)
    assert "xqlfw_pairs.txt" in msg
    assert "xqlfw.zip" in msg
    assert "github.com/Martlgap/xqlfw" in msg
    assert "Nothing was downloaded automatically" in msg


def test_missing_only_the_protocol_file_is_reported_precisely(tmp_path, mini_xqlfw):
    (mini_xqlfw / "xqlfw_pairs.txt").unlink()
    with pytest.raises(XqlfwError, match="MISSING"):
        locate_assets(mini_xqlfw)


def test_locate_assets_finds_the_zip(mini_xqlfw):
    a = locate_assets(mini_xqlfw)
    assert a.database_kind == "zip"
    assert a.database.name == "xqlfw.zip"
    assert a.pairs_file.is_file()


# =========================================================================== #
# protocol parsing
# =========================================================================== #
def test_parses_three_and_four_field_lines(mini_xqlfw):
    raw = parse_pairs_file((mini_xqlfw / "xqlfw_pairs.txt").read_text())
    assert len(raw) == 6
    assert sum(r.label for r in raw) == 3                 # genuine
    assert sum(1 for r in raw if r.label == 0) == 3       # impostor


def test_header_line_is_ignored_and_blank_lines_skipped():
    raw = parse_pairs_file("10 300\n\nA 1 2\n\nA 1 B 2\n")
    assert len(raw) == 2


def test_space_separated_protocol_is_accepted():
    raw = parse_pairs_file("A 1 2\nA 1 B 2\n")
    assert [r.label for r in raw] == [1, 0]


def test_malformed_line_is_a_hard_error_not_a_silent_skip():
    with pytest.raises(XqlfwError) as exc:
        parse_pairs_file("A 1 2\nthis is five whole tokens here\n")
    assert "line 2" in str(exc.value)


def test_empty_protocol_file_is_rejected():
    with pytest.raises(XqlfwError, match="no usable pair lines"):
        parse_pairs_file("10 300\n\n")


# =========================================================================== #
# 4. pair CSV schema, labels, paths, SHA-256
# =========================================================================== #
def test_schema_matches_the_pipeline_pair_format(built, tmp_path):
    assets, pairs, report, _ = built
    save_xqlfw_pairs(pairs, tmp_path / "out", assets=assets, seed=7,
                     build_report=report, leakage_report=None)
    with (tmp_path / "out" / "test_pairs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == PAIR_FIELDS          # exact schema, exact order
    assert len(rows) == 6


def test_labels_genuine_is_1_and_impostor_is_0(built):
    _, pairs, _, _ = built
    for p in pairs:
        if p.reference_identity == p.probe_identity:
            assert p.label == 1 and p.pair_type == "genuine"
        else:
            assert p.label == 0 and p.pair_type == "impostor"
    assert sum(p.label for p in pairs) == 3


def test_every_pair_has_two_distinct_readable_images(built):
    _, pairs, _, reader = built
    for p in pairs:
        assert p.reference_path != p.probe_path
        assert "::" in p.reference_path            # zip::member form
        assert len(reader(p.reference_path)) > 0
        assert len(reader(p.probe_path)) > 0


def test_sha256_is_computed_from_the_actual_bytes(built):
    _, pairs, _, reader = built
    for p in pairs:
        assert len(p.reference_sha256) == 64
        assert p.reference_sha256 == hashlib.sha256(
            reader(p.reference_path)).hexdigest()
        assert p.probe_sha256 == hashlib.sha256(reader(p.probe_path)).hexdigest()


def test_split_is_test_because_xqlfw_is_never_calibrated_on(built):
    _, pairs, _, _ = built
    assert {p.split for p in pairs} == {"test"}


def test_pair_ids_are_unique_and_typed(built):
    _, pairs, _, _ = built
    ids = [p.pair_id for p in pairs]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("xqlfw_G") or i.startswith("xqlfw_I") for i in ids)


def test_upstream_orientation_is_preserved_not_randomised(mini_xqlfw):
    """img1 must stay the reference; re-orienting would break comparability."""
    assets = locate_assets(mini_xqlfw)
    raw = parse_pairs_file(assets.pairs_file.read_text())
    index = build_image_index(assets)

    def reader(path):
        z, m = path.split("::", 1)
        with zipfile.ZipFile(Path(z)) as zf:
            return zf.read(m)

    a, _ = build_pairs(raw, index, seed=1, reader=reader)
    b, _ = build_pairs(raw, index, seed=999999, reader=reader)
    assert [(p.reference_path, p.probe_path) for p in a] == \
           [(p.reference_path, p.probe_path) for p in b]


def test_missing_image_is_a_hard_error(mini_xqlfw):
    (mini_xqlfw / "xqlfw_pairs.txt").write_text("Alice_Smith 1 99\n", encoding="utf-8")
    assets = locate_assets(mini_xqlfw)
    raw = parse_pairs_file(assets.pairs_file.read_text())
    index = build_image_index(assets)
    with pytest.raises(XqlfwError) as exc:
        build_pairs(raw, index, seed=1, reader=lambda p: b"x")
    assert "NOT dropped silently" in str(exc.value)


def test_duplicate_pairs_are_refused_unless_explicitly_allowed(mini_xqlfw):
    (mini_xqlfw / "xqlfw_pairs.txt").write_text(
        "Alice_Smith 1 2\nAlice_Smith 2 1\n", encoding="utf-8")   # reversed dup
    assets = locate_assets(mini_xqlfw)
    raw = parse_pairs_file(assets.pairs_file.read_text())
    index = build_image_index(assets)

    def reader(path):
        z, m = path.split("::", 1)
        with zipfile.ZipFile(Path(z)) as zf:
            return zf.read(m)

    with pytest.raises(XqlfwError, match="duplicate"):
        build_pairs(raw, index, seed=1, reader=reader)

    pairs, report = build_pairs(raw, index, seed=1, reader=reader,
                                allow_duplicate_pairs=True)
    assert report["duplicate_pairs_detected"] == 1
    assert report["duplicate_pairs_kept"] is True
    assert len(pairs) == 2


# =========================================================================== #
# 2. leakage guard
# =========================================================================== #
def test_leakage_guard_passes_when_there_is_no_overlap():
    r = assert_no_calibration_overlap({"Dave_Brown", "Eve_Black"},
                                      {"Alice_Smith", "Bob_Jones"})
    assert r["status"] == "PASS" and r["overlap"] == 0
    assert r["calibration_identities"] == 2 and r["xqlfw_identities"] == 2


def test_leakage_guard_fails_loudly_on_overlap():
    with pytest.raises(XqlfwLeakageError) as exc:
        assert_no_calibration_overlap({"Alice_Smith", "Dave_Brown"},
                                      {"Alice_Smith", "Bob_Jones"})
    msg = str(exc.value)
    assert "IDENTITY LEAKAGE" in msg
    assert "Alice_Smith" in msg               # names the offender
    assert "xqlfw-exclusion-list" in msg      # tells you how to fix it


def test_leakage_guard_reports_the_full_count_but_truncates_the_listing():
    cal = {f"Person_{i}" for i in range(50)}
    with pytest.raises(XqlfwLeakageError) as exc:
        assert_no_calibration_overlap(cal, cal)
    assert "50 identit" in str(exc.value)
    assert "and 40 more" in str(exc.value)


def test_leakage_guard_catches_a_single_shared_identity(built):
    """The realistic case: one LFW dev identity survives into XQLFW."""
    _, pairs, _, _ = built
    xq = identities_of(pairs)
    with pytest.raises(XqlfwLeakageError):
        assert_no_calibration_overlap({"Zoe_Grey", next(iter(xq))}, xq)


def test_read_identities_round_trips(tmp_path):
    p = tmp_path / "dev_identities.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["identity"])
        w.writerows([["A"], ["B"]])
    assert read_identities(p) == {"A", "B"}


def test_read_identities_rejects_a_file_without_the_column(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("wrong_header\nA\n", encoding="utf-8")
    with pytest.raises(XqlfwError, match="no 'identity' column"):
        read_identities(p)


# =========================================================================== #
# manifest / provenance
# =========================================================================== #
def test_manifest_records_provenance_and_leakage_state(built, tmp_path):
    assets, pairs, report, _ = built
    out = tmp_path / "out"
    m = save_xqlfw_pairs(pairs, out, assets=assets, seed=7, build_report=report,
                         leakage_report={"status": "PASS", "overlap": 0})

    saved = json.loads((out / "xqlfw_manifest.json").read_text(encoding="utf-8"))
    assert saved == m
    assert len(saved["source_assets"]["pairs_file_sha256"]) == 64
    assert len(saved["source_assets"]["database_sha256"]) == 64
    assert saved["seed"] == 7
    assert saved["leakage_check"]["status"] == "PASS"
    assert saved["validation"]["genuine"] == 3
    assert saved["validation"]["impostor"] == 3
    assert "TEST benchmark only" in saved["benchmark"]["role_in_this_study"]
    assert "clean-only" in saved["conditions_note"]
    assert "alpha_feasibility" in saved


def test_manifest_flags_an_unchecked_leakage_state(built, tmp_path):
    assets, pairs, report, _ = built
    m = save_xqlfw_pairs(pairs, tmp_path / "o", assets=assets, seed=7,
                         build_report=report, leakage_report=None)
    assert m["leakage_check"]["status"] == "NOT-RUN"


def test_existing_pairs_are_not_silently_overwritten(built, tmp_path):
    assets, pairs, report, _ = built
    out = tmp_path / "out"
    save_xqlfw_pairs(pairs, out, assets=assets, seed=7, build_report=report,
                     leakage_report=None)
    with pytest.raises(XqlfwError, match="already exists"):
        save_xqlfw_pairs(pairs, out, assets=assets, seed=7, build_report=report,
                         leakage_report=None)
    save_xqlfw_pairs(pairs, out, assets=assets, seed=7, build_report=report,
                     leakage_report=None, overwrite=True)


def test_identities_file_is_written_for_the_leakage_check(built, tmp_path):
    assets, pairs, report, _ = built
    out = tmp_path / "out"
    save_xqlfw_pairs(pairs, out, assets=assets, seed=7, build_report=report,
                     leakage_report=None)
    assert read_identities(out / "test_identities.csv") == set(IDENTITIES)


# =========================================================================== #
# condition handling
# =========================================================================== #
def test_clean_only_suppresses_the_synthetic_degradation():
    """XQLFW already encodes the quality gap; degrading again would confound it."""
    import argparse

    from research.degrade import CLEAN
    from research.features import resolve_conditions

    base = dict(lowres_size=32, down_interp="area", up_interp="linear")
    default = resolve_conditions(argparse.Namespace(**base))
    clean_only = resolve_conditions(argparse.Namespace(**base, clean_only=True))

    assert len(default) == 2                      # unchanged default behaviour
    assert [s.label for s in clean_only] == [CLEAN]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
