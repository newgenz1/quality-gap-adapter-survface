"""QMUL-SurvFace adapter: layout inspection, protocol parsing, pair schema.

The real archive is a 389 MB Google Drive download, so these tests build a
synthetic distribution covering every protocol format the reader accepts.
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
from research.survface_prepare import (  # noqa: E402
    SurvFaceError,
    autodetect_tables,
    build_image_index,
    build_pairs,
    extract_identity,
    inspect_layout,
    locate_assets,
    parse_protocol_table,
    save_survface_pairs,
)


def _jpeg(seed: int) -> bytes:
    import cv2

    rng = np.random.default_rng(seed)
    ok, buf = cv2.imencode(".jpg", rng.integers(0, 255, (24, 20, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


# identities 0001..0004, two images each
IMAGES = [f"{i:04d}_{j:03d}_cam.jpg" for i in range(1, 5) for j in (1, 2)]
IMAGES.append("0001_003_cam.jpg")          # third image of identity 0001
POSITIVE = [(f"{i:04d}_001_cam.jpg", f"{i:04d}_002_cam.jpg") for i in range(1, 5)]
NEGATIVE = [("0001_001_cam.jpg", "0002_002_cam.jpg"),
            ("0002_001_cam.jpg", "0003_002_cam.jpg"),
            ("0003_001_cam.jpg", "0004_002_cam.jpg"),
            ("0004_001_cam.jpg", "0001_002_cam.jpg")]


def _txt(rows) -> str:
    return "".join(f"{a},{b}\n" for a, b in rows)


@pytest.fixture()
def mini(tmp_path) -> Path:
    """Synthetic SurvFace distribution with .txt protocol tables."""
    raw = tmp_path / "survface"
    raw.mkdir()
    with zipfile.ZipFile(raw / "QMUL-SurvFace.zip", "w") as zf:
        for n, img in enumerate(IMAGES):
            zf.writestr(f"QMUL-SurvFace/Face_Verification_Test_Set/"
                        f"verification_images/{img}", _jpeg(n))
        zf.writestr("QMUL-SurvFace/Face_Verification_Test_Set/"
                    "positive_pairs_names.txt", _txt(POSITIVE))
        zf.writestr("QMUL-SurvFace/Face_Verification_Test_Set/"
                    "negative_pairs_names.txt", _txt(NEGATIVE))
    return raw


@pytest.fixture()
def reader():
    def _r(path: str) -> bytes:
        z, m = path.split("::", 1)
        with zipfile.ZipFile(Path(z)) as zf:
            return zf.read(m)
    return _r


# =========================================================================== #
# graceful failure
# =========================================================================== #
def test_missing_dataset_explains_the_manual_download(tmp_path):
    with pytest.raises(SurvFaceError) as exc:
        locate_assets(tmp_path / "absent")
    msg = str(exc.value)
    assert "qmul-survface.github.io" in msg
    assert "Google Drive" in msg
    assert "cannot be fetched non-interactively" in msg
    assert "academic research purposes only" in msg      # licence is surfaced


def test_locate_finds_the_archive(mini):
    a = locate_assets(mini)
    assert a.kind == "zip" and a.root.name == "QMUL-SurvFace.zip"


# =========================================================================== #
# inspection
# =========================================================================== #
def test_inspect_reports_the_real_layout(mini):
    info = inspect_layout(locate_assets(mini))
    assert info["images"] == len(IMAGES) == 9
    assert info["protocol_table_candidates"]["positive"]
    assert info["protocol_table_candidates"]["negative"]
    assert info["example_images"]


def test_autodetect_picks_one_table_per_class(mini):
    pos, neg = autodetect_tables(locate_assets(mini))
    assert "positive" in pos and "negative" in neg


def test_ambiguous_tables_are_refused_with_guidance(tmp_path):
    raw = tmp_path / "sf"
    raw.mkdir()
    with zipfile.ZipFile(raw / "QMUL-SurvFace.zip", "w") as zf:
        zf.writestr("a/positive_pairs.txt", "x.jpg,y.jpg\n")
        zf.writestr("a/positive_pairs_v2.txt", "x.jpg,y.jpg\n")
        zf.writestr("a/negative_pairs.txt", "x.jpg,z.jpg\n")
        zf.writestr("a/img/x.jpg", b"")
    with pytest.raises(SurvFaceError, match="Could not unambiguously"):
        autodetect_tables(locate_assets(raw))


# =========================================================================== #
# protocol parsing across formats
# =========================================================================== #
def test_parses_csv_and_whitespace_tables():
    assert parse_protocol_table(b"a.jpg,b.jpg\n", "p.csv") == [("a.jpg", "b.jpg")]
    assert parse_protocol_table(b"a.jpg\tb.jpg\n", "p.txt") == [("a.jpg", "b.jpg")]
    assert parse_protocol_table(b"a.jpg b.jpg\n", "p.txt") == [("a.jpg", "b.jpg")]


def test_comments_and_blank_lines_are_skipped():
    rows = parse_protocol_table(b"# header\n\na.jpg,b.jpg\n", "p.txt")
    assert rows == [("a.jpg", "b.jpg")]


def test_row_without_two_image_names_is_a_hard_error():
    with pytest.raises(SurvFaceError, match="line 1"):
        parse_protocol_table(b"only_one_field\n", "p.txt")


def test_empty_table_is_rejected():
    with pytest.raises(SurvFaceError, match="no pair rows"):
        parse_protocol_table(b"# nothing\n", "p.txt")


def test_mat_protocol_is_parsed_when_scipy_is_available(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    p = tmp_path / "positive_pairs_names.mat"
    scipy_io.savemat(p, {"pairs": np.array([["a.jpg", "b.jpg"],
                                            ["c.jpg", "d.jpg"]], dtype=object)})
    rows = parse_protocol_table(p.read_bytes(), p.name)
    assert rows == [("a.jpg", "b.jpg"), ("c.jpg", "d.jpg")]


def test_mat_without_a_pair_variable_names_what_it_found(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    p = tmp_path / "negative_pairs_names.mat"
    scipy_io.savemat(p, {"something_else": np.arange(4)})
    with pytest.raises(SurvFaceError, match="something_else"):
        parse_protocol_table(p.read_bytes(), p.name)


# =========================================================================== #
# identity parsing
# =========================================================================== #
def test_identity_is_the_leading_numeric_field():
    assert extract_identity("0012_034_cam.jpg") == "0012"
    assert extract_identity("7_1.jpg") == "7"


def test_unparsable_identity_returns_none():
    assert extract_identity("no_leading_digits.jpg") is None


def test_unparsable_identity_is_a_hard_error_because_bootstrap_needs_clusters(
        mini, reader):
    assets = locate_assets(mini)
    index = build_image_index(assets)
    with pytest.raises(SurvFaceError) as exc:
        build_pairs(POSITIVE, NEGATIVE, index, seed=1, reader=reader,
                    identity_pattern=r"^(?P<identity>ZZZ)")
    assert "identity-aware bootstrap" in str(exc.value)
    assert "understates the variance" in str(exc.value)


# =========================================================================== #
# pair construction
# =========================================================================== #
def test_pairs_have_the_pipeline_schema(mini, reader, tmp_path):
    assets = locate_assets(mini)
    pos, neg = autodetect_tables(assets)
    from research.survface_prepare import _read_member
    p = parse_protocol_table(_read_member(assets, pos), pos)
    n = parse_protocol_table(_read_member(assets, neg), neg)
    pairs, report = build_pairs(p, n, build_image_index(assets), seed=3,
                                reader=reader)

    m = save_survface_pairs(pairs, tmp_path / "o", assets=assets, seed=3,
                            build_report=report, tables=(pos, neg))
    with (tmp_path / "o" / "test_pairs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == PAIR_FIELDS
    assert len(rows) == 8
    assert m["validation"]["genuine"] == 4
    assert m["validation"]["impostor"] == 4


def test_label_comes_from_the_official_list(mini, reader):
    assets = locate_assets(mini)
    pairs, _ = build_pairs(POSITIVE, NEGATIVE, build_image_index(assets),
                           seed=1, reader=reader)
    for p in pairs:
        if p.label == 1:
            assert p.reference_identity == p.probe_identity
            assert p.pair_type == "genuine"
        else:
            assert p.reference_identity != p.probe_identity
            assert p.pair_type == "impostor"


def test_sha256_matches_the_bytes(mini, reader):
    assets = locate_assets(mini)
    pairs, _ = build_pairs(POSITIVE, NEGATIVE, build_image_index(assets),
                           seed=1, reader=reader)
    for p in pairs:
        assert p.reference_sha256 == hashlib.sha256(
            reader(p.reference_path)).hexdigest()


def test_missing_image_is_a_hard_error(mini, reader):
    assets = locate_assets(mini)
    with pytest.raises(SurvFaceError, match="not dropped silently"):
        build_pairs([("9999_001_cam.jpg", "9999_002_cam.jpg")], NEGATIVE,
                    build_image_index(assets), seed=1, reader=reader)


def test_conflict_between_official_label_and_filenames_is_recorded_not_hidden(
        mini, reader):
    """A 'negative' pair whose filenames imply one identity must be reported."""
    assets = locate_assets(mini)
    # same identity, but a pair that is NOT already in POSITIVE
    bad_negative = [("0001_001_cam.jpg", "0001_003_cam.jpg")]
    pairs, report = build_pairs(POSITIVE, bad_negative,
                                build_image_index(assets), seed=1, reader=reader)
    assert report["label_identity_conflicts"] == 1
    assert report["label_identity_conflict_examples"][0]["official_label"] == 0
    imp = [p for p in pairs if p.label == 0]
    assert imp and imp[0].reference_identity != imp[0].probe_identity


def test_pair_listed_in_both_lists_is_refused_as_contradictory(mini, reader):
    """Same pair as matched AND unmatched -> the benchmark contradicts itself."""
    assets = locate_assets(mini)
    with pytest.raises(SurvFaceError) as exc:
        build_pairs(POSITIVE, [POSITIVE[0]], build_image_index(assets),
                    seed=1, reader=reader)
    assert "BOTH the matched and unmatched lists" in str(exc.value)


def test_manifest_records_provenance_and_the_native_degradation_claim(
        mini, reader, tmp_path):
    assets = locate_assets(mini)
    pairs, report = build_pairs(POSITIVE, NEGATIVE, build_image_index(assets),
                                seed=5, reader=reader)
    m = save_survface_pairs(pairs, tmp_path / "o", assets=assets, seed=5,
                            build_report=report, tables=("p.txt", "n.txt"))
    saved = json.loads((tmp_path / "o" / "survface_manifest.json").read_text())
    assert saved == m
    assert len(saved["source_assets"]["archive_sha256"]) == 64
    assert "NOT synthesised" in saved["benchmark"]["degradation"]
    assert "academic research" in saved["benchmark"]["licence"]
    assert "clean-only" in saved["conditions_note"]
    assert "never from the filenames" in saved["identity_note"]
    assert "alpha_feasibility" in saved


def test_existing_pairs_are_not_silently_overwritten(mini, reader, tmp_path):
    assets = locate_assets(mini)
    pairs, report = build_pairs(POSITIVE, NEGATIVE, build_image_index(assets),
                                seed=1, reader=reader)
    kw = dict(assets=assets, seed=1, build_report=report, tables=("p", "n"))
    save_survface_pairs(pairs, tmp_path / "o", **kw)
    with pytest.raises(SurvFaceError, match="already exists"):
        save_survface_pairs(pairs, tmp_path / "o", **kw)
    save_survface_pairs(pairs, tmp_path / "o", overwrite=True, **kw)


def test_alpha_feasibility_flags_that_the_official_protocol_is_too_small():
    """~5,300 impostor pairs cannot support alpha=0.001; this must be stated."""
    from research.protocol import assess_alpha_feasibility

    f = assess_alpha_feasibility(5319)
    assert f["targets"]["0.01"]["available"] is True
    assert f["targets"]["0.001"]["available"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# =========================================================================== #
# training-set index: the calibration source that is disjoint from LFW/XQLFW
# =========================================================================== #
TRAIN_IMAGES = [f"{i:04d}_{j:03d}_cam.jpg" for i in range(10, 20) for j in range(1, 6)]
TRAIN_IMAGES.append("0020_001_cam.jpg")            # singleton: must be dropped


@pytest.fixture()
def mini_train(tmp_path) -> Path:
    raw = tmp_path / "survface_train"
    raw.mkdir()
    with zipfile.ZipFile(raw / "QMUL-SurvFace.zip", "w") as zf:
        for n, img in enumerate(TRAIN_IMAGES):
            zf.writestr(f"QMUL-SurvFace/training_set/{img}", _jpeg(1000 + n))
    return raw


def test_train_index_drops_singletons_and_caps_sampling(mini_train, reader):
    from research.survface_prepare import build_train_index

    by_id = build_train_index(locate_assets(mini_train), max_identities=6,
                              max_images_per_identity=3, seed=7, reader=reader)
    assert len(by_id) == 6                       # capped from 10 eligible
    assert "0020" not in by_id                   # one image only -> not usable
    assert all(2 <= len(v) <= 3 for v in by_id.values())
    assert all(ref.identity == ident
               for ident, refs in by_id.items() for ref in refs)


def test_train_index_is_reproducible_under_the_same_seed(mini_train, reader):
    from research.survface_prepare import build_train_index

    kw = dict(max_identities=4, max_images_per_identity=2, seed=7, reader=reader)
    a = build_train_index(locate_assets(mini_train), **kw)
    b = build_train_index(locate_assets(mini_train), **kw)
    assert a == b
    assert all(ref.sha256 == hashlib.sha256(reader(ref.path)).hexdigest()
               for refs in a.values() for ref in refs)


def test_train_index_says_where_the_training_split_must_live(mini, reader):
    """The verification-only archive has no training_set/ -> actionable error."""
    from research.survface_prepare import build_train_index

    with pytest.raises(SurvFaceError) as exc:
        build_train_index(locate_assets(mini), reader=reader)
    assert "training_set/" in str(exc.value)
