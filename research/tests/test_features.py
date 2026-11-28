"""Phase-3 tests: cache key, zip reading, failure policy, score joining."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.features import (  # noqa: E402
    FEATURE_FIELDS,
    SCORE_FIELDS,
    cache_key,
    decode_image,
    process_unit,
    read_image_bytes,
)
from research.degrade import DegradationSpec  # noqa: E402

MAIN = REPO_ROOT / "research" / "outputs" / "main_experiment"
has_pairs = (MAIN / "dev_pairs.csv").is_file()


# =========================================================================== #
# cache key
# =========================================================================== #
def test_cache_key_changes_with_every_component():
    base = dict(image_sha="a", condition="clean", det_sha="d", model_sha="m")
    k = cache_key(**base)
    assert len(k) == 64
    assert cache_key(**{**base, "image_sha": "b"}) != k       # different image
    assert cache_key(**{**base, "condition": "low"}) != k     # different condition
    assert cache_key(**{**base, "det_sha": "d2"}) != k        # different detector
    assert cache_key(**{**base, "model_sha": "m2"}) != k      # different model


def test_model_change_invalidates_the_cache():
    """Swapping the recognition model must not silently reuse old embeddings."""
    old = cache_key("img", "clean", "det", "model_v1")
    new = cache_key("img", "clean", "det", "model_v2")
    assert old != new


def test_role_is_excluded_by_default_but_can_be_included():
    shared = cache_key("img", "clean", "d", "m")
    assert cache_key("img", "clean", "d", "m", None) == shared
    ref = cache_key("img", "clean", "d", "m", "reference")
    prb = cache_key("img", "clean", "d", "m", "probe")
    assert ref != prb != shared


def test_cache_key_is_stable_across_calls():
    a = cache_key("x", "clean", "d", "m")
    b = cache_key("x", "clean", "d", "m")
    assert a == b


def test_no_detect_mode_has_a_separate_cache_key():
    detect = cache_key("x", "clean", "d", "m")
    no_detect = cache_key("x", "clean", "NO_DETECT", "m", no_detect=True)
    assert detect != no_detect


# =========================================================================== #
# required columns
# =========================================================================== #
def test_required_feature_columns_present():
    for c in ["feature_id", "split", "image_path", "identity", "role", "condition",
              "processing_success", "hard_failure_reason", "warning_reason",
              "face_count", "selected_bbox", "face_width", "face_height",
              "face_area", "blur_score", "brightness", "contrast", "det_score",
              "image_sha256", "model_sha256", "detector_sha256"]:
        assert c in FEATURE_FIELDS, c
    assert "embedding_index" in FEATURE_FIELDS   # embedding identifier


def test_required_score_columns_present():
    for c in ["pair_id", "split", "condition", "label", "reference_identity",
              "probe_identity", "reference_feature_id", "probe_feature_id",
              "similarity_score", "processing_success", "failure_reason",
              "probe_face_width", "probe_face_height", "probe_face_area",
              "probe_blur_score", "probe_brightness", "probe_contrast",
              "probe_det_score"]:
        assert c in SCORE_FIELDS, c


# =========================================================================== #
# zip-backed image reading
# =========================================================================== #
@pytest.mark.skipif(not has_pairs, reason="main-experiment pair list not generated")
def test_reads_images_directly_from_the_zip():
    with (MAIN / "dev_pairs.csv").open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    path = row["reference_path"]
    assert "::" in path and path.endswith(".jpg")
    img = decode_image(path)
    assert img is not None and img.ndim == 3 and img.shape[2] == 3


@pytest.mark.skipif(not has_pairs, reason="main-experiment pair list not generated")
def test_recorded_sha256_matches_the_bytes_in_the_zip():
    """Detects silently changed input data."""
    import hashlib

    with (MAIN / "dev_pairs.csv").open(encoding="utf-8") as fh:
        rows = [next(csv.DictReader(fh)) for _ in range(1)]
    for r in rows:
        got = hashlib.sha256(read_image_bytes(r["reference_path"])).hexdigest()
        assert got == r["reference_sha256"]


def test_missing_image_returns_none_rather_than_raising():
    assert decode_image("research/raw/lfw/lfw-dataset.zip::does/not/exist.jpg") is None
    assert decode_image("no/such/file.jpg") is None


def test_no_detect_processes_the_whole_image_without_detector(tmp_path):
    import cv2

    img = np.full((24, 20, 3), 127, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    p = tmp_path / "face.jpg"
    p.write_bytes(buf.tobytes())

    class Embedder:
        def embed(self, batch):
            assert batch.shape == (1, 112, 112, 3)
            out = np.zeros((1, 512), dtype=np.float32)
            out[0, 0] = 1.0
            return out

    emb, info = process_unit(str(p), DegradationSpec("clean"), None, Embedder(),
                             no_detect=True)
    assert emb is not None
    assert info["hard_failure_reason"] == ""
    assert info["face_count"] == 0
    assert info["quality"].face_width == ""
    assert info["quality"].det_score == ""
    assert isinstance(info["quality"].blur_score, float)


# =========================================================================== #
# failure policy on the score join
# =========================================================================== #
def _mini(tmp_path, feature_overrides=None):
    """Build a 1-pair mini experiment with controllable feature success."""
    import json

    det, mod = "DETSHA", "MODSHA"
    rk = cache_key("refsha", "clean", det, mod)
    pk = cache_key("prbsha", "clean", det, mod)

    with (tmp_path / "dev_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "pair_id", "split", "reference_path", "probe_path",
            "reference_identity", "probe_identity", "label", "pair_type",
            "orientation_seed", "reference_sha256", "probe_sha256"])
        w.writeheader()
        w.writerow({"pair_id": "dev_G000000", "split": "dev",
                    "reference_path": "a.jpg", "probe_path": "b.jpg",
                    "reference_identity": "X", "probe_identity": "X",
                    "label": 1, "pair_type": "genuine", "orientation_seed": 1,
                    "reference_sha256": "refsha", "probe_sha256": "prbsha"})

    ov = feature_overrides or {}
    rows = []
    for fid, sha, idx in ((rk, "refsha", 0), (pk, "prbsha", 1)):
        r = {k: "" for k in FEATURE_FIELDS}
        r.update(feature_id=fid, split="dev", image_path="x", identity="X",
                 role="reference", condition="clean", processing_success=1,
                 face_count=1, embedding_index=idx, embedding_store="dev_embeddings.npy",
                 image_sha256=sha, model_sha256=mod, detector_sha256=det,
                 blur_score=100.0, face_width=90, face_height=90, face_area=8100,
                 brightness=120.0, contrast=40.0, det_score=0.9)
        r.update(ov.get(fid, {}))
        rows.append(r)
    with (tmp_path / "dev_image_features.csv").open("w", newline="",
                                                    encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_FIELDS)
        w.writeheader()
        w.writerows(rows)

    v = np.zeros((2, 512), dtype=np.float32)
    v[0, 0] = v[1, 0] = 1.0                      # identical -> cosine 1.0
    np.save(tmp_path / "dev_embeddings.npy", v)
    return rk, pk


def _args(tmp_path):
    import argparse
    return argparse.Namespace(lowres_size=32, down_interp="area", up_interp="linear",
                              cache_key_includes_role=False)


def test_score_join_produces_similarity_when_both_sides_succeed(tmp_path):
    from research.features import run_scores

    _mini(tmp_path)
    res = run_scores("dev", tmp_path, _args(tmp_path))
    rows = list(csv.DictReader((tmp_path / "dev_scores.csv").open(encoding="utf-8")))
    clean = [r for r in rows if r["condition"] == "clean"][0]
    assert clean["processing_success"] == "1"
    assert float(clean["similarity_score"]) == pytest.approx(1.0, abs=1e-6)
    assert clean["probe_blur_score"] == "100.0"
    assert res["genuine_rows"] == 2          # one pair x two conditions


def test_failed_probe_is_kept_as_an_unscored_row_not_dropped(tmp_path):
    """Requirement: never silently remove failed rows."""
    from research.features import run_scores

    rk, pk = _mini(tmp_path, {})
    # rewrite the probe feature as a hard failure
    rows = list(csv.DictReader((tmp_path / "dev_image_features.csv").open(encoding="utf-8")))
    for r in rows:
        if r["feature_id"] == pk:
            r["processing_success"] = "0"
            r["hard_failure_reason"] = "detect: no face detected"
            r["embedding_index"] = ""
    with (tmp_path / "dev_image_features.csv").open("w", newline="",
                                                    encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_FIELDS)
        w.writeheader()
        w.writerows(rows)

    res = run_scores("dev", tmp_path, _args(tmp_path))
    out = list(csv.DictReader((tmp_path / "dev_scores.csv").open(encoding="utf-8")))
    assert len(out) == 2                       # rows kept, nothing dropped
    assert all(r["processing_success"] == "0" for r in out)
    assert all(r["similarity_score"] == "" for r in out)

    by_cond = {r["condition"]: r for r in out}
    # clean: the probe feature exists but failed -> the real failure reason
    assert by_cond["clean"]["failure_reason"] == "probe: detect: no face detected"
    # low-resolution: that condition was never featurised in this fixture, so the
    # join must say so rather than invent a score
    assert "missing feature row" in \
        by_cond["low_resolution_32px_area-linear"]["failure_reason"]
    assert res["genuine_processed"] == 0 and res["genuine_rows"] == 2


def test_missing_feature_row_is_reported_not_silently_scored(tmp_path):
    from research.features import run_scores

    _mini(tmp_path)
    rows = list(csv.DictReader((tmp_path / "dev_image_features.csv").open(encoding="utf-8")))
    with (tmp_path / "dev_image_features.csv").open("w", newline="",
                                                    encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_FIELDS)
        w.writeheader()
        w.writerows(rows[:1])                  # drop the probe feature entirely

    run_scores("dev", tmp_path, _args(tmp_path))
    out = list(csv.DictReader((tmp_path / "dev_scores.csv").open(encoding="utf-8")))
    assert all(r["processing_success"] == "0" for r in out)
    assert all("missing feature row" in r["failure_reason"] for r in out)


def test_pair_id_is_stable_across_conditions(tmp_path):
    from research.features import run_scores

    _mini(tmp_path)
    run_scores("dev", tmp_path, _args(tmp_path))
    rows = list(csv.DictReader((tmp_path / "dev_scores.csv").open(encoding="utf-8")))
    assert {r["condition"] for r in rows} == {"clean", "low_resolution_32px_area-linear"}
    assert {r["pair_id"] for r in rows} == {"dev_G000000"}
    assert all(r["reference_condition"] == "clean" for r in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_all_images_failing_yields_an_all_failure_score_file(tmp_path):
    """A misconfigured detector must report itself, not crash on a missing store."""
    from research.features import run_scores

    rk, pk = _mini(tmp_path)
    rows = list(csv.DictReader((tmp_path / "dev_image_features.csv").open(encoding="utf-8")))
    for r in rows:
        r["processing_success"] = "0"
        r["hard_failure_reason"] = "detect: no face detected"
        r["embedding_index"] = ""
    with (tmp_path / "dev_image_features.csv").open("w", newline="",
                                                    encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "dev_embeddings.npy").unlink()          # nothing embedded at all

    res = run_scores("dev", tmp_path, _args(tmp_path))
    out = list(csv.DictReader((tmp_path / "dev_scores.csv").open(encoding="utf-8")))
    assert len(out) == 2 and res["processed"] == 0
    assert all(r["processing_success"] == "0" for r in out)


def test_missing_store_with_successful_rows_is_an_error_not_a_silent_zero(tmp_path):
    """Inconsistent artefacts must fail loudly rather than score against nothing."""
    from research.features import FeatureError, run_scores

    _mini(tmp_path)                                     # rows claim success
    (tmp_path / "dev_embeddings.npy").unlink()
    with pytest.raises(FeatureError, match="inconsistent"):
        run_scores("dev", tmp_path, _args(tmp_path))
