"""Unit tests for the research package.

Run:  python -m pytest research/tests -q
      python research/tests/test_research.py     (no pytest required)

Tests that need optional dependencies (insightface, scikit-image) skip cleanly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.align import ARC_FACE_DST, align_face, estimate_align_matrix, umeyama_similarity
from research.detector_config import (
    DetectorConfigError,
    format_resolution_log,
    list_detector_files,
    resolve_detector,
)
from research.embedder import EmbedderError, ResearchFaceEmbedder, cosine_similarity

MODEL = REPO_ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"
MODELS_DIR = REPO_ROOT / "models" / "buffalo_l"
has_model = MODEL.is_file()


# =========================================================================== #
# Phase 2 — detector configuration
# =========================================================================== #
def _make_pack(tmp_path: Path, names: list[str]) -> Path:
    d = tmp_path / "pack"
    d.mkdir()
    for n in names:
        (d / n).write_bytes(b"")
    return d


def test_valid_detector_config_resolves_exactly(tmp_path):
    """Required test 1: a valid configuration loads successfully."""
    d = _make_pack(tmp_path, ["det_10g.onnx", "w600k_r50.onnx"])
    res = resolve_detector("det_10g", d, strict=True)
    assert res.exact_match is True
    assert res.resolved == "det_10g"
    assert res.is_substitution is False
    assert res.resolved_path == d / "det_10g.onnx"


def test_invalid_detector_config_raises_clear_error_in_strict_mode(tmp_path):
    """Required test 2: an invalid configuration produces an actionable error."""
    d = _make_pack(tmp_path, ["det_10g.onnx"])
    with pytest.raises(DetectorConfigError) as exc:
        resolve_detector("scrfd_34g", d, strict=True)
    msg = str(exc.value)
    assert "scrfd_34g" in msg          # names what was requested
    assert "det_10g" in msg            # names what is available
    assert "INSIGHTFACE_DETECTOR_BACKEND" in msg  # tells the user how to fix it


def test_substitution_is_never_silent(tmp_path):
    """Required test 3: the app must not silently switch detector."""
    d = _make_pack(tmp_path, ["det_10g.onnx"])
    res = resolve_detector("scrfd_34g", d, strict=False)
    assert res.is_substitution is True          # flagged, not hidden
    assert res.exact_match is False
    assert "not found" in res.reason
    line = format_resolution_log(res, providers=["CPUExecutionProvider"])
    assert "substitution=True" in line
    assert "requested=scrfd_34g" in line
    assert "resolved=det_10g" in line


def test_ambiguous_request_refuses_to_guess(tmp_path):
    d = _make_pack(tmp_path, ["det_10g.onnx", "det_2.5g.onnx"])
    res = resolve_detector("scrfd_34g", d, strict=False)
    assert res.resolved is None
    assert "refusing to guess" in res.reason.lower()


def test_missing_detector_file_always_raises(tmp_path):
    d = _make_pack(tmp_path, ["w600k_r50.onnx"])  # recognition only, no detector
    with pytest.raises(DetectorConfigError):
        resolve_detector("det_10g", d, strict=False)


def test_recognition_model_is_not_classified_as_detector(tmp_path):
    d = _make_pack(tmp_path, ["det_10g.onnx", "w600k_r50.onnx", "genderage.onnx"])
    stems = {p.stem for p in list_detector_files(d)}
    assert stems == {"det_10g"}


@pytest.mark.skipif(not MODELS_DIR.is_dir(), reason="model pack not present")
def test_real_repository_state_matches_audit():
    """Documents the actual repository state that motivated this fix."""
    stems = {p.stem for p in list_detector_files(MODELS_DIR)}
    assert "det_10g" in stems
    assert "scrfd_34g" not in stems      # the configured detector is genuinely absent
    res = resolve_detector("scrfd_34g", MODELS_DIR, strict=False)
    assert res.is_substitution is True


# =========================================================================== #
# alignment
# =========================================================================== #
def test_umeyama_recovers_known_similarity_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, size=(5, 2))
    theta, scale, tx, ty = 0.3, 1.7, 12.0, -5.0
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    dst = (scale * src @ R.T) + np.array([tx, ty])

    m = umeyama_similarity(src, dst)
    got = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(got, dst, atol=1e-8)
    assert np.isclose(np.sqrt(np.linalg.det(m[:, :2])), scale, atol=1e-8)


def test_identity_landmarks_map_to_template():
    m = estimate_align_matrix(ARC_FACE_DST.astype(np.float64))
    got = ARC_FACE_DST @ m[:, :2].T + m[:, 2]
    assert np.allclose(got, ARC_FACE_DST, atol=1e-6)


def test_align_rejects_wrong_landmark_shape():
    with pytest.raises(ValueError):
        estimate_align_matrix(np.zeros((3, 2)))


def test_align_matches_skimage_when_available():
    """Equivalence with the production implementation (skimage-based)."""
    skimage = pytest.importorskip("skimage.transform", reason="scikit-image not installed")
    rng = np.random.default_rng(7)
    kps = ARC_FACE_DST.astype(np.float64) + rng.normal(0, 6, size=(5, 2))

    tform = skimage.SimilarityTransform()
    tform.estimate(kps, ARC_FACE_DST)
    expected = tform.params[:2]

    assert np.allclose(estimate_align_matrix(kps), expected, atol=1e-6)


def test_align_face_output_shape():
    pytest.importorskip("cv2")
    img = np.full((300, 300, 3), 127, dtype=np.uint8)
    kps = ARC_FACE_DST.astype(np.float64) * 2.0 + 40.0
    out = align_face(img, kps)
    assert out.shape == (112, 112, 3)
    assert out.dtype == np.uint8


# =========================================================================== #
# Phase 3 — embedder contract
# =========================================================================== #
@pytest.mark.skipif(not has_model, reason="recognition model not present")
class TestEmbedderContract:
    @pytest.fixture(scope="class")
    def emb(self):
        return ResearchFaceEmbedder(str(MODEL), ["CPUExecutionProvider"])

    @staticmethod
    def _faces(n: int = 3) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, size=(n, 112, 112, 3), dtype=np.uint8)

    def test_shape_dtype_and_normalisation(self, emb):
        v = emb.embed(self._faces(3))
        assert v.shape == (3, 512)
        assert v.dtype == np.float32
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert np.isfinite(v).all()

    def test_single_image_keeps_rank_two(self, emb):
        """The ONNX production path squeezes N==1; this wrapper must not."""
        assert emb.embed(self._faces(1)).shape == (1, 512)
        assert emb.embed(self._faces(1)[0]).shape == (1, 512)

    def test_empty_batch(self, emb):
        out = emb.embed(np.zeros((0, 112, 112, 3), dtype=np.uint8))
        assert out.shape == (0, 512)
        assert out.dtype == np.float32

    def test_deterministic(self, emb):
        x = self._faces(2)
        assert np.array_equal(emb.embed(x), emb.embed(x))

    def test_rejects_wrong_spatial_size(self, emb):
        with pytest.raises(EmbedderError):
            emb.embed(np.zeros((1, 96, 96, 3), dtype=np.uint8))

    def test_rejects_nchw_input(self, emb):
        """Guards against silently accepting production's NCHW layout."""
        with pytest.raises(EmbedderError):
            emb.embed(np.zeros((1, 3, 112, 112), dtype=np.uint8))

    def test_rejects_non_finite_input(self, emb):
        x = np.zeros((1, 112, 112, 3), dtype=np.float32)
        x[0, 0, 0, 0] = np.nan
        with pytest.raises(EmbedderError):
            emb.embed(x)

    def test_model_does_not_self_normalise(self, emb):
        """Documents why normalisation belongs in the wrapper."""
        norms = emb.raw_norms(self._faces(3))
        assert not np.allclose(norms, 1.0, atol=1e-2)

    def test_cosine_of_identical_embeddings_is_one(self, emb):
        v = emb.embed(self._faces(2))
        assert np.allclose(cosine_similarity(v, v), 1.0, atol=1e-5)

    def test_cosine_range(self, emb):
        v = emb.embed(self._faces(4))
        s = cosine_similarity(v[:2], v[2:])
        assert np.all(s >= -1.0 - 1e-6) and np.all(s <= 1.0 + 1e-6)

    def test_info_records_provenance(self, emb):
        info = emb.info.as_dict()
        assert len(info["model_sha256"]) == 64
        assert info["embedding_dim"] == 512
        assert info["active_providers"]


def test_missing_model_raises_clear_error():
    with pytest.raises(EmbedderError, match="not found"):
        ResearchFaceEmbedder("/nonexistent/model.onnx")


# =========================================================================== #
# Phase 4 — pair construction determinism
# =========================================================================== #
def test_pair_building_is_reproducible_and_deduplicated(tmp_path):
    from research.pilot import build_pairs

    identities = {
        f"id{i}": [tmp_path / f"id{i}" / f"{j}.jpg" for j in range(4)] for i in range(6)
    }
    kw = dict(n_genuine=10, n_impostor=10, seed=42, max_pairs_per_identity=3)
    a = build_pairs(identities, **kw)
    b = build_pairs(identities, **kw)

    assert [p.pair_id for p in a] == [p.pair_id for p in b]
    assert [p.path_a for p in a] == [p.path_a for p in b]

    keys = {tuple(sorted((p.path_a, p.path_b))) for p in a}
    assert len(keys) == len(a)                                  # no duplicate pairs
    assert all(p.identity_a == p.identity_b for p in a if p.label == 1)
    assert all(p.identity_a != p.identity_b for p in a if p.label == 0)


def test_pilot_refuses_employee_data(tmp_path):
    from research.pilot import PilotError, assert_data_policy

    bad = tmp_path / "known_faces" / "PD_2"
    bad.mkdir(parents=True)
    with pytest.raises(PilotError, match="known_faces"):
        assert_data_policy(bad)

    ok = tmp_path / "public_dataset"
    ok.mkdir()
    assert_data_policy(ok)  # must not raise


# =========================================================================== #
# controlled degradation — clean + low_resolution only
# =========================================================================== #
from research.degrade import (  # noqa: E402
    CLEAN,
    CONDITIONS,
    LOW_RESOLUTION,
    DegradationSpec,
    apply_degradation,
    parse_conditions,
)


def test_only_two_conditions_exist():
    """Scope guard: blur/noise/JPEG/brightness must NOT be present yet."""
    assert CONDITIONS == (CLEAN, LOW_RESOLUTION)


def test_clean_is_identity_but_returns_a_copy():
    img = np.arange(200 * 200 * 3, dtype=np.uint8).reshape(200, 200, 3)
    out = apply_degradation(img, DegradationSpec(CLEAN))
    assert np.array_equal(out, img)
    assert out is not img  # caller can never mutate the source


def test_low_resolution_preserves_shape_and_changes_content():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(160, 200, 3), dtype=np.uint8)
    out = apply_degradation(img, DegradationSpec(LOW_RESOLUTION, 16, "area", "linear"))
    assert out.shape == img.shape
    assert out.dtype == img.dtype
    assert not np.array_equal(out, img)


def test_low_resolution_is_deterministic():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(120, 120, 3), dtype=np.uint8)
    spec = DegradationSpec(LOW_RESOLUTION, 24, "area", "linear")
    assert np.array_equal(apply_degradation(img, spec), apply_degradation(img, spec))


def test_smaller_size_destroys_more_detail():
    """Monotonicity sanity check: harsher downsample => further from original."""
    pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    d16 = apply_degradation(img, DegradationSpec(LOW_RESOLUTION, 16, "area", "linear"))
    d64 = apply_degradation(img, DegradationSpec(LOW_RESOLUTION, 64, "area", "linear"))
    err16 = float(np.mean(np.abs(d16.astype(float) - img.astype(float))))
    err64 = float(np.mean(np.abs(d64.astype(float) - img.astype(float))))
    assert err16 > err64


def test_interpolation_is_configurable_and_affects_output():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    a = apply_degradation(img, DegradationSpec(LOW_RESOLUTION, 32, "area", "nearest"))
    b = apply_degradation(img, DegradationSpec(LOW_RESOLUTION, 32, "area", "cubic"))
    assert not np.array_equal(a, b)


def test_spec_validation():
    with pytest.raises(ValueError):
        DegradationSpec("blur", 32)                      # unsupported condition
    with pytest.raises(ValueError):
        DegradationSpec(LOW_RESOLUTION, None)            # size required
    with pytest.raises(ValueError):
        DegradationSpec(LOW_RESOLUTION, 1)               # size too small
    with pytest.raises(KeyError):
        DegradationSpec(LOW_RESOLUTION, 32, "bogus")     # unknown interpolation


def test_spec_row_carries_all_parameters():
    """Every output row must record the degradation parameters."""
    row = DegradationSpec(LOW_RESOLUTION, 32, "area", "linear").as_row()
    assert row["degradation_condition"] == LOW_RESOLUTION
    assert row["degradation_size_px"] == 32
    assert row["degradation_down_interp"] == "area"
    assert row["degradation_up_interp"] == "linear"
    assert row["degradation_label"] == "low_resolution_32px_area-linear"

    clean_row = DegradationSpec(CLEAN).as_row()
    assert clean_row["degradation_condition"] == CLEAN
    assert clean_row["degradation_size_px"] == ""


def test_parse_conditions_yields_clean_then_lowres():
    specs = parse_conditions(32, "area", "linear")
    assert [s.condition for s in specs] == [CLEAN, LOW_RESOLUTION]


# =========================================================================== #
# detector verification against the ACTUAL loaded artifact
# =========================================================================== #
from research.detector_config import verify_resolved_detector  # noqa: E402


class _FakeDetModel:
    def __init__(self, path, taskname="detection"):
        self.model_file = path
        self.taskname = taskname
        self.input_shape = [1, 3, "?", "?"]


class _FakeApp:
    def __init__(self, path):
        self.det_model = _FakeDetModel(path)


def test_verify_resolved_detector_accepts_expected_file():
    facts = verify_resolved_detector(
        _FakeApp("/models/buffalo_l/det_10g.onnx"), "det_10g.onnx", strict=True
    )
    assert facts["matches"] is True
    assert facts["actual_detector_file"] == "det_10g.onnx"


def test_verify_resolved_detector_fails_on_substitution_when_strict():
    """Research runs MUST fail when substitution would occur."""
    with pytest.raises(DetectorConfigError, match="substitution"):
        verify_resolved_detector(
            _FakeApp("/models/buffalo_l/det_2.5g.onnx"), "det_10g.onnx", strict=True
        )


def test_verify_resolved_detector_reports_without_raising_when_not_strict():
    facts = verify_resolved_detector(
        _FakeApp("/models/buffalo_l/det_2.5g.onnx"), "det_10g.onnx", strict=False
    )
    assert facts["matches"] is False  # reported, not hidden


def test_verify_resolved_detector_requires_a_detection_model():
    class _Empty:
        det_model = None

    with pytest.raises(DetectorConfigError, match="no det_model"):
        verify_resolved_detector(_Empty(), "det_10g.onnx", strict=True)


@pytest.mark.skipif(
    __import__("importlib.util", fromlist=["util"]).find_spec("insightface") is None,
    reason="insightface not installed",
)
def test_insightface_has_no_det_name_parameter():
    """Documents the empirical finding that det_name is inert in insightface."""
    import inspect

    from research._compat import ensure_insightface_importable

    ensure_insightface_importable()
    from insightface.app import FaceAnalysis

    params = inspect.signature(FaceAnalysis.__init__).parameters
    assert "det_name" not in params, (
        "If this fails, insightface gained a det_name parameter and "
        "research/detector_config.py's documented correction must be revisited."
    )


# =========================================================================== #
# dataset sufficiency, capacity and pair-count validation  (tests A-G)
# =========================================================================== #
from research.pilot import (  # noqa: E402
    PilotError,
    build_pairs,
    compute_pair_capacity,
    inventory_identities,
    validate_pair_counts,
)


def _ds(spec: dict[str, int]) -> dict[str, list[Path]]:
    """Build a fake ``{identity: [paths]}`` dataset from ``{identity: n_images}``."""
    return {k: [Path(f"/ds/{k}/{i}.jpg") for i in range(n)] for k, n in spec.items()}


def _validate(pairs, cap, g, i, allow=False):
    return validate_pair_counts(
        pairs, cap, requested_genuine=g, requested_impostor=i, allow_shortfall=allow
    )


# ---- A. two identities, one image each -------------------------------------
def test_A_two_identities_one_image_each_capacity():
    ds = _ds({"a": 1, "b": 1})
    cap = compute_pair_capacity(ds, max_pairs_per_identity=4)
    assert cap.identities_total == 2
    assert cap.images_total == 2
    assert cap.identities_eligible_for_genuine == 0
    assert cap.genuine_available == 0          # zero genuine pairs possible
    assert cap.impostor_available == 1         # exactly one impostor pair


def test_A_requesting_genuine_pairs_must_fail():
    """This is the exact scenario that previously ran silently."""
    ds = _ds({"a": 1, "b": 1})
    cap = compute_pair_capacity(ds, 4)
    pairs = build_pairs(ds, n_genuine=12, n_impostor=12, seed=1, max_pairs_per_identity=4)
    assert sum(p.label for p in pairs) == 0

    with pytest.raises(PilotError) as exc:
        _validate(pairs, cap, 12, 12)
    msg = str(exc.value)
    assert "requested=   12" in msg              # requested count
    assert "available=    0" in msg              # available count
    assert "generated=    0" in msg              # generated count
    assert "identities total                : 2" in msg
    assert "identities with >= 2 images     : 0" in msg
    assert "RECOMMENDED CORRECTIVE ACTION" in msg
    assert "at least 2 images per identity" in msg
    assert "--allow-pair-shortfall" in msg


# ---- B. multiple identities with two images each ---------------------------
def test_B_multiple_identities_two_images_each_succeeds():
    ds = _ds({f"id{i}": 2 for i in range(10)})
    cap = compute_pair_capacity(ds, max_pairs_per_identity=4)
    assert cap.identities_eligible_for_genuine == 10
    assert cap.genuine_available == 10                       # C(2,2)=1 each
    pairs = build_pairs(ds, n_genuine=8, n_impostor=12, seed=7, max_pairs_per_identity=4)
    rep = _validate(pairs, cap, 8, 12)
    assert rep["pair_count_validation_passed"] is True
    assert rep["genuine_generated"] == 8
    assert rep["impostor_generated"] == 12
    assert all(p.identity_a == p.identity_b for p in pairs if p.label == 1)
    assert all(p.identity_a != p.identity_b for p in pairs if p.label == 0)


# ---- C. request exceeds capacity ------------------------------------------
def test_C_exceeding_capacity_fails_without_flag():
    ds = _ds({f"id{i}": 2 for i in range(3)})
    cap = compute_pair_capacity(ds, 4)
    pairs = build_pairs(ds, n_genuine=50, n_impostor=50, seed=3, max_pairs_per_identity=4)
    with pytest.raises(PilotError, match="PAIR COUNT VALIDATION FAILED"):
        _validate(pairs, cap, 50, 50)


def test_C_exceeding_capacity_continues_with_flag(caplog):
    ds = _ds({f"id{i}": 2 for i in range(3)})
    cap = compute_pair_capacity(ds, 4)
    pairs = build_pairs(ds, n_genuine=50, n_impostor=50, seed=3, max_pairs_per_identity=4)
    with caplog.at_level("WARNING"):
        rep = _validate(pairs, cap, 50, 50, allow=True)
    assert rep["pair_count_validation_passed"] is False
    assert rep["allow_pair_shortfall"] is True
    assert rep["genuine_shortfall"] > 0
    assert "CONTINUING WITH A REDUCED EXPERIMENT" in caplog.text


# ---- D. exact match when sufficient ---------------------------------------
@pytest.mark.parametrize("g,i", [(1, 1), (5, 5), (12, 12), (20, 25)])
def test_D_generates_exactly_the_requested_count(g, i):
    ds = _ds({f"id{n}": 4 for n in range(15)})
    pairs = build_pairs(ds, n_genuine=g, n_impostor=i, seed=11, max_pairs_per_identity=8)
    assert sum(p.label for p in pairs) == g
    assert sum(1 for p in pairs if p.label == 0) == i


def test_D_no_silent_reduction_of_request():
    ds = _ds({f"id{n}": 3 for n in range(12)})
    cap = compute_pair_capacity(ds, 6)
    pairs = build_pairs(ds, n_genuine=15, n_impostor=15, seed=5, max_pairs_per_identity=6)
    rep = _validate(pairs, cap, 15, 15)
    assert rep["genuine_generated"] == rep["genuine_requested"] == 15
    assert rep["impostor_generated"] == rep["impostor_requested"] == 15


# ---- E. duplicates and reversed duplicates --------------------------------
def test_E_no_duplicate_or_reversed_duplicate_pairs():
    ds = _ds({f"id{n}": 4 for n in range(12)})
    pairs = build_pairs(ds, n_genuine=20, n_impostor=20, seed=13, max_pairs_per_identity=8)
    keys = [tuple(sorted((p.path_a, p.path_b))) for p in pairs]
    assert len(keys) == len(set(keys))                       # no dup, no reversed dup
    assert all(p.path_a != p.path_b for p in pairs)          # never an image with itself


def test_E_reversed_pair_is_detected_as_duplicate():
    from research.pilot import _pair_key

    assert _pair_key("/x/a.jpg", "/x/b.jpg") == _pair_key("/x/b.jpg", "/x/a.jpg")


# ---- F / G. seed behaviour -------------------------------------------------
def test_F_same_seed_same_pair_list():
    ds = _ds({f"id{n}": 4 for n in range(10)})
    kw = dict(n_genuine=10, n_impostor=10, seed=99, max_pairs_per_identity=6)
    a, b = build_pairs(ds, **kw), build_pairs(ds, **kw)
    assert [(p.pair_id, p.path_a, p.path_b, p.label) for p in a] == [
        (p.pair_id, p.path_a, p.path_b, p.label) for p in b
    ]


def test_G_different_seed_can_differ_but_stays_valid():
    ds = _ds({f"id{n}": 4 for n in range(10)})
    kw = dict(n_genuine=10, n_impostor=10, max_pairs_per_identity=6)
    a = build_pairs(ds, seed=1, **kw)
    b = build_pairs(ds, seed=2, **kw)
    assert [(p.path_a, p.path_b) for p in a] != [(p.path_a, p.path_b) for p in b]
    for pairs in (a, b):                                     # both remain valid
        assert sum(p.label for p in pairs) == 10
        assert sum(1 for p in pairs if p.label == 0) == 10
        keys = [tuple(sorted((p.path_a, p.path_b))) for p in pairs]
        assert len(keys) == len(set(keys))


# ---- inventory -------------------------------------------------------------
def test_inventory_records_required_fields():
    ds = _ds({"solo": 1, "pair": 2, "many": 5})
    inv = {r.identity: r for r in inventory_identities(ds, max_pairs_per_identity=3)}
    assert inv["solo"].image_count == 1
    assert inv["solo"].max_possible_genuine_pairs == 0
    assert inv["solo"].eligible_for_genuine is False
    assert inv["pair"].max_possible_genuine_pairs == 1
    assert inv["pair"].eligible_for_genuine is True
    assert inv["many"].max_possible_genuine_pairs == 10      # C(5,2)
    assert inv["many"].capped_genuine_pairs == 3             # capped


def test_impostor_capacity_respects_per_identity_cap():
    ds = _ds({f"id{n}": 10 for n in range(4)})
    uncapped = compute_pair_capacity(ds, max_pairs_per_identity=1000)
    assert uncapped.impostor_available_uncapped == 600       # (40^2 - 4*100)/2
    capped = compute_pair_capacity(ds, max_pairs_per_identity=2)
    assert capped.impostor_available == 4                    # floor(4*2/2)


def test_capacity_bound_is_actually_reachable():
    """The generator must reach the capacity the calculator advertises."""
    ds = _ds({f"id{n}": 3 for n in range(6)})
    cap = compute_pair_capacity(ds, max_pairs_per_identity=3)
    pairs = build_pairs(ds, n_genuine=999, n_impostor=999, seed=4, max_pairs_per_identity=3)
    assert sum(p.label for p in pairs) == cap.genuine_available
    assert sum(1 for p in pairs if p.label == 0) == cap.impostor_available


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
