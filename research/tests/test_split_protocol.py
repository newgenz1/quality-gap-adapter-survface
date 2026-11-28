"""Phase-9 checklist items 1-12: split and pair-protocol correctness."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.protocol import (  # noqa: E402
    ProtocolError,
    assess_alpha_feasibility,
    generate_pairs,
    save_pairs,
    validate_pairs,
)
from research.split import (  # noqa: E402
    ImageRef,
    SplitError,
    assert_disjoint,
    band_of,
    check_capacity,
    create_split,
    load_split,
    save_split,
)


def ds(spec: dict[str, int]) -> dict[str, list[ImageRef]]:
    """``{identity: n_images}`` -> image index with deterministic fake hashes."""
    return {
        ident: [ImageRef(ident, f"/d/{ident}/{i:04d}.jpg", f"{ident}-{i:04d}-sha")
                for i in range(n)]
        for ident, n in spec.items()
    }


def uniform(k: int, n: int) -> dict[str, list[ImageRef]]:
    return ds({f"id{i:03d}": n for i in range(k)})


# =========================================================================== #
# 1-5  split
# =========================================================================== #
def test_1_dev_and_test_have_zero_intersection():
    r = create_split(uniform(60, 3), seed=20260727)
    dev, test = r.identity_sets()
    assert dev and test
    assert dev & test == set()
    assert_disjoint(dev, test)          # must not raise


def test_1b_assert_disjoint_detects_a_planted_overlap():
    with pytest.raises(SplitError, match="LEAKAGE ASSERTION FAILED"):
        assert_disjoint(["a", "b"], ["b", "c"])


def test_2_every_image_belongs_to_exactly_one_split():
    idx = uniform(40, 4)
    r = create_split(idx, seed=20260727)
    dev_p = [i.path for i in r.dev_images]
    test_p = [i.path for i in r.test_images]
    assert len(dev_p) == len(set(dev_p)) and len(test_p) == len(set(test_p))
    assert set(dev_p) & set(test_p) == set()
    all_p = {i.path for v in idx.values() for i in v}
    assert set(dev_p) | set(test_p) == all_p          # nothing lost
    # every image stays with its identity
    dev_ids, test_ids = r.identity_sets()
    assert all(i.identity in dev_ids for i in r.dev_images)
    assert all(i.identity in test_ids for i in r.test_images)


def test_3_same_seed_produces_the_same_split():
    a = create_split(uniform(50, 3), seed=20260727)
    b = create_split(uniform(50, 3), seed=20260727)
    assert [r.identity for r in a.dev] == [r.identity for r in b.dev]
    assert [r.identity for r in a.test] == [r.identity for r in b.test]


def test_4_different_seed_can_give_a_different_but_valid_split():
    a = create_split(uniform(60, 3), seed=1)
    b = create_split(uniform(60, 3), seed=2)
    assert [r.identity for r in a.dev] != [r.identity for r in b.dev]
    for r in (a, b):                                   # both still valid
        d, t = r.identity_sets()
        assert d & t == set()
        assert len(d) + len(t) == 60


def test_5_existing_split_cannot_be_overwritten_accidentally(tmp_path):
    r = create_split(uniform(30, 3), seed=20260727)
    save_split(r, tmp_path)
    with pytest.raises(SplitError, match="already exists"):
        save_split(r, tmp_path)
    save_split(r, tmp_path, overwrite=True)            # explicit flag works


def test_5b_saved_split_round_trips_and_reasserts_disjointness(tmp_path):
    r = create_split(uniform(30, 3), seed=20260727)
    m = save_split(r, tmp_path, dataset_archive_sha256="abc", image_root="zip::root")
    dev, test, manifest = load_split(tmp_path)
    assert set(dev) == {x.identity for x in r.dev}
    assert set(test) == {x.identity for x in r.test}
    assert manifest["split_seed"] == 20260727
    assert manifest["dataset_archive_sha256"] == "abc"
    assert "PASS" in manifest["leakage_assertion"]
    assert m["identity_list_hashes"]["dev"] != m["identity_list_hashes"]["test"]


def test_stratification_keeps_bands_in_both_splits():
    idx = {}
    idx.update(ds({f"a{i}": 2 for i in range(20)}))
    idx.update(ds({f"b{i}": 4 for i in range(20)}))
    idx.update(ds({f"c{i}": 12 for i in range(20)}))
    r = create_split(idx, seed=20260727, stratify=True)
    dev_bands = {x.band for x in r.dev}
    test_bands = {x.band for x in r.test}
    assert dev_bands == test_bands == {"b2", "b3_4", "b10plus"}
    assert band_of(2) == "b2" and band_of(7) == "b5_9" and band_of(99) == "b10plus"


def test_identities_below_min_images_are_recorded_not_dropped_silently():
    idx = {**uniform(10, 3), **ds({"solo": 1})}
    r = create_split(idx, seed=1, min_images=2)
    assert [x.identity for x in r.excluded] == ["solo"]
    d, t = r.identity_sets()
    assert "solo" not in d and "solo" not in t


def test_explicit_exclude_identities_are_removed_before_split():
    targets = {"id000", "id001"}
    r = create_split(uniform(10, 2), seed=1, exclude_identities=targets)
    kept = {x.identity for x in r.dev + r.test}
    excluded = {x.identity for x in r.excluded}
    assert not (kept & targets)
    assert targets <= excluded


def test_capacity_failure_is_fatal():
    r = create_split(uniform(10, 2), seed=1)
    with pytest.raises(SplitError, match="Insufficient split capacity"):
        check_capacity(r, min_genuine=1000, min_impostor=1000,
                       max_genuine_per_identity=4,
                       max_impostor_per_identity_pair=1)
    rep = check_capacity(r, min_genuine=1, min_impostor=1,
                         max_genuine_per_identity=4,
                         max_impostor_per_identity_pair=1)
    assert rep["dev"]["genuine_ok"] and rep["test"]["impostor_ok"]


# =========================================================================== #
# 6-12  pairs
# =========================================================================== #
def _pairs(k=40, n=4, g=30, i=200, seed=20260727, split="dev", **kw):
    return generate_pairs(uniform(k, n), split, n_genuine=g, n_impostor=i,
                          seed=seed, **kw)


def test_6_genuine_labels_match_same_identity():
    for p in _pairs():
        if p.label == 1:
            assert p.reference_identity == p.probe_identity
            assert p.pair_type == "genuine"
            assert p.reference_path != p.probe_path      # two DIFFERENT images


def test_7_impostor_labels_match_different_identities():
    for p in _pairs():
        if p.label == 0:
            assert p.reference_identity != p.probe_identity
            assert p.pair_type == "impostor"


def test_8_9_no_duplicate_and_no_reversed_duplicate_pairs():
    ps = _pairs()
    keys = [tuple(sorted((p.reference_path, p.probe_path))) for p in ps]
    assert len(keys) == len(set(keys))
    ids = [p.pair_id for p in ps]
    assert len(ids) == len(set(ids))


def test_9b_reversed_pair_is_recognised_as_the_same_key():
    from research.protocol import _key
    assert _key("/x/a.jpg", "/x/b.jpg") == _key("/x/b.jpg", "/x/a.jpg")


def test_10_no_cross_split_pairs():
    idx = uniform(60, 3)
    r = create_split(idx, seed=20260727)
    dev_ids, test_ids = r.identity_sets()
    dev_idx = {k: v for k, v in idx.items() if k in dev_ids}
    test_idx = {k: v for k, v in idx.items() if k in test_ids}

    dp = generate_pairs(dev_idx, "dev", n_genuine=20, n_impostor=100, seed=20260727)
    tp = generate_pairs(test_idx, "test", n_genuine=20, n_impostor=100, seed=20260727)
    validate_pairs(dp, dev_ids, "dev")
    validate_pairs(tp, test_ids, "test")

    dev_paths = {p.reference_path for p in dp} | {p.probe_path for p in dp}
    test_paths = {p.reference_path for p in tp} | {p.probe_path for p in tp}
    assert dev_paths & test_paths == set()


def test_10b_validate_pairs_detects_a_cross_split_identity():
    ps = _pairs(k=10, n=3, g=5, i=10)
    with pytest.raises(ProtocolError, match="CROSS-SPLIT"):
        validate_pairs(ps, {"id000"}, "dev")


def test_11_pair_orientation_is_reproducible_and_seed_dependent():
    a = _pairs(seed=20260727)
    b = _pairs(seed=20260727)
    assert [(p.reference_path, p.probe_path) for p in a] == \
           [(p.reference_path, p.probe_path) for p in b]
    c = _pairs(seed=99)
    assert [(p.reference_path, p.probe_path) for p in a] != \
           [(p.reference_path, p.probe_path) for p in c]
    assert all(p.orientation_seed == 20260727 for p in a)


def test_11b_orientation_is_independent_of_dict_iteration_order():
    from research.protocol import _orient
    x = ImageRef("A", "/d/A/0.jpg", "h0")
    y = ImageRef("A", "/d/A/1.jpg", "h1")
    assert _orient(x, y, 7) == _orient(y, x, 7)


def test_12_exact_requested_counts_when_capacity_exists():
    ps = _pairs(k=50, n=4, g=40, i=300)
    assert sum(p.label for p in ps) == 40
    assert sum(1 for p in ps if p.label == 0) == 300


def test_12b_shortfall_is_fatal_unless_explicitly_allowed():
    with pytest.raises(ProtocolError, match="pair shortfall"):
        generate_pairs(uniform(5, 2), "dev", n_genuine=999, n_impostor=999,
                       seed=1)
    ps = generate_pairs(uniform(5, 2), "dev", n_genuine=999, n_impostor=999,
                        seed=1, allow_shortfall=True)
    assert len(ps) > 0


def test_caps_prevent_one_identity_dominating():
    ps = generate_pairs(ds({"big": 20, **{f"s{i}": 2 for i in range(20)}}),
                        "dev", n_genuine=30, n_impostor=50, seed=1,
                        max_genuine_per_identity=3, allow_shortfall=True)
    big = sum(1 for p in ps if p.label == 1 and p.reference_identity == "big")
    assert big <= 3


def test_alpha_feasibility_is_honest_about_unsupported_targets():
    low = assess_alpha_feasibility(500)
    assert low["targets"]["0.01"]["available"] is False
    assert "only 500 impostor trials" in low["targets"]["0.01"]["reason"]

    mid = assess_alpha_feasibility(5_000)
    assert mid["targets"]["0.01"]["available"] is True
    assert mid["targets"]["0.001"]["available"] is False

    high = assess_alpha_feasibility(20_000)
    assert high["targets"]["0.001"]["available"] is True
    assert high["smallest_non_zero_observable_FMR"] == pytest.approx(1 / 20_000)


def test_save_pairs_writes_required_columns_and_blocks_leakage(tmp_path):
    idx = uniform(40, 3)
    r = create_split(idx, seed=20260727)
    dev_ids, test_ids = r.identity_sets()
    dp = generate_pairs({k: v for k, v in idx.items() if k in dev_ids}, "dev",
                        n_genuine=10, n_impostor=60, seed=20260727)
    tp = generate_pairs({k: v for k, v in idx.items() if k in test_ids}, "test",
                        n_genuine=10, n_impostor=60, seed=20260727)
    m = save_pairs(dp, tp, tmp_path, seed=20260727,
                   caps={"max_genuine_per_identity": 4,
                         "max_impostor_per_identity_pair": 1},
                   requested={"genuine": 10, "impostor": 60},
                   dev_identities=dev_ids, test_identities=test_ids)

    import csv as _csv
    from research.protocol import PAIR_FIELDS
    with (tmp_path / "dev_pairs.csv").open(encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    assert list(rows[0]) == PAIR_FIELDS
    assert m["cross_split_check"]["status"] == "PASS"
    assert m["dev"]["genuine"] == 10 and m["test"]["impostor"] == 60
    assert "0.01" in m["alpha_feasibility"]["dev"]["targets"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
