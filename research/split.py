"""Phase 1 - identity-disjoint development/test split.

The split is created **before any pair is generated and before any image is
processed**, so no score can influence it.

Guarantees
----------
* an identity appears in exactly one split (asserted, not assumed)
* every image of an identity stays with that identity
* stratified by image-count band, so both splits hold similar
  image-count distributions
* deterministic in the seed
* refuses to overwrite an existing split without an explicit flag
* records per-image SHA-256 so changed input data is detectable
* fails when either split lacks the configured pair capacity

Score distributions are never consulted here - this module cannot even read a
score file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

CODE_VERSION = "split.py/1.0.0"

# Image-count bands used for stratification. An identity is assigned to the
# first band whose upper bound it satisfies.
BANDS: tuple[tuple[str, int, int], ...] = (
    ("b2", 2, 2),
    ("b3_4", 3, 4),
    ("b5_9", 5, 9),
    ("b10plus", 10, 10**9),
)

__all__ = [
    "ImageRef", "IdentityRecord", "SplitResult", "SplitError",
    "band_of", "create_split", "save_split", "load_split", "assert_disjoint",
]


class SplitError(RuntimeError):
    """Raised on capacity failure, overwrite refusal, or a leakage assertion."""


@dataclass(frozen=True)
class ImageRef:
    """One source image. ``path`` may be ``<zip>::<member>`` or a plain path."""

    identity: str
    path: str
    sha256: str


@dataclass(frozen=True)
class IdentityRecord:
    identity: str
    image_count: int
    band: str
    genuine_capacity: int          # C(n, 2)
    images_digest: str             # sha256 over the identity's ordered image hashes


@dataclass
class SplitResult:
    dev: list[IdentityRecord]
    test: list[IdentityRecord]
    dev_images: list[ImageRef]
    test_images: list[ImageRef]
    seed: int
    dev_fraction: float
    min_images: int
    excluded: list[IdentityRecord]

    def identity_sets(self) -> tuple[set[str], set[str]]:
        return {r.identity for r in self.dev}, {r.identity for r in self.test}


# --------------------------------------------------------------------------- #
def band_of(n: int) -> str:
    for name, lo, hi in BANDS:
        if lo <= n <= hi:
            return name
    return "below_min"


def _digest(parts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\x00")
    return h.hexdigest()


def _git(cmd: list[str], cwd: Path) -> str:
    try:
        r = subprocess.run(["git", *cmd], cwd=cwd, capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() or "UNVERIFIED"
    except Exception:  # noqa: BLE001
        return "UNVERIFIED"


def _impostor_capacity(records: Sequence[IdentityRecord],
                       max_per_identity_pair: int) -> int:
    """Upper bound on impostor comparisons for a set of identities.

    Bounded by both the raw cross-identity image product and the per-identity-pair
    cap: with *k* identities there are C(k,2) identity pairs.
    """
    counts = [r.image_count for r in records]
    total = sum(counts)
    raw = (total * total - sum(c * c for c in counts)) // 2
    k = len(records)
    capped = (k * (k - 1) // 2) * max_per_identity_pair
    return min(raw, capped)


def _genuine_capacity(records: Sequence[IdentityRecord],
                      max_per_identity: int) -> int:
    return sum(min(r.genuine_capacity, max_per_identity) for r in records)


# --------------------------------------------------------------------------- #
def create_split(images_by_identity: dict[str, list[ImageRef]], *,
                 dev_fraction: float = 0.5, seed: int = 20260727,
                 min_images: int = 2, stratify: bool = True,
                 exclude_identities: Iterable[str] | None = None) -> SplitResult:
    """Partition identities into development and test.

    Identities with fewer than *min_images* readable images cannot contribute
    genuine pairs and are excluded (recorded, not silently dropped).
    """
    import random

    if not 0.0 < dev_fraction < 1.0:
        raise SplitError(f"dev_fraction must be strictly between 0 and 1; got {dev_fraction}")

    excluded_names = set(exclude_identities or [])
    records: list[IdentityRecord] = []
    excluded: list[IdentityRecord] = []
    for ident in sorted(images_by_identity):
        imgs = sorted(images_by_identity[ident], key=lambda r: r.path)
        n = len(imgs)
        rec = IdentityRecord(ident, n, band_of(n), n * (n - 1) // 2,
                             _digest(i.sha256 for i in imgs))
        (records if n >= min_images and ident not in excluded_names else excluded).append(rec)

    if len(records) < 2:
        raise SplitError(
            f"Only {len(records)} identities have >= {min_images} images; "
            "an identity-disjoint split needs at least 2."
        )

    rng = random.Random(seed)
    dev: list[IdentityRecord] = []
    test: list[IdentityRecord] = []

    groups: dict[str, list[IdentityRecord]] = {}
    for r in records:
        groups.setdefault(r.band if stratify else "all", []).append(r)

    for band in sorted(groups):
        members = sorted(groups[band], key=lambda r: r.identity)
        rng.shuffle(members)
        n_dev = int(round(len(members) * dev_fraction))
        # never starve a band that has at least 2 members
        if len(members) >= 2:
            n_dev = max(1, min(len(members) - 1, n_dev))
        dev.extend(members[:n_dev])
        test.extend(members[n_dev:])

    dev.sort(key=lambda r: r.identity)
    test.sort(key=lambda r: r.identity)

    dev_ids = {r.identity for r in dev}
    test_ids = {r.identity for r in test}
    return SplitResult(
        dev=dev, test=test,
        dev_images=[i for r in dev for i in sorted(images_by_identity[r.identity],
                                                   key=lambda x: x.path)],
        test_images=[i for r in test for i in sorted(images_by_identity[r.identity],
                                                     key=lambda x: x.path)],
        seed=seed, dev_fraction=dev_fraction, min_images=min_images,
        excluded=excluded,
    ) if not (dev_ids & test_ids) else _raise_leak(dev_ids & test_ids)


def _raise_leak(overlap: set[str]):
    raise SplitError(f"LEAKAGE: {len(overlap)} identities in both splits: "
                     f"{sorted(overlap)[:5]}")


def assert_disjoint(dev_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    """Automated leakage assertion: the intersection must be empty."""
    a, b = set(dev_ids), set(test_ids)
    inter = a & b
    if inter:
        raise SplitError(
            f"LEAKAGE ASSERTION FAILED: intersection(dev, test) has {len(inter)} "
            f"identities, e.g. {sorted(inter)[:5]}. Expected the empty set."
        )


def check_capacity(result: SplitResult, *, min_genuine: int, min_impostor: int,
                   max_genuine_per_identity: int,
                   max_impostor_per_identity_pair: int) -> dict[str, Any]:
    """Fail when either split cannot supply the configured trial counts."""
    report: dict[str, Any] = {}
    for name, recs in (("dev", result.dev), ("test", result.test)):
        g = _genuine_capacity(recs, max_genuine_per_identity)
        i = _impostor_capacity(recs, max_impostor_per_identity_pair)
        report[name] = {"identities": len(recs),
                        "images": sum(r.image_count for r in recs),
                        "genuine_capacity": g, "impostor_capacity": i,
                        "genuine_required": min_genuine,
                        "impostor_required": min_impostor,
                        "genuine_ok": g >= min_genuine,
                        "impostor_ok": i >= min_impostor}
    bad = [f"{k}: genuine {v['genuine_capacity']}<{min_genuine}" for k, v in report.items()
           if not v["genuine_ok"]]
    bad += [f"{k}: impostor {v['impostor_capacity']}<{min_impostor}" for k, v in report.items()
            if not v["impostor_ok"]]
    if bad:
        raise SplitError("Insufficient split capacity -> " + "; ".join(bad))
    return report


# --------------------------------------------------------------------------- #
def save_split(result: SplitResult, out_dir: Path, *, overwrite: bool = False,
               dataset_archive_sha256: str = "UNVERIFIED",
               image_root: str = "UNVERIFIED",
               capacity_report: dict[str, Any] | None = None,
               repo_root: Path | None = None) -> dict[str, Any]:
    """Write the split. Refuses to clobber an existing one without *overwrite*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "split_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise SplitError(
            f"A split already exists at {manifest_path}. Re-creating it would "
            "invalidate every downstream calibration. Pass --overwrite-split to "
            "replace it deliberately."
        )

    dev_ids = [r.identity for r in result.dev]
    test_ids = [r.identity for r in result.test]
    assert_disjoint(dev_ids, test_ids)

    fields = list(IdentityRecord.__annotations__)
    for name, recs in (("dev", result.dev), ("test", result.test)):
        with (out_dir / f"{name}_identities.csv").open("w", newline="",
                                                       encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(asdict(r) for r in recs)
    for name, imgs in (("dev", result.dev_images), ("test", result.test_images)):
        with (out_dir / f"{name}_images.csv").open("w", newline="",
                                                   encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["identity", "path", "sha256"])
            w.writeheader()
            w.writerows(asdict(i) for i in imgs)

    dist = {}
    for name, recs in (("dev", result.dev), ("test", result.test)):
        d: dict[str, int] = {}
        for r in recs:
            d[r.band] = d.get(r.band, 0) + 1
        dist[name] = d

    root = repo_root or Path(__file__).resolve().parent.parent
    manifest = {
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": result.seed,
        "dev_fraction": result.dev_fraction,
        "min_images_per_identity": result.min_images,
        "dataset_archive_sha256": dataset_archive_sha256,
        "selected_image_root": image_root,
        "identity_counts": {"dev": len(result.dev), "test": len(result.test),
                            "excluded_below_min_images": len(result.excluded)},
        "image_counts": {"dev": sum(r.image_count for r in result.dev),
                         "test": sum(r.image_count for r in result.test)},
        "image_count_distribution": dist,
        "identity_list_hashes": {"dev": _digest(dev_ids), "test": _digest(test_ids)},
        "image_digest_hashes": {
            "dev": _digest(i.sha256 for i in result.dev_images),
            "test": _digest(i.sha256 for i in result.test_images)},
        "leakage_assertion": "intersection(dev, test) == empty set : PASS",
        "capacity_report": capacity_report or {},
        "git_commit": _git(["rev-parse", "HEAD"], root),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "outputs": ["dev_identities.csv", "test_identities.csv",
                    "dev_images.csv", "test_images.csv", "split_manifest.json"],
        "note": ("Created before any pair generation and before any image was "
                 "processed. No score distribution was consulted."),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    return manifest


def load_split(out_dir: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Load a saved split and re-assert disjointness."""
    def _ids(name: str) -> list[str]:
        p = out_dir / f"{name}_identities.csv"
        if not p.is_file():
            raise SplitError(f"missing {p}")
        with p.open(encoding="utf-8") as fh:
            return [r["identity"] for r in csv.DictReader(fh)]

    dev, test = _ids("dev"), _ids("test")
    assert_disjoint(dev, test)
    manifest = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
    return dev, test, manifest
