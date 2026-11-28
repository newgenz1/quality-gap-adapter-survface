"""LFW archive inspection, safe extraction, inventory and pilot-subset selection.

New module. Does **not** modify the frozen components
(``embedder.py``, ``degrade.py``, ``detector_config.py``, ``provenance.py``)
nor any production code.

Subcommands
-----------
``inspect``    archive facts: size, sha256, structure, safety audit, protocol files
``extract``    resumable, zip-slip-safe extraction to research/raw/lfw/extracted/
``inventory``  per-identity inventory (reads images from the ZIP, no extraction needed)
``subset``     deterministic pilot subset selection into research/data/lfw_pilot/

Why extraction is resumable
---------------------------
The repository lives on a filesystem that sustains ~55 small-file writes/second,
so extracting 13,233 images takes ~4 minutes. ``extract`` honours ``--budget``
seconds and can be re-run; already-correct files are skipped, which also
satisfies "if the archive is already extracted, verify instead of re-extracting".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import stat
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ZIP = REPO_ROOT / "research" / "raw" / "lfw" / "lfw-dataset.zip"
DEFAULT_EXTRACT = REPO_ROOT / "research" / "raw" / "lfw" / "extracted"
DEFAULT_SUBSET = REPO_ROOT / "research" / "data" / "lfw_pilot"
OUT_DIR = REPO_ROOT / "research" / "outputs"

KAGGLE_DATASET_ID = "jessicali9530/lfw-dataset"
KAGGLE_LICENCE_STRING = "other"  # exactly as reported by Kaggle
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_EXTS = IMAGE_EXTS | {".csv"}

# Filenames that indicate an official LFW pair/people protocol is bundled.
PROTOCOL_HINTS = ("pairs", "people", "matchpairs", "mismatchpairs")


class LfwPrepareError(RuntimeError):
    """Unrecoverable dataset preparation error."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# safety
# --------------------------------------------------------------------------- #
def audit_archive_safety(zf: zipfile.ZipFile) -> dict[str, Any]:
    """Check for zip-slip, absolute paths, symlinks and unexpected file types."""
    issues: dict[str, list[str]] = {
        "absolute_paths": [], "path_traversal": [], "backslash_paths": [],
        "symlinks": [], "unexpected_extensions": [],
    }
    for info in zf.infolist():
        n = info.filename
        if n.startswith("/") or (len(n) > 1 and n[1] == ":"):
            issues["absolute_paths"].append(n)
        if ".." in n.replace("\\", "/").split("/"):
            issues["path_traversal"].append(n)
        if "\\" in n:
            issues["backslash_paths"].append(n)
        if stat.S_ISLNK(info.external_attr >> 16):
            issues["symlinks"].append(n)
        ext = os.path.splitext(n)[1].lower()
        if ext and ext not in ALLOWED_EXTS and not n.endswith("/"):
            issues["unexpected_extensions"].append(n)
    return {
        "counts": {k: len(v) for k, v in issues.items()},
        "examples": {k: v[:5] for k, v in issues.items() if v},
        "safe": all(len(v) == 0 for v in issues.values()),
    }


def _safe_target(dest_root: Path, member: str) -> Path:
    """Resolve *member* under *dest_root*, refusing to escape it (zip-slip guard)."""
    target = (dest_root / member).resolve()
    root = dest_root.resolve()
    if not (target == root or root in target.parents):
        raise LfwPrepareError(f"Blocked zip-slip attempt: {member!r} escapes {dest_root}")
    return target


# --------------------------------------------------------------------------- #
# image-root detection
# --------------------------------------------------------------------------- #
def detect_image_root_in_names(names: list[str]) -> str:
    """Find the archive-internal prefix whose children are identity folders.

    An identity folder is one containing image files directly. Chooses the
    shallowest prefix that maximises the number of such folders, so nested
    wrappers like ``lfw-deepfunneled/lfw-deepfunneled/<id>/`` resolve correctly.
    """
    by_parent: dict[str, set[str]] = defaultdict(set)
    for n in names:
        if os.path.splitext(n)[1].lower() not in IMAGE_EXTS:
            continue
        parts = n.split("/")
        if len(parts) < 2:
            continue
        by_parent["/".join(parts[:-2])].add(parts[-2])
    if not by_parent:
        raise LfwPrepareError("No identity folders containing images found in archive.")
    best = max(by_parent.items(), key=lambda kv: (len(kv[1]), -kv[0].count("/")))
    return best[0]


def detect_image_root_on_disk(root: Path) -> Path:
    """Find the directory on disk whose children are identity folders."""
    if not root.is_dir():
        raise LfwPrepareError(f"Extraction root does not exist: {root}")
    best, best_n = None, 0
    for cur, dirs, _files in os.walk(root):
        if cur.count(os.sep) - str(root).count(os.sep) > 3:
            dirs[:] = []
            continue
        n = 0
        for d in dirs:
            p = Path(cur) / d
            try:
                if any(f.suffix.lower() in IMAGE_EXTS for f in p.iterdir() if f.is_file()):
                    n += 1
            except OSError:
                continue
        if n > best_n:
            best, best_n = Path(cur), n
    if best is None or best_n < 2:
        raise LfwPrepareError(
            f"Could not reliably determine the identity-folder root under {root} "
            f"(found {best_n} candidate identity folders)."
        )
    return best


def detect_image_version(names_or_paths: list[str]) -> dict[str, str]:
    """Classify the LFW image variant from path evidence only.

    Pixel-level verification against the official releases is NOT performed, so
    the result is reported as *indicated*, never as proven.
    """
    joined = " ".join(names_or_paths[:200]).lower()
    if "deepfunneled" in joined or "deep-funneled" in joined:
        detected = "deep-funneled"
    elif "funneled" in joined:
        detected = "funneled"
    elif "lfw" in joined:
        detected = "UNVERIFIED (path says 'lfw'; original vs funneled not distinguishable)"
    else:
        detected = "UNVERIFIED"
    return {
        "detected_image_version": detected,
        "evidence": "archive-internal directory name",
        "verification_status": (
            "INDICATED BY PATH NAME ONLY - not verified against the official LFW "
            "release by checksum or pixel comparison"
        ),
    }


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    zp = Path(args.zip)
    if not zp.is_file():
        raise LfwPrepareError(f"Archive not found: {zp}")
    zf = zipfile.ZipFile(zp)
    names = zf.namelist()
    images = [n for n in names if os.path.splitext(n)[1].lower() in IMAGE_EXTS]
    others = [n for n in names if n not in set(images) and not n.endswith("/")]
    protocol = [n for n in others if any(h in os.path.basename(n).lower() for h in PROTOCOL_HINTS)]
    root = detect_image_root_in_names(names)

    info = {
        "kaggle_dataset_id": KAGGLE_DATASET_ID,
        "kaggle_licence_string": KAGGLE_LICENCE_STRING,
        "licence_status": (
            "UNVERIFIED FOR THESIS USE - Kaggle reports 'other'. The authoritative "
            "terms must be obtained from the official LFW source before publication."
        ),
        "download_source": f"kaggle datasets download -d {KAGGLE_DATASET_ID}",
        "download_date": "UNVERIFIED (not recorded by the downloader)",
        "archive_path": str(zp.relative_to(REPO_ROOT)),
        "archive_size_bytes": zp.stat().st_size,
        "archive_sha256": sha256_file(zp),
        "archive_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(zp.stat().st_mtime)),
        "entries_total": len(names),
        "entries_images": len(images),
        "entries_other": len(others),
        "archive_internal_image_root": root,
        "official_protocol_files_present": sorted(protocol),
        "safety_audit": audit_archive_safety(zf),
        **detect_image_version(names),
    }
    return info


def cmd_extract(args: argparse.Namespace) -> dict[str, Any]:
    zp, dest = Path(args.zip), Path(args.dest)
    if not zp.is_file():
        raise LfwPrepareError(f"Archive not found: {zp}")
    zf = zipfile.ZipFile(zp)
    dest.mkdir(parents=True, exist_ok=True)

    members = [i for i in zf.infolist() if not i.filename.endswith("/")]
    written = skipped = 0
    started = time.time()
    budget = args.budget

    for info in members:
        target = _safe_target(dest, info.filename)
        if target.exists() and target.stat().st_size == info.file_size:
            skipped += 1
            continue
        if args.verify_only:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(info.filename))
        written += 1
        if budget and (time.time() - started) > budget:
            break

    remaining = len(members) - written - skipped
    return {
        "dest": str(dest.relative_to(REPO_ROOT)),
        "members_total": len(members),
        "written_this_run": written,
        "already_present_verified": skipped,
        "remaining": remaining,
        "complete": remaining == 0,
        "elapsed_s": round(time.time() - started, 1),
        "verify_only": args.verify_only,
    }


def cmd_inventory(args: argparse.Namespace) -> dict[str, Any]:
    """Per-identity inventory. Reads image bytes from the ZIP (no mount I/O)."""
    import numpy as np

    zp = Path(args.zip)
    zf = zipfile.ZipFile(zp)
    names = zf.namelist()
    root = detect_image_root_in_names(names)

    per_identity: dict[str, list[str]] = defaultdict(list)
    for n in names:
        if os.path.splitext(n)[1].lower() not in IMAGE_EXTS:
            continue
        if not n.startswith(root + "/"):
            continue
        per_identity[n[len(root) + 1:].split("/")[0]].append(n)

    if len(per_identity) < 2:
        raise LfwPrepareError(f"Fewer than 2 identities found ({len(per_identity)}). Aborting.")

    check_readable = not args.skip_readability
    if check_readable:
        import cv2

    rows: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    dup_hashes = 0
    dup_paths = 0
    seen_paths: set[str] = set()
    total_unreadable = 0

    for ident in sorted(per_identity):
        members = sorted(per_identity[ident])
        exts = sorted({os.path.splitext(m)[1].lower() for m in members})
        unreadable = 0
        for m in members:
            if m in seen_paths:
                dup_paths += 1
            seen_paths.add(m)
            if check_readable:
                data = zf.read(m)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    unreadable += 1
                if args.hash_images:
                    h = sha256_bytes(data)
                    if h in seen_hashes:
                        dup_hashes += 1
                    else:
                        seen_hashes[h] = m
        total_unreadable += unreadable
        readable = len(members) - unreadable
        rows.append({
            "identity": ident,
            "image_count": len(members),
            "possible_genuine_pairs": readable * (readable - 1) // 2,
            "eligible_for_genuine": readable >= 2,
            "image_extensions": ";".join(exts),
            "unreadable_image_count": unreadable,
        })

    _write_csv(
        OUT_DIR / "lfw_dataset_inventory.csv", rows,
        ["identity", "image_count", "possible_genuine_pairs", "eligible_for_genuine",
         "image_extensions", "unreadable_image_count"],
    )

    counts = [r["image_count"] - r["unreadable_image_count"] for r in rows]
    total_images = sum(r["image_count"] for r in rows)
    ge2 = sum(1 for c in counts if c >= 2)
    ge3 = sum(1 for c in counts if c >= 3)
    if ge2 == 0:
        raise LfwPrepareError("No identity has 2 or more readable images. Aborting.")

    summary = {
        "archive_internal_image_root": root,
        "total_identities": len(rows),
        "total_images": total_images,
        "identities_with_at_least_2_images": ge2,
        "identities_with_at_least_3_images": ge3,
        "unreadable_images": total_unreadable,
        "readability_checked": check_readable,
        "duplicate_file_paths": dup_paths,
        "duplicate_file_hashes": dup_hashes if args.hash_images else "NOT CHECKED",
        "max_genuine_pair_capacity": sum(c * (c - 1) // 2 for c in counts),
        "estimated_impostor_pair_capacity": (total_images**2 - sum(c * c for c in counts)) // 2,
        "inventory_csv": "research/outputs/lfw_dataset_inventory.csv",
    }
    (OUT_DIR / "lfw_dataset_inventory_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def cmd_subset(args: argparse.Namespace) -> dict[str, Any]:
    """Deterministically select N identities x K images into the pilot subset."""
    import cv2
    import numpy as np

    zp = Path(args.zip)
    zf = zipfile.ZipFile(zp)
    names = zf.namelist()
    root = detect_image_root_in_names(names)

    per_identity: dict[str, list[str]] = defaultdict(list)
    for n in names:
        if os.path.splitext(n)[1].lower() in IMAGE_EXTS and n.startswith(root + "/"):
            per_identity[n[len(root) + 1:].split("/")[0]].append(n)

    # eligible = at least `images_per_identity` readable images
    eligible: dict[str, list[str]] = {}
    for ident in sorted(per_identity):
        members = sorted(per_identity[ident])
        if len(members) < args.images_per_identity:
            continue
        readable = []
        for m in members:
            img = cv2.imdecode(np.frombuffer(zf.read(m), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                readable.append(m)
            if len(readable) >= args.images_per_identity and not args.check_all:
                break
        if len(readable) >= args.images_per_identity:
            eligible[ident] = readable

    if len(eligible) < args.identities:
        raise LfwPrepareError(
            f"Only {len(eligible)} identities have at least {args.images_per_identity} "
            f"readable images; {args.identities} were requested. "
            f"Lower --identities or --images-per-identity."
        )

    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(sorted(eligible), args.identities))

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for ident in chosen:
        members = eligible[ident]
        picks = members[: args.images_per_identity]  # deterministic: first K by name
        (dest / ident).mkdir(parents=True, exist_ok=True)
        for idx, m in enumerate(picks):
            data = zf.read(m)
            out = dest / ident / os.path.basename(m)
            out.write_bytes(data)  # source archive is never modified
            rows.append({
                "identity": ident,
                "source_path": f"{zp.relative_to(REPO_ROOT)}::{m}",
                "pilot_path": str(out.relative_to(REPO_ROOT)),
                "source_sha256": sha256_bytes(data),
                "selection_seed": args.seed,
                "image_index_within_identity": idx,
            })

    _write_csv(
        OUT_DIR / "lfw_pilot_selection.csv", rows,
        ["identity", "source_path", "pilot_path", "source_sha256",
         "selection_seed", "image_index_within_identity"],
    )

    # Dataset provenance consumed by research/pilot.py so that the pilot summary
    # and run manifest carry the archive identity and subset seed.
    provenance = {
        "kaggle_dataset_id": KAGGLE_DATASET_ID,
        "kaggle_licence_string": KAGGLE_LICENCE_STRING,
        "licence_status": (
            "UNVERIFIED FOR THESIS USE - Kaggle reports 'other'. Authoritative terms "
            "must be obtained from the official LFW source before publication."
        ),
        "dataset_archive_path": str(zp.relative_to(REPO_ROOT)),
        "dataset_archive_sha256": sha256_file(zp),
        "selected_image_root": f"{zp.relative_to(REPO_ROOT)}::{root}",
        "detected_image_version": detect_image_version(names)["detected_image_version"],
        "image_version_verification": detect_image_version(names)["verification_status"],
        "subset_selection_seed": args.seed,
        "subset_identities": len(chosen),
        "subset_images_per_identity": args.images_per_identity,
        "subset_dir": str(dest.relative_to(REPO_ROOT)),
    }
    (OUT_DIR / "lfw_dataset_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")

    return {
        "subset_dir": str(dest.relative_to(REPO_ROOT)),
        "identities_selected": len(chosen),
        "images_per_identity": args.images_per_identity,
        "images_total": len(rows),
        "selection_seed": args.seed,
        "eligible_identities_available": len(eligible),
        "selection_csv": "research/outputs/lfw_pilot_selection.csv",
        "identities": chosen,
    }


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", default=str(DEFAULT_ZIP))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect")

    e = sub.add_parser("extract")
    e.add_argument("--dest", default=str(DEFAULT_EXTRACT))
    e.add_argument("--budget", type=float, default=35.0, help="seconds; 0 = unlimited")
    e.add_argument("--verify-only", action="store_true")

    i = sub.add_parser("inventory")
    i.add_argument("--skip-readability", action="store_true")
    i.add_argument("--hash-images", action="store_true")

    s = sub.add_parser("subset")
    s.add_argument("--dest", default=str(DEFAULT_SUBSET))
    s.add_argument("--identities", type=int, default=15)
    s.add_argument("--images-per-identity", type=int, default=2)
    s.add_argument("--seed", type=int, default=20260727)
    s.add_argument("--check-all", action="store_true")

    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"inspect": cmd_inspect, "extract": cmd_extract,
              "inventory": cmd_inventory, "subset": cmd_subset}[args.cmd](args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
