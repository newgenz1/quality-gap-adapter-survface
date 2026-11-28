"""XQLFW (Cross-Quality LFW) dataset adapter.

XQLFW is a standardised **cross-quality** face-verification benchmark derived
from LFW (Knoche, Hoermann & Rigoll, IEEE FG 2021). It keeps the LFW protocol
shape -- 3,000 genuine and 3,000 impostor pairs -- but maximises the *intra-pair
image quality difference*, so it measures exactly what this project studies:
verification when the two images of a comparison differ in quality/resolution.

Role in this project
--------------------
XQLFW is used as an **independent test benchmark only**. Thresholds are still
calibrated on the LFW development split; XQLFW is never calibrated on. That is
what makes it evidence rather than a second tuning set.

Why it matters for publication: the low-resolution condition in the main
experiment is *our own* synthetic degradation. A reviewer will ask why that
particular degradation was chosen. XQLFW is a published, citable benchmark whose
degradation was designed by someone else, so agreement between the two is
evidence that the finding is not an artefact of our design choice.

Leakage hazard -- read this
---------------------------
**XQLFW is built from LFW images.** If any identity used to calibrate thresholds
on the LFW development split also appears in the XQLFW pair list, the "test" set
is not independent and the whole comparison is void.
:func:`assert_no_calibration_overlap` makes that failure loud and mandatory
rather than leaving it to discipline.

Layout expected on disk
-----------------------
``research/raw/xqlfw/``
    ``xqlfw_pairs.txt``          evaluation protocol (required)
    ``xqlfw.zip``                database, or
    ``xqlfw_aligned_112.zip``    aligned variant, or
    ``xqlfw/``                   an extracted directory

Nothing is downloaded automatically. If the files are absent,
:func:`locate_assets` raises with the exact paths and source URLs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.protocol import PAIR_FIELDS, Pair, assess_alpha_feasibility  # noqa: E402

logger = logging.getLogger("research.xqlfw")

CODE_VERSION = "xqlfw_prepare.py/1.0.0"

DEFAULT_RAW_DIR = REPO_ROOT / "research" / "raw" / "xqlfw"
DEFAULT_OUT_DIR = REPO_ROOT / "research" / "outputs" / "xqlfw_experiment"

PAIRS_FILENAME = "xqlfw_pairs.txt"
DATABASE_CANDIDATES = ("xqlfw.zip", "xqlfw_aligned_112.zip")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

DOWNLOAD_URLS = {
    PAIRS_FILENAME: "https://github.com/Martlgap/xqlfw/releases/download/1.0/xqlfw_pairs.txt",
    "xqlfw.zip": "https://github.com/Martlgap/xqlfw/releases/download/1.0/xqlfw.zip",
    "xqlfw_aligned_112.zip":
        "https://github.com/Martlgap/xqlfw/releases/download/1.0/xqlfw_aligned_112.zip",
}
PROJECT_URL = "https://martlgap.github.io/xqlfw/"

# Orientation is taken from the published protocol, NOT randomised: img1 is the
# reference and img2 is the probe, exactly as the benchmark defines them.
ORIENTATION_RULE = ("upstream XQLFW pair order preserved (img1=reference, "
                    "img2=probe); deliberately NOT re-randomised, so results "
                    "stay comparable with published XQLFW numbers")

__all__ = [
    "XqlfwError", "XqlfwAssets", "locate_assets", "parse_pairs_file",
    "build_image_index", "build_pairs", "assert_no_calibration_overlap",
    "save_xqlfw_pairs", "read_identities",
]


class XqlfwError(RuntimeError):
    """Raised for missing assets, malformed protocol files, or leakage."""


class XqlfwLeakageError(XqlfwError):
    """Raised when calibration identities overlap the XQLFW test identities."""


# --------------------------------------------------------------------------- #
# asset discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class XqlfwAssets:
    pairs_file: Path
    database: Path
    database_kind: str          # "zip" | "directory"
    raw_dir: Path

    def describe(self) -> dict[str, str]:
        return {"pairs_file": str(self.pairs_file), "database": str(self.database),
                "database_kind": self.database_kind}


def _missing_assets_message(raw_dir: Path, have_pairs: bool, have_db: bool) -> str:
    lines = [
        "XQLFW dataset not found. Nothing was downloaded automatically.",
        "",
        f"Expected directory: {raw_dir}",
        "",
        "Required files:",
    ]
    mark = "OK  " if have_pairs else "MISSING"
    lines.append(f"  [{mark}] {raw_dir / PAIRS_FILENAME}")
    lines.append(f"           {DOWNLOAD_URLS[PAIRS_FILENAME]}")
    mark = "OK  " if have_db else "MISSING"
    lines.append(f"  [{mark}] one of the database forms below:")
    for name in DATABASE_CANDIDATES:
        lines.append(f"           {raw_dir / name}   <- {DOWNLOAD_URLS[name]}")
    lines.append(f"           {raw_dir / 'xqlfw'}/   (an already-extracted directory)")
    lines += [
        "",
        f"Project page: {PROJECT_URL}",
        "",
        "The aligned variant (xqlfw_aligned_112.zip) is pre-cropped to 112x112.",
        "Prefer the UNALIGNED xqlfw.zip: this pipeline runs its own detection and",
        "5-point alignment, and feeding it pre-aligned crops would bypass the",
        "detector stage that the end-to-end evaluation is meant to measure.",
    ]
    return "\n".join(lines)


def locate_assets(raw_dir: Path | str = DEFAULT_RAW_DIR) -> XqlfwAssets:
    """Find the protocol file and the image database, or fail with instructions."""
    raw_dir = Path(raw_dir)
    pairs_file = raw_dir / PAIRS_FILENAME

    database: Path | None = None
    kind = ""
    for name in DATABASE_CANDIDATES:
        cand = raw_dir / name
        if cand.is_file():
            database, kind = cand, "zip"
            break
    if database is None:
        for cand in (raw_dir / "xqlfw", raw_dir / "images", raw_dir):
            if cand.is_dir() and _looks_like_image_root(cand):
                database, kind = cand, "directory"
                break

    if not pairs_file.is_file() or database is None:
        raise XqlfwError(_missing_assets_message(
            raw_dir, pairs_file.is_file(), database is not None))

    return XqlfwAssets(pairs_file=pairs_file, database=database,
                       database_kind=kind, raw_dir=raw_dir)


def _looks_like_image_root(d: Path) -> bool:
    """True when *d* contains at least one identity subdirectory holding images."""
    try:
        for sub in os.scandir(d):
            if not sub.is_dir():
                continue
            for f in os.scandir(sub.path):
                if f.is_file() and Path(f.name).suffix.lower() in IMAGE_EXTS:
                    return True
    except OSError:
        return False
    return False


# --------------------------------------------------------------------------- #
# protocol parsing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RawPair:
    """One line of the LFW-style protocol file, before path resolution."""

    identity_a: str
    index_a: int
    identity_b: str
    index_b: int
    label: int          # 1 genuine, 0 impostor
    line_no: int


_HEADER_RE = re.compile(r"^\d+(\s+\d+)?$")


def parse_pairs_file(text: str) -> list[RawPair]:
    """Parse the LFW ``pairs.txt`` convention used by XQLFW.

    ``name idx1 idx2``               -> genuine (same identity, two images)
    ``name1 idx1 name2 idx2``        -> impostor (two identities)

    An optional leading ``<folds> <pairs_per_fold>`` header is ignored. Blank
    lines are skipped. Any other shape is a hard error -- a silently misparsed
    protocol would corrupt every downstream number.
    """
    pairs: list[RawPair] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if _HEADER_RE.match(line):          # "10 300" or "6000"
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        try:
            if len(parts) == 3:
                name, i1, i2 = parts
                pairs.append(RawPair(name, int(i1), name, int(i2), 1, line_no))
            elif len(parts) == 4:
                n1, i1, n2, i2 = parts
                pairs.append(RawPair(n1, int(i1), n2, int(i2), 0, line_no))
            else:
                raise ValueError(f"expected 3 or 4 fields, got {len(parts)}")
        except ValueError as exc:
            raise XqlfwError(
                f"{PAIRS_FILENAME} line {line_no}: cannot parse {line!r} ({exc}). "
                "Expected the LFW pairs convention: 'name idx1 idx2' for a "
                "genuine pair or 'name1 idx1 name2 idx2' for an impostor pair."
            ) from exc

    if not pairs:
        raise XqlfwError(f"{PAIRS_FILENAME} contained no usable pair lines.")
    return pairs


# --------------------------------------------------------------------------- #
# image index
# --------------------------------------------------------------------------- #
def _member_key(rel: str) -> str:
    """Normalise ``.../Name/Name_0001.jpg`` to ``Name/Name_0001.jpg``."""
    parts = [p for p in rel.replace("\\", "/").split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else rel


def build_image_index(assets: XqlfwAssets) -> dict[str, str]:
    """Map ``Identity/Identity_0001.jpg`` to a path ``features.py`` can read.

    Zip members become ``<repo-relative zip>::<member>``; loose files become
    repo-relative filesystem paths. Both forms are already supported by
    ``research.features.read_image_bytes``.
    """
    index: dict[str, str] = {}

    if assets.database_kind == "zip":
        rel_zip = _repo_relative(assets.database)
        with zipfile.ZipFile(assets.database) as zf:
            for name in zf.namelist():
                if name.endswith("/") or Path(name).suffix.lower() not in IMAGE_EXTS:
                    continue
                index[_member_key(name)] = f"{rel_zip}::{name}"
    else:
        root = assets.database
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if Path(fn).suffix.lower() not in IMAGE_EXTS:
                    continue
                full = Path(dirpath) / fn
                index[_member_key(str(full.relative_to(root)))] = _repo_relative(full)

    if not index:
        raise XqlfwError(f"No images found in {assets.database}")
    return index


def _repo_relative(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _image_name(identity: str, index: int) -> str:
    return f"{identity}/{identity}_{index:04d}.jpg"


# --------------------------------------------------------------------------- #
# pair construction
# --------------------------------------------------------------------------- #
def _sha256_of(path: str, reader) -> str:
    return hashlib.sha256(reader(path)).hexdigest()


def _sha256_path(path: Path) -> str:
    """Streaming hash: the real database archive is ~195 MB."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pairs(raw_pairs: Sequence[RawPair], image_index: dict[str, str],
                *, seed: int, reader=None,
                allow_duplicate_pairs: bool = False) -> tuple[list[Pair], dict[str, Any]]:
    """Resolve protocol lines into fully-specified :class:`Pair` records.

    Every image is hashed from its actual bytes, so a changed database is
    detectable later. Missing images are a hard error: silently dropping pairs
    would change the benchmark and make the numbers incomparable.
    """
    if reader is None:
        from research.features import read_image_bytes as reader  # noqa: PLC0415

    missing: list[str] = []
    sha_cache: dict[str, str] = {}
    pairs: list[Pair] = []
    seen: dict[tuple[str, str], int] = {}
    duplicates: list[dict[str, Any]] = []

    n_gen = n_imp = 0
    for rp in raw_pairs:
        name_a = _image_name(rp.identity_a, rp.index_a)
        name_b = _image_name(rp.identity_b, rp.index_b)
        path_a = image_index.get(name_a)
        path_b = image_index.get(name_b)
        if path_a is None:
            missing.append(f"line {rp.line_no}: {name_a}")
        if path_b is None:
            missing.append(f"line {rp.line_no}: {name_b}")
        if path_a is None or path_b is None:
            continue

        key = tuple(sorted((path_a, path_b)))
        if key in seen:
            duplicates.append({"line_no": rp.line_no, "first_seen_line": seen[key],
                               "images": list(key)})
            if not allow_duplicate_pairs:
                continue
        else:
            seen[key] = rp.line_no

        for p in (path_a, path_b):
            if p not in sha_cache:
                sha_cache[p] = _sha256_of(p, reader)

        if rp.label == 1:
            pair_id = f"xqlfw_G{n_gen:06d}"
            n_gen += 1
        else:
            pair_id = f"xqlfw_I{n_imp:06d}"
            n_imp += 1

        pairs.append(Pair(
            pair_id=pair_id, split="test",
            reference_path=path_a, probe_path=path_b,
            reference_identity=rp.identity_a, probe_identity=rp.identity_b,
            label=rp.label,
            pair_type="genuine" if rp.label == 1 else "impostor",
            orientation_seed=seed,
            reference_sha256=sha_cache[path_a], probe_sha256=sha_cache[path_b],
        ))

    if missing:
        shown = "\n  ".join(missing[:10])
        raise XqlfwError(
            f"{len(missing)} image(s) referenced by the protocol are absent from "
            f"the database:\n  {shown}\n"
            "Pairs are NOT dropped silently, because that would silently change "
            "the benchmark. Check that the protocol file and the database "
            "archive are the matching release."
        )

    if duplicates and not allow_duplicate_pairs:
        raise XqlfwError(
            f"{len(duplicates)} duplicate (or reversed-duplicate) pair(s) found in "
            f"{PAIRS_FILENAME}; first at line {duplicates[0]['line_no']}. This is a "
            "property of the upstream file, not of this code. Re-run with "
            "--allow-duplicate-pairs to keep them (and have them recorded in the "
            "manifest), or verify you have the intended release."
        )

    report = {
        "protocol_lines": len(raw_pairs),
        "pairs_built": len(pairs),
        "genuine": n_gen,
        "impostor": n_imp,
        "unique_images": len(sha_cache),
        "duplicate_pairs_detected": len(duplicates),
        "duplicate_pairs_kept": bool(duplicates and allow_duplicate_pairs),
        "duplicate_examples": duplicates[:5],
    }
    return pairs, report


def identities_of(pairs: Iterable[Pair]) -> set[str]:
    out: set[str] = set()
    for p in pairs:
        out.add(p.reference_identity)
        out.add(p.probe_identity)
    return out


# --------------------------------------------------------------------------- #
# leakage guard
# --------------------------------------------------------------------------- #
def read_identities(csv_path: Path, column: str = "identity") -> set[str]:
    """Read an identity column from a split CSV (e.g. ``dev_identities.csv``)."""
    if not csv_path.is_file():
        raise XqlfwError(f"{csv_path} not found")
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and column not in rows[0]:
        raise XqlfwError(f"{csv_path} has no {column!r} column; found {list(rows[0])}")
    return {r[column] for r in rows}


def assert_no_calibration_overlap(calibration_identities: Iterable[str],
                                  xqlfw_identities: Iterable[str],
                                  *, calibration_source: str = "LFW development split"
                                  ) -> dict[str, Any]:
    """Refuse to proceed when the calibration set touches the XQLFW test set.

    XQLFW is derived from LFW, so this overlap is the *expected* state unless it
    has been engineered away. Treating it as an assertion rather than a warning
    is the entire point.
    """
    cal = set(calibration_identities)
    xq = set(xqlfw_identities)
    overlap = sorted(cal & xq)

    if overlap:
        shown = ", ".join(overlap[:10])
        more = f" (and {len(overlap) - 10} more)" if len(overlap) > 10 else ""
        raise XqlfwLeakageError(
            f"IDENTITY LEAKAGE: {len(overlap)} identit(y/ies) appear in BOTH the "
            f"{calibration_source} used to fit thresholds AND the XQLFW test "
            f"protocol.\n"
            f"  overlapping: {shown}{more}\n"
            f"  calibration identities : {len(cal)}\n"
            f"  XQLFW identities       : {len(xq)}\n\n"
            "XQLFW is built from LFW images, so this is expected unless the "
            "development split was rebuilt to exclude every XQLFW identity. "
            "Evaluating on XQLFW while calibrating on these identities would "
            "make the test set non-independent and the comparison invalid.\n\n"
            "Fix: rebuild the LFW split excluding the XQLFW identities, e.g.\n"
            "  python -m research.experiment xqlfw-exclusion-list\n"
            "then re-run split/pairs/features/scores/calibration on the reduced "
            "identity set before evaluating on XQLFW."
        )

    return {"status": "PASS", "overlap": 0,
            "calibration_identities": len(cal),
            "xqlfw_identities": len(xq),
            "calibration_source": calibration_source}


def calibration_overlap_report(calibration_identities: Iterable[str],
                               xqlfw_identities: Iterable[str],
                               *, calibration_source: str = "LFW development split"
                               ) -> dict[str, Any]:
    """Return a non-fatal leakage report for clearly marked diagnostic runs."""
    cal = set(calibration_identities)
    xq = set(xqlfw_identities)
    overlap = sorted(cal & xq)
    return {
        "status": "FAIL_DIAGNOSTIC_ONLY",
        "overlap": len(overlap),
        "overlap_examples": overlap[:20],
        "calibration_identities": len(cal),
        "xqlfw_identities": len(xq),
        "calibration_source": calibration_source,
        "warning": (
            "XQLFW shares identities with the LFW development split used to fit "
            "thresholds. Metrics from this run are for advisor/protocol review "
            "only and must not be reported as publish-valid benchmark results."
        ),
    }


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def save_xqlfw_pairs(pairs: Sequence[Pair], out_dir: Path, *, assets: XqlfwAssets,
                     seed: int, build_report: dict[str, Any],
                     leakage_report: dict[str, Any] | None,
                     overwrite: bool = False) -> dict[str, Any]:
    """Write ``test_pairs.csv`` and the XQLFW manifest into *out_dir*."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "test_pairs.csv"
    manifest_path = out_dir / "xqlfw_manifest.json"

    if target.exists() and not overwrite and manifest_path.is_file():
        raise XqlfwError(
            f"{target} already exists. Overwriting it would invalidate any "
            "features, scores or lock already derived from it. Pass "
            "--overwrite-pairs to replace it deliberately."
        )

    from research.protocol import validate_pairs  # noqa: PLC0415

    validation = validate_pairs(list(pairs), identities_of(pairs), "test")

    from research.survface_prepare import atomic_write

    def _pairs(fh):
        w = csv.DictWriter(fh, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(asdict(p) for p in pairs)

    atomic_write(target, _pairs)

    idents = sorted(identities_of(pairs))
    with (out_dir / "test_identities.csv").open("w", newline="",
                                                encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["identity"])
        w.writerows([[i] for i in idents])

    manifest = {
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "name": "XQLFW (Cross-Quality Labeled Faces in the Wild)",
            "citation": ("Knoche, M., Hoermann, S., Rigoll, G. "
                         "Cross-Quality LFW: A Database for Analyzing "
                         "Cross-Resolution Image Face Recognition in "
                         "Unconstrained Environments. IEEE FG 2021. "
                         "doi:10.1109/FG52635.2021.9666960"),
            "project_url": PROJECT_URL,
            "role_in_this_study": ("independent TEST benchmark only; thresholds "
                                   "are never calibrated on XQLFW"),
        },
        "source_assets": {
            **assets.describe(),
            "pairs_file_sha256": _sha256_path(assets.pairs_file),
            "database_sha256": (_sha256_path(assets.database)
                                if assets.database.is_file()
                                else "DIRECTORY-NOT-HASHED"),
        },
        "seed": seed,
        "orientation_rule": ORIENTATION_RULE,
        "build_report": build_report,
        "validation": validation,
        "identities": len(idents),
        "leakage_check": leakage_report or {
            "status": "NOT-RUN",
            "note": ("No calibration identity list was supplied. Run "
                     "'xqlfw-check-leakage' before evaluating."),
        },
        "alpha_feasibility": assess_alpha_feasibility(validation["impostor"]),
        "conditions_note": ("XQLFW already encodes the quality variation in the "
                            "data itself. Do NOT additionally apply this "
                            "project's synthetic low-resolution degradation to "
                            "XQLFW probes: run features with --clean-only."),
        "outputs": ["test_pairs.csv", "test_identities.csv", "xqlfw_manifest.json"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    logger.info("wrote %s (%d pairs)", target.name, len(pairs))
    return manifest


# --------------------------------------------------------------------------- #
def prepare(raw_dir: Path, out_dir: Path, *, seed: int,
            calibration_identities_csv: Path | None = None,
            overwrite: bool = False,
            allow_duplicate_pairs: bool = False,
            allow_calibration_overlap_for_diagnostic: bool = False
            ) -> dict[str, Any]:
    """End-to-end: locate assets, parse protocol, build and save pairs."""
    assets = locate_assets(raw_dir)
    raw_pairs = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
    index = build_image_index(assets)
    pairs, report = build_pairs(raw_pairs, index, seed=seed,
                                allow_duplicate_pairs=allow_duplicate_pairs)

    leakage = None
    if calibration_identities_csv is not None:
        cal = read_identities(calibration_identities_csv)
        if allow_calibration_overlap_for_diagnostic:
            leakage = calibration_overlap_report(cal, identities_of(pairs))
        else:
            leakage = assert_no_calibration_overlap(cal, identities_of(pairs))

    return save_xqlfw_pairs(pairs, out_dir, assets=assets, seed=seed,
                            build_report=report, leakage_report=leakage,
                            overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["inspect", "pairs", "check-leakage"])
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=20260727)
    ap.add_argument("--calibration-identities", type=Path, default=None)
    ap.add_argument("--overwrite-pairs", action="store_true")
    ap.add_argument("--allow-duplicate-pairs", action="store_true")
    ap.add_argument("--allow-calibration-overlap-for-diagnostic", action="store_true",
                    help=("write XQLFW pairs even when calibration identities "
                          "overlap; diagnostic/protocol review only"))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")

    if args.command == "inspect":
        assets = locate_assets(args.raw_dir)
        raw_pairs = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
        index = build_image_index(assets)
        idents = {rp.identity_a for rp in raw_pairs} | {rp.identity_b for rp in raw_pairs}
        result = {
            **assets.describe(),
            "protocol_pairs": len(raw_pairs),
            "genuine": sum(1 for r in raw_pairs if r.label == 1),
            "impostor": sum(1 for r in raw_pairs if r.label == 0),
            "identities_in_protocol": len(idents),
            "images_in_database": len(index),
        }
    elif args.command == "pairs":
        result = prepare(args.raw_dir, args.out_dir, seed=args.seed,
                         calibration_identities_csv=args.calibration_identities,
                         overwrite=args.overwrite_pairs,
                         allow_duplicate_pairs=args.allow_duplicate_pairs,
                         allow_calibration_overlap_for_diagnostic=(
                             args.allow_calibration_overlap_for_diagnostic))
    else:
        if args.calibration_identities is None:
            raise SystemExit("check-leakage requires --calibration-identities")
        assets = locate_assets(args.raw_dir)
        raw_pairs = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
        xq = {rp.identity_a for rp in raw_pairs} | {rp.identity_b for rp in raw_pairs}
        result = assert_no_calibration_overlap(
            read_identities(args.calibration_identities), xq)

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
