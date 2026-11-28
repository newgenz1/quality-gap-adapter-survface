"""QMUL-SurvFace dataset adapter — native low-resolution verification benchmark.

QMUL-SurvFace (Cheng, Zhu & Gong, 2018) is the only large surveillance face
benchmark whose low resolution is **native**: 463,507 images of 15,573
identities at ~24x20 px average, captured by real CCTV, *not* produced by
down-sampling high-resolution images.

Role in this project
--------------------
This is the benchmark that answers the hardest reviewer question:

    "Is your result a property of your method, or an artefact of the particular
     synthetic degradation you chose?"

LFW low-resolution is our own degradation. XQLFW is someone else's degradation,
but still synthetic. **SurvFace is not synthetic at all.** If the ranking of the
threshold strategies holds here too, the finding is not an artefact of any
degradation design.

Its official verification protocol is also a direct match for this project's
framing: it is scored with **TAR@FAR**, where FAR is the fraction of unmatched
pairs above threshold (our FMR) and FRR the fraction of matched pairs below it
(our FNMR).

Used as an independent **test** set only; thresholds stay calibrated on LFW dev.

Format caveat — read this
-------------------------
The archive is distributed via Google Drive and could not be inspected while
this adapter was written, so the exact internal layout is **UNVERIFIED**. The
reader is therefore deliberately permissive: it accepts ``.mat``, ``.txt`` and
``.csv`` protocol files and searches for the pair lists by name pattern.

**Run ``inspect`` first.** It reports what is actually in the archive --
directory tree, candidate protocol files, and the variable names inside any
``.mat`` -- so the layout can be confirmed before any pair list is built.

Licence
-------
QMUL-SurvFace is released for **academic research purposes only**. The images
originate from existing person re-identification datasets and copyright remains
with the original owners.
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

logger = logging.getLogger("research.survface")

CODE_VERSION = "survface_prepare.py/1.0.0"

DEFAULT_RAW_DIR = REPO_ROOT / "research" / "raw" / "survface"
DEFAULT_OUT_DIR = REPO_ROOT / "research" / "outputs" / "survface_experiment"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
ARCHIVE_CANDIDATES = ("QMUL-SurvFace.zip", "QMUL_SurvFace.zip", "survface.zip")

DOWNLOAD_PAGE = "https://qmul-survface.github.io/"
PROTOCOL_PAGE = "https://qmul-survface.github.io/protocols.html"
GOOGLE_DRIVE = "https://drive.google.com/open?id=13ch6BPaexlKt8gXB_I8aX7p1G3yPm2Bl"
BAIDU = "https://pan.baidu.com/s/1O55042SMxLYqBWdGGQ_4_g"

POSITIVE_HINTS = ("positive", "matched_pairs", "match_pairs", "genuine", "pos_")
NEGATIVE_HINTS = ("negative", "unmatched", "mismatch", "impostor", "imposter", "neg_")

# Upstream defines the pair order; we preserve it rather than re-randomising.
ORIENTATION_RULE = ("upstream QMUL-SurvFace pair order preserved "
                    "(img1=reference, img2=probe); NOT re-randomised")

__all__ = [
    "SurvFaceError", "SurvFaceAssets", "locate_assets", "inspect_layout",
    "parse_protocol_table", "build_pairs", "save_survface_pairs", "prepare",
]


class SurvFaceError(RuntimeError):
    """Missing assets, unrecognised protocol layout, or malformed pair data."""


# --------------------------------------------------------------------------- #
# asset discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SurvFaceAssets:
    root: Path
    kind: str            # "zip" | "directory"
    raw_dir: Path

    def describe(self) -> dict[str, str]:
        return {"root": str(self.root), "kind": self.kind}


def _missing_message(raw_dir: Path) -> str:
    return "\n".join([
        "QMUL-SurvFace dataset not found. Nothing was downloaded automatically.",
        "",
        f"Expected directory: {raw_dir}",
        "",
        "Place EITHER the archive OR an extracted directory there:",
        f"  {raw_dir / 'QMUL-SurvFace.zip'}",
        f"  {raw_dir / 'QMUL-SurvFace'}/",
        "",
        "Download (389 MB) from the official project page:",
        f"  {DOWNLOAD_PAGE}",
        f"    Google Drive : {GOOGLE_DRIVE}",
        f"    Baidu Cloud  : {BAIDU}",
        "",
        "The download is hosted on Google Drive, which requires an interactive",
        "confirmation step; it cannot be fetched non-interactively. Download it",
        "in a browser and copy it into the directory above.",
        "",
        "LICENCE: academic research purposes only. The images come from existing",
        "person re-identification datasets and copyright remains with the",
        "original owners. Record this in the thesis.",
        "",
        "After placing the files, run:",
        "  python -m research.survface_prepare inspect",
        "which reports the actual archive layout before any pair list is built.",
    ])


def locate_assets(raw_dir: Path | str = DEFAULT_RAW_DIR) -> SurvFaceAssets:
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise SurvFaceError(_missing_message(raw_dir))

    for name in ARCHIVE_CANDIDATES:
        p = raw_dir / name
        if p.is_file():
            return SurvFaceAssets(p, "zip", raw_dir)
    for p in sorted(raw_dir.glob("*.zip")):
        return SurvFaceAssets(p, "zip", raw_dir)

    for cand in (raw_dir / "QMUL-SurvFace", raw_dir):
        if cand.is_dir() and any(cand.iterdir()):
            return SurvFaceAssets(cand, "directory", raw_dir)

    raise SurvFaceError(_missing_message(raw_dir))


def _list_members(assets: SurvFaceAssets) -> list[str]:
    if assets.kind == "zip":
        with zipfile.ZipFile(assets.root) as zf:
            return [n for n in zf.namelist() if not n.endswith("/")]
    out: list[str] = []
    for dirpath, _d, files in os.walk(assets.root):
        for f in files:
            out.append(str(Path(dirpath).joinpath(f).relative_to(assets.root)))
    return out


def _read_member(assets: SurvFaceAssets, member: str) -> bytes:
    if assets.kind == "zip":
        with zipfile.ZipFile(assets.root) as zf:
            return zf.read(member)
    return (assets.root / member).read_bytes()


# --------------------------------------------------------------------------- #
# inspection — run this first
# --------------------------------------------------------------------------- #
def _classify(name: str) -> str | None:
    low = name.lower()
    if any(h in low for h in POSITIVE_HINTS):
        return "positive"
    if any(h in low for h in NEGATIVE_HINTS):
        return "negative"
    return None


def inspect_layout(assets: SurvFaceAssets, max_examples: int = 8) -> dict[str, Any]:
    """Report what is actually inside the distribution.

    Written because the archive layout could not be verified in advance: this
    turns "guess the format" into one concrete observation.
    """
    members = _list_members(assets)
    images = [m for m in members if Path(m).suffix.lower() in IMAGE_EXTS]
    tables = [m for m in members
              if Path(m).suffix.lower() in {".mat", ".txt", ".csv", ".json"}]

    top: dict[str, int] = {}
    for m in members:
        head = m.replace("\\", "/").split("/")[0]
        top[head] = top.get(head, 0) + 1

    candidates: dict[str, list[str]] = {"positive": [], "negative": [],
                                        "unclassified": []}
    for t in tables:
        candidates[_classify(t) or "unclassified"].append(t)

    mat_vars: dict[str, Any] = {}
    for t in tables:
        if Path(t).suffix.lower() != ".mat":
            continue
        try:
            import io

            from scipy.io import loadmat
            d = loadmat(io.BytesIO(_read_member(assets, t)))
            mat_vars[t] = {k: str(getattr(v, "shape", type(v).__name__))
                           for k, v in d.items() if not k.startswith("__")}
        except ImportError:
            mat_vars[t] = "scipy not installed - pip install scipy"
        except Exception as exc:  # noqa: BLE001
            mat_vars[t] = f"unreadable: {type(exc).__name__}: {exc}"

    return {
        **assets.describe(),
        "total_members": len(members),
        "images": len(images),
        "top_level_entries": dict(sorted(top.items(), key=lambda kv: -kv[1])[:15]),
        "protocol_table_candidates": candidates,
        "mat_variables": mat_vars,
        "example_images": images[:max_examples],
        "next_step": ("Confirm which tables hold the matched/unmatched pair "
                      "lists, then run 'pairs --positive <member> "
                      "--negative <member>' (or rely on auto-detection)."),
    }


# --------------------------------------------------------------------------- #
# protocol parsing
# --------------------------------------------------------------------------- #
def parse_protocol_table(data: bytes, member: str) -> list[tuple[str, str]]:
    """Extract ``(image_a, image_b)`` rows from a ``.mat``, ``.csv`` or ``.txt``.

    Only the two image names are taken; the genuine/impostor label comes from
    *which* list a row belongs to, exactly as the official protocol defines it.
    """
    suffix = Path(member).suffix.lower()
    if suffix == ".mat":
        return _parse_mat(data, member)
    return _parse_text(data.decode("utf-8", errors="replace"), member)


def _looks_like_image_name(s: str) -> bool:
    return Path(str(s).strip()).suffix.lower() in IMAGE_EXTS


def _parse_mat(data: bytes, member: str) -> list[tuple[str, str]]:
    import io

    try:
        from scipy.io import loadmat
    except ImportError as exc:      # pragma: no cover - environment dependent
        raise SurvFaceError(
            "Reading the .mat protocol requires scipy. Install it with "
            "`pip install scipy`, or supply the pair list as .csv/.txt."
        ) from exc

    try:
        mat = loadmat(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise SurvFaceError(f"{member}: cannot read as MATLAB file ({exc})") from exc

    for key, val in mat.items():
        if key.startswith("__"):
            continue
        rows = _rows_from_array(val)
        if rows:
            logger.info("%s: using variable %r (%d rows)", member, key, len(rows))
            return rows

    raise SurvFaceError(
        f"{member}: no variable containing image-name pairs was found. "
        f"Variables present: {[k for k in mat if not k.startswith('__')]}. "
        "Run 'inspect' and pass the correct member explicitly."
    )


def _rows_from_array(val: Any) -> list[tuple[str, str]]:
    """Coerce a MATLAB cell/char array into ``(name_a, name_b)`` rows."""
    import numpy as np

    arr = np.asarray(val, dtype=object)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return []

    rows: list[tuple[str, str]] = []
    for r in arr:
        a, b = _scalar_str(r[0]), _scalar_str(r[1])
        if a and b and _looks_like_image_name(a) and _looks_like_image_name(b):
            rows.append((a, b))
    return rows


def _scalar_str(x: Any) -> str:
    import numpy as np

    while isinstance(x, np.ndarray) and x.size >= 1:
        x = x.flat[0]
    return str(x).strip() if x is not None else ""


def _parse_text(text: str, member: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in re.split(r"[,\t ]+", line) if p.strip()]
        names = [p for p in parts if _looks_like_image_name(p)]
        if len(names) >= 2:
            rows.append((names[0], names[1]))
        elif parts:
            raise SurvFaceError(
                f"{member} line {line_no}: expected two image filenames, got "
                f"{parts!r}."
            )
    if not rows:
        raise SurvFaceError(f"{member}: no pair rows found.")
    return rows


def autodetect_tables(assets: SurvFaceAssets) -> tuple[str, str]:
    """Pick the matched and unmatched pair tables by name."""
    members = _list_members(assets)
    tables = [m for m in members
              if Path(m).suffix.lower() in {".mat", ".txt", ".csv"}]
    pos = [t for t in tables if _classify(t) == "positive"]
    neg = [t for t in tables if _classify(t) == "negative"]

    if len(pos) != 1 or len(neg) != 1:
        raise SurvFaceError(
            "Could not unambiguously identify the matched/unmatched pair tables.\n"
            f"  positive candidates: {pos}\n"
            f"  negative candidates: {neg}\n"
            "Run 'python -m research.survface_prepare inspect' and pass the "
            "correct members with --positive and --negative."
        )
    return pos[0], neg[0]


# --------------------------------------------------------------------------- #
# identity handling
# --------------------------------------------------------------------------- #
DEFAULT_IDENTITY_RE = r"^(?P<identity>\d+)"


def extract_identity(image_name: str, pattern: str = DEFAULT_IDENTITY_RE) -> str | None:
    """Identity from a SurvFace filename, e.g. ``0012_034_...jpg`` -> ``0012``."""
    stem = Path(image_name).name
    m = re.match(pattern, stem)
    if not m:
        return None
    try:
        return m.group("identity")
    except IndexError:
        return m.group(0)


# --------------------------------------------------------------------------- #
# pair construction
# --------------------------------------------------------------------------- #
def build_pairs(positive: Sequence[tuple[str, str]],
                negative: Sequence[tuple[str, str]],
                image_index: dict[str, str], *, seed: int, reader,
                identity_pattern: str = DEFAULT_IDENTITY_RE,
                ) -> tuple[list[Pair], dict[str, Any]]:
    """Turn the two official lists into :class:`Pair` records.

    The label is taken from *which list* a row came from -- that is the
    benchmark's own definition -- and never re-derived from the filenames.
    Identities are parsed only so the identity-aware bootstrap has clusters.
    """
    pairs: list[Pair] = []
    missing: list[str] = []
    unparsed_identity: list[str] = []
    sha: dict[str, str] = {}
    seen: dict[tuple[str, str], int] = {}      # key -> label first seen with
    duplicates = 0
    contradictions: list[dict[str, Any]] = []
    label_conflicts: list[dict[str, Any]] = []

    for label, rows in ((1, positive), (0, negative)):
        for n, (a, b) in enumerate(rows):
            pa, pb = image_index.get(Path(a).name), image_index.get(Path(b).name)
            if pa is None:
                missing.append(a)
            if pb is None:
                missing.append(b)
            if pa is None or pb is None:
                continue

            key = tuple(sorted((pa, pb)))
            if key in seen:
                if seen[key] != label:
                    # The same image pair listed as BOTH matched and unmatched.
                    # Deduplicating that away would silently pick one meaning.
                    contradictions.append({"image_a": a, "image_b": b,
                                           "first_label": seen[key],
                                           "second_label": label})
                duplicates += 1
                continue
            seen[key] = label

            ida = extract_identity(a, identity_pattern)
            idb = extract_identity(b, identity_pattern)
            if ida is None or idb is None:
                unparsed_identity.append(a if ida is None else b)
                continue

            # The official label is authoritative. If the filename-derived
            # identities disagree with it, record the conflict and keep the
            # official label -- silently "fixing" it would alter the benchmark.
            if (ida == idb) != (label == 1):
                label_conflicts.append({"image_a": a, "image_b": b,
                                        "official_label": label,
                                        "identity_a": ida, "identity_b": idb})
                if label == 0:
                    # keep the pair usable for validation while staying honest
                    idb = f"{idb}#neg{n}"
                else:
                    ida = idb

            for p in (pa, pb):
                if p not in sha:
                    sha[p] = hashlib.sha256(reader(p)).hexdigest()

            pid = (f"survface_G{len([x for x in pairs if x.label == 1]):06d}"
                   if label == 1 else
                   f"survface_I{len([x for x in pairs if x.label == 0]):06d}")
            pairs.append(Pair(
                pair_id=pid, split="test", reference_path=pa, probe_path=pb,
                reference_identity=ida, probe_identity=idb, label=label,
                pair_type="genuine" if label == 1 else "impostor",
                orientation_seed=seed,
                reference_sha256=sha[pa], probe_sha256=sha[pb],
            ))

    if missing:
        raise SurvFaceError(
            f"{len(missing)} image(s) named by the protocol are absent from the "
            f"distribution, e.g. {missing[:5]}. Pairs are not dropped silently. "
            "Check the protocol tables and the image directory belong together."
        )
    if contradictions:
        raise SurvFaceError(
            f"{len(contradictions)} image pair(s) appear in BOTH the matched and "
            f"unmatched lists, e.g. {contradictions[:3]}. The benchmark would be "
            "self-contradictory; deduplicating silently would pick one meaning "
            "arbitrarily. Verify the protocol tables passed via --positive and "
            "--negative are the intended ones."
        )
    if unparsed_identity:
        raise SurvFaceError(
            f"Could not parse an identity from {len(unparsed_identity)} filename(s), "
            f"e.g. {unparsed_identity[:5]}, using pattern {identity_pattern!r}.\n"
            "Identities are required for the identity-aware bootstrap: without "
            "them the confidence intervals would be computed as if every "
            "comparison were independent, which understates the variance. "
            "Pass a correct --identity-pattern."
        )

    report = {
        "positive_rows": len(positive), "negative_rows": len(negative),
        "pairs_built": len(pairs),
        "genuine": sum(1 for p in pairs if p.label == 1),
        "impostor": sum(1 for p in pairs if p.label == 0),
        "unique_images": len(sha),
        "identities": len({p.reference_identity for p in pairs} |
                          {p.probe_identity for p in pairs}),
        "duplicate_pairs_skipped": duplicates,
        "cross_list_contradictions": len(contradictions),
        "label_identity_conflicts": len(label_conflicts),
        "label_identity_conflict_examples": label_conflicts[:5],
        "identity_pattern": identity_pattern,
    }
    return pairs, report


VERIFICATION_SUBDIR = "Face_Verification_Test_Set/verification_images/"
TRAIN_SUBDIR = "training_set/"


def build_train_index(assets: SurvFaceAssets, *, max_identities: int = 1200,
                      max_images_per_identity: int = 4, seed: int = 20260727,
                      identity_pattern: str = DEFAULT_IDENTITY_RE,
                      reader=None) -> dict[str, list]:
    """``{identity: [ImageRef, ...]}`` from the SurvFace **training** set.

    Why this exists
    ---------------
    The training split of QMUL-SurvFace (5,319 identities) is disjoint from LFW
    and therefore from XQLFW, which is derived from LFW. Calibrating thresholds
    here makes **all three** evaluation sets independent test sets at once,
    instead of only two: it is the only calibration source in this project that
    does not overlap XQLFW.

    Sampling is capped and seeded because the full training split is 220k
    images; a few thousand is already far beyond the pair capacity the protocol
    needs, and hashing every image would dominate the runtime.
    """
    import random

    from research.split import ImageRef

    if reader is None:
        from research.features import read_image_bytes as reader  # noqa: PLC0415

    members = [m for m in _list_members(assets)
               if TRAIN_SUBDIR in m.replace("\\", "/")
               and Path(m).suffix.lower() in IMAGE_EXTS]
    if not members:
        raise SurvFaceError(
            f"No images found under {TRAIN_SUBDIR!r} in {assets.root}. "
            "The training split is required to calibrate thresholds on data "
            "that is disjoint from LFW and XQLFW."
        )

    rel = _repo_relative(assets.root) if assets.kind == "zip" else None
    by_id: dict[str, list[str]] = {}
    for m in members:
        ident = extract_identity(Path(m).name, identity_pattern)
        if ident is None:
            continue
        by_id.setdefault(ident, []).append(m)

    rng = random.Random(seed)
    idents = sorted(k for k, v in by_id.items() if len(v) >= 2)
    if len(idents) > max_identities:
        idents = sorted(rng.sample(idents, max_identities))

    out: dict[str, list] = {}
    for ident in idents:
        picked = sorted(by_id[ident])
        if len(picked) > max_images_per_identity:
            picked = sorted(rng.sample(picked, max_images_per_identity))
        refs = []
        for m in picked:
            path = f"{rel}::{m}" if rel else _repo_relative(assets.root / m)
            refs.append(ImageRef(ident, path,
                                 hashlib.sha256(reader(path)).hexdigest()))
        out[ident] = refs
    return out


def resolve_image_scope(assets: SurvFaceAssets, scope: str | None) -> str | None:
    """Choose which part of the distribution the image index covers.

    The verification images are a *subset of the whole test set*: every one of
    them also exists under the identification set with the **same basename**.
    Indexing the entire archive by basename would therefore let zip iteration
    order decide which path is recorded. Restricting to the verification
    directory makes the provenance deterministic.
    """
    if scope is not None:
        return scope or None
    members = _list_members(assets)
    if any(VERIFICATION_SUBDIR in m.replace("\\", "/") for m in members):
        return VERIFICATION_SUBDIR
    return None


def build_image_index(assets: SurvFaceAssets, scope: str | None = None
                      ) -> dict[str, str]:
    """Basename -> path readable by ``research.features.read_image_bytes``.

    *scope*, when given, restricts indexing to members whose path contains it.
    A basename that is ambiguous **within** the scope is a hard error: silently
    keeping one of them would make the pair list depend on iteration order.
    """
    index: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}

    def _add(name: str, path: str, member: str) -> None:
        if name in index:
            collisions.setdefault(name, [index[name]]).append(member)
        index[name] = path

    if assets.kind == "zip":
        rel = _repo_relative(assets.root)
        with zipfile.ZipFile(assets.root) as zf:
            for m in zf.namelist():
                if Path(m).suffix.lower() not in IMAGE_EXTS:
                    continue
                if scope and scope not in m.replace("\\", "/"):
                    continue
                _add(Path(m).name, f"{rel}::{m}", m)
    else:
        for dirpath, _d, files in os.walk(assets.root):
            for f in files:
                if Path(f).suffix.lower() not in IMAGE_EXTS:
                    continue
                full = Path(dirpath) / f
                if scope and scope not in full.as_posix():
                    continue
                _add(f, _repo_relative(full), full.as_posix())

    if collisions:
        first = next(iter(collisions.items()))
        raise SurvFaceError(
            f"{len(collisions)} image basename(s) are ambiguous within scope "
            f"{scope!r}, e.g. {first[0]} -> {first[1][:3]}. The protocol "
            "identifies images by name only, so this cannot be resolved "
            "deterministically. Narrow --images-subdir."
        )
    if not index:
        raise SurvFaceError(
            f"No images found under {assets.root}"
            + (f" within scope {scope!r}" if scope else "")
        )
    return index


def _repo_relative(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def atomic_write(path: Path, write_fn) -> None:
    """Write via a temporary file and rename into place.

    A run interrupted part-way must never leave a *truncated* artefact at the
    real path: a half-written pair list is silently consumable by the feature
    and score stages, which is far worse than no file at all.
    """
    tmp = path.with_suffix(path.suffix + ".partial")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            write_fn(fh)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
def save_survface_pairs(pairs: Sequence[Pair], out_dir: Path, *,
                        assets: SurvFaceAssets, seed: int,
                        build_report: dict[str, Any], tables: tuple[str, str],
                        overwrite: bool = False) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "test_pairs.csv"
    manifest_path = out_dir / "survface_manifest.json"
    if target.exists() and not overwrite:
        if manifest_path.is_file():
            raise SurvFaceError(
                f"{target} already exists from a completed run. Overwriting it "
                "would invalidate any features, scores or lock derived from it. "
                "Pass --overwrite-pairs."
            )
        # pairs present but no manifest -> a previous run died part-way and the
        # pair list may be truncated. Replacing it is the safe action.
        logger.warning("found %s without a manifest: a previous run did not "
                       "finish, so that file may be truncated. Rebuilding it.",
                       target.name)

    from research.protocol import validate_pairs

    idents = ({p.reference_identity for p in pairs} |
              {p.probe_identity for p in pairs})
    validation = validate_pairs(list(pairs), idents, "test")

    def _pairs(fh):
        w = csv.DictWriter(fh, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(asdict(p) for p in pairs)

    def _idents(fh):
        w = csv.writer(fh)
        w.writerow(["identity"])
        w.writerows([[i] for i in sorted(idents)])

    atomic_write(target, _pairs)
    atomic_write(out_dir / "test_identities.csv", _idents)

    manifest = {
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "name": "QMUL-SurvFace (Surveillance Face Recognition Challenge)",
            "citation": ("Cheng, Z., Zhu, X., Gong, S. Surveillance Face "
                         "Recognition Challenge. arXiv:1804.09691, 2018."),
            "project_url": DOWNLOAD_PAGE,
            "protocol_url": PROTOCOL_PAGE,
            "licence": "academic research purposes only",
            "degradation": ("NATIVE low resolution from real CCTV (~24x20 px "
                            "average); NOT synthesised by down-sampling"),
            "role_in_this_study": ("independent TEST benchmark only; thresholds "
                                   "are never calibrated on SurvFace"),
        },
        "source_assets": {
            **assets.describe(),
            "archive_sha256": (_sha256_path(assets.root)
                               if assets.root.is_file() else "DIRECTORY-NOT-HASHED"),
            "positive_table": tables[0],
            "negative_table": tables[1],
        },
        "seed": seed,
        "orientation_rule": ORIENTATION_RULE,
        "build_report": build_report,
        "validation": validation,
        "alpha_feasibility": assess_alpha_feasibility(validation["impostor"]),
        "conditions_note": ("SurvFace images are already natively low-resolution. "
                            "Do NOT apply this project's synthetic degradation: "
                            "run features/scores with --clean-only."),
        "identity_note": ("Identities are parsed from filenames purely to give "
                          "the identity-aware bootstrap its clusters. The "
                          "genuine/impostor label always comes from the official "
                          "matched/unmatched list, never from the filenames."),
        "outputs": ["test_pairs.csv", "test_identities.csv",
                    "survface_manifest.json"],
    }
    atomic_write(manifest_path,
                 lambda fh: fh.write(json.dumps(manifest, indent=2,
                                                ensure_ascii=False)))
    logger.info("wrote %s (%d pairs)", target.name, len(pairs))
    return manifest


def prepare(raw_dir: Path, out_dir: Path, *, seed: int,
            positive: str | None = None, negative: str | None = None,
            identity_pattern: str = DEFAULT_IDENTITY_RE,
            images_subdir: str | None = None,
            overwrite: bool = False) -> dict[str, Any]:
    assets = locate_assets(raw_dir)
    if positive is None or negative is None:
        positive, negative = autodetect_tables(assets)

    pos = parse_protocol_table(_read_member(assets, positive), positive)
    neg = parse_protocol_table(_read_member(assets, negative), negative)
    scope = resolve_image_scope(assets, images_subdir)
    logger.info("image scope: %s", scope or "(entire distribution)")
    index = build_image_index(assets, scope)

    from research.features import read_image_bytes

    pairs, report = build_pairs(pos, neg, index, seed=seed,
                                reader=read_image_bytes,
                                identity_pattern=identity_pattern)
    report["image_scope"] = scope or "(entire distribution)"
    report["images_in_scope"] = len(index)
    return save_survface_pairs(pairs, out_dir, assets=assets, seed=seed,
                               build_report=report,
                               tables=(positive, negative), overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["inspect", "pairs"])
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=20260727)
    ap.add_argument("--positive", default=None)
    ap.add_argument("--negative", default=None)
    ap.add_argument("--identity-pattern", default=DEFAULT_IDENTITY_RE)
    ap.add_argument("--images-subdir", default=None,
                    help="restrict the image index to this sub-path "
                         "(default: the verification image directory)")
    ap.add_argument("--overwrite-pairs", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")

    if args.command == "inspect":
        result = inspect_layout(locate_assets(args.raw_dir))
    else:
        result = prepare(args.raw_dir, args.out_dir, seed=args.seed,
                         positive=args.positive, negative=args.negative,
                         identity_pattern=args.identity_pattern,
                         images_subdir=args.images_subdir,
                         overwrite=args.overwrite_pairs)

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
