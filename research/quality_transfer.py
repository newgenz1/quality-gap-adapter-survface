"""Does the *quality indicator* transfer across datasets, or only the threshold?

The question
------------
``calibrate-quality`` fits quantile edges on development probe observations and
freezes them (:class:`research.calibration.QualityBins`). Those edges are then
applied unchanged at evaluation time - which is correct, and is what makes the
strategy honest. But it carries a hidden assumption: that the *scale* of the
quality indicator means the same thing on the evaluation data as it did on the
development data.

Variance of the Laplacian does not satisfy that assumption. It scales with
image size and with the size of the region it is measured over, and in this
project it is measured over the detected face crop on LFW and XQLFW but over
the whole image on QMUL-SurvFace, which skips detection. Two datasets can
therefore sit in completely disjoint ranges of the same "quality" number.

What this module measures
-------------------------
For every (bins fitted on A, applied to B) pair it reports how the B
observations distribute across A's frozen bins. Two summaries follow:

``max_share``
    The largest share landing in any single bin. At 1/k it is perfectly
    balanced; near 1.0 the bins have collapsed and the quality-conditioned
    strategy has silently degenerated into a global threshold.

``effective_bins``
    ``exp(Shannon entropy of the shares)`` - the number of *equally used* bins
    this distribution is equivalent to. It is continuous and it is the honest
    summary: counting bins that clear a minimum share would call a 98.8% / 1.2%
    split "two bins", when in behaviour it is one bin with a rounding error.
    Perfectly balanced k bins give exactly k.

``bins_at_min_share``
    The plain count of bins holding at least ``--min-share``, reported next to
    ``effective_bins`` so the two can be compared rather than one hiding the
    other.

A collapse found here is not a bug in the calibration code - the code did
exactly what it was told. It is evidence about the indicator, and it explains
why a quality-conditioned result can be indistinguishable from the global one
on a dataset the bins were not fitted on.

Every number is read from the artefacts. Nothing is typed by hand.

Usage::

    python -m research.quality_transfer
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import QualityBins, assign_bin  # noqa: E402

CODE_VERSION = "quality_transfer.py/1.0.0"

OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_CSV = OUTPUTS / "quality_bin_transfer.csv"
DEFAULT_MANIFEST = OUTPUTS / "quality_bin_transfer_manifest.json"

DEFAULT_MIN_SHARE = 0.01

# Below this many effective bins the strategy is applying, in practice, one
# threshold. 1.5 sits between "one bin plus noise" and any genuinely two-way
# split; it is a declared convention, and every row carries the raw shares so a
# reader can apply a different one.
DEFAULT_COLLAPSE_BELOW = 1.5

FIELDS = [
    "bins_fitted_on", "bins_source_dir", "applied_to", "target_dir", "split",
    "feature", "bin", "count", "share",
    "observations", "max_share", "effective_bins", "bins_at_min_share",
    "fitted_bin_count", "source_edges",
    "target_min", "target_q25", "target_median", "target_q75", "target_max",
    "collapsed",
]


class Pairing(NamedTuple):
    """One (bin definition, evaluation dataset) combination."""

    bins_label: str        # human label of where the edges were fitted
    bins_dir: str          # directory holding quality_bin_definition.json
    target_label: str      # human label of the dataset the edges are applied to
    target_dir: str        # directory holding the score file
    split: str             # which score file: dev or test


# Declared, not discovered - mirrors research.cross_calibration.LAYOUT so the
# two tables can be read side by side.
LAYOUT: tuple[Pairing, ...] = (
    Pairing("LFW dev", "main_experiment", "LFW", "main_experiment", "test"),
    Pairing("LFW dev", "main_experiment", "XQLFW", "xqlfw_experiment", "test"),
    Pairing("LFW dev", "main_experiment", "QMUL-SurvFace", "survface_experiment", "test"),
    Pairing("SurvFace-train dev", "survface_calib", "LFW", "main_experiment", "test"),
    Pairing("SurvFace-train dev", "survface_calib", "XQLFW", "xqlfw_experiment", "test"),
    Pairing("SurvFace-train dev", "survface_calib", "QMUL-SurvFace", "survface_experiment", "test"),
)


class QualityTransferError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def load_bins(directory: Path) -> QualityBins:
    """Read a frozen bin definition. Never refits, never guesses."""
    f = directory / "quality_bin_definition.json"
    if not f.is_file():
        raise QualityTransferError(
            f"{f} not found - run `calibrate-quality` for {directory.name} first")
    d = json.loads(f.read_text(encoding="utf-8"))
    return QualityBins(
        feature=d["feature"], edges=[float(e) for e in d["edges"]],
        labels=list(d["labels"]), initial_bin_count=int(d["initial_bin_count"]),
        final_bin_count=int(d["final_bin_count"]),
        quantile_method=d.get("quantile_method", ""),
        initial_edges=[float(e) for e in d.get("initial_edges", [])],
        merge_history=list(d.get("merge_history", [])),
    )


def load_quality_values(directory: Path, split: str, feature: str) -> np.ndarray:
    """Probe quality observations from a score file, unusable rows dropped.

    Rows are the unit here rather than unique images: the question is what a
    deployed rule would see when it processes this pair list, and it sees every
    row.
    """
    f = directory / f"{split}_scores.csv"
    if not f.is_file():
        raise QualityTransferError(
            f"{f} not found - run `scores-{split}` for {directory.name} first")
    vals: list[float] = []
    with f.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if feature not in (reader.fieldnames or []):
            raise QualityTransferError(
                f"{f} has no column {feature!r}; available: {reader.fieldnames}")
        for r in reader:
            try:
                v = float(r[feature])
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append(v)
    if not vals:
        raise QualityTransferError(f"{f}: no usable {feature} observations")
    return np.asarray(vals, dtype=float)


# --------------------------------------------------------------------------- #
def effective_bin_count(shares: dict[str, float]) -> float:
    """``exp(H)`` of the share distribution: equally-used-bin equivalent.

    Perfectly balanced k bins give exactly k; everything in one bin gives 1.
    Empty bins contribute nothing, using the standard ``0 log 0 = 0``.
    """
    h = -sum(p * math.log(p) for p in shares.values() if p > 0.0)
    return math.exp(h)


def occupancy(values: np.ndarray, bins: QualityBins,
              min_share: float = DEFAULT_MIN_SHARE,
              collapse_below: float = DEFAULT_COLLAPSE_BELOW) -> dict[str, Any]:
    """Distribute *values* over frozen *bins* and summarise the spread."""
    counts = {lab: 0 for lab in bins.labels}
    for v in values:
        counts[assign_bin(float(v), bins)] += 1

    n = int(values.size)
    shares = {lab: c / n for lab, c in counts.items()}
    effective = effective_bin_count(shares)
    return {
        "counts": counts,
        "shares": shares,
        "observations": n,
        "max_share": max(shares.values()),
        "effective_bins": effective,
        "bins_at_min_share": sum(1 for s in shares.values() if s >= min_share),
        # A judgement with a stated rule, not a vibe: below the declared
        # threshold one bin is doing effectively all the work, so the
        # quality-conditioned strategy has become the global one.
        "collapsed": effective < collapse_below,
    }


def collect(outputs: Path = OUTPUTS, min_share: float = DEFAULT_MIN_SHARE,
            collapse_below: float = DEFAULT_COLLAPSE_BELOW
            ) -> list[dict[str, Any]]:
    """One row per (bin source, target dataset, bin label)."""
    rows: list[dict[str, Any]] = []
    for p in LAYOUT:
        bins = load_bins(outputs / p.bins_dir)
        values = load_quality_values(outputs / p.target_dir, p.split, bins.feature)
        occ = occupancy(values, bins, min_share, collapse_below)
        edges = ";".join(f"{e:.6f}" for e in bins.edges)
        for lab in bins.labels:
            rows.append({
                "bins_fitted_on": p.bins_label,
                "bins_source_dir": p.bins_dir,
                "applied_to": p.target_label,
                "target_dir": p.target_dir,
                "split": p.split,
                "feature": bins.feature,
                "bin": lab,
                "count": occ["counts"][lab],
                "share": round(occ["shares"][lab], 6),
                "observations": occ["observations"],
                "max_share": round(occ["max_share"], 6),
                "effective_bins": round(occ["effective_bins"], 4),
                "bins_at_min_share": occ["bins_at_min_share"],
                "fitted_bin_count": bins.final_bin_count,
                "source_edges": edges,
                "target_min": round(float(values.min()), 6),
                "target_q25": round(float(np.quantile(values, 0.25)), 6),
                "target_median": round(float(np.median(values)), 6),
                "target_q75": round(float(np.quantile(values, 0.75)), 6),
                "target_max": round(float(values.max()), 6),
                "collapsed": occ["collapsed"],
            })
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--min-share", type=float, default=DEFAULT_MIN_SHARE,
                    help="share below which a bin is treated as unused when "
                         "counting bins_at_min_share (reporting only)")
    ap.add_argument("--collapse-below", type=float, default=DEFAULT_COLLAPSE_BELOW,
                    help="effective_bins below this counts as collapsed")
    args = ap.parse_args(argv)

    rows = collect(args.outputs, args.min_share, args.collapse_below)
    write_csv(rows, args.csv)

    pairs = {}
    for r in rows:
        pairs[(r["bins_fitted_on"], r["applied_to"])] = {
            "max_share": r["max_share"],
            "effective_bins": r["effective_bins"],
            "bins_at_min_share": r["bins_at_min_share"],
            "collapsed": r["collapsed"],
        }

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "min_share": args.min_share,
        "collapse_below": args.collapse_below,
        "pairings": [{"bins_fitted_on": p.bins_label, "bins_source_dir": p.bins_dir,
                      "applied_to": p.target_label, "target_dir": p.target_dir,
                      "split": p.split} for p in LAYOUT],
        "effective_bins_definition": (
            "exp(Shannon entropy of the bin shares): the number of equally used "
            "bins the observed distribution is equivalent to. Balanced k bins "
            "give exactly k; everything in one bin gives 1."),
        "collapsed_rule": f"effective_bins < {args.collapse_below}",
        "interpretation": (
            "A collapsed pairing means the frozen quality bins place almost "
            "every observation of the target dataset into one bin, so the "
            "quality-conditioned strategy applies a single threshold there and "
            "is behaviourally identical to the global strategy. This is a "
            "property of the indicator's scale, not a defect of the calibrator."),
        "rows": len(rows),
        "summary": [{"bins_fitted_on": k[0], "applied_to": k[1], **v}
                    for k, v in pairs.items()],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    print(json.dumps({"csv": str(args.csv), "manifest": str(args.manifest),
                      "rows": len(rows), "summary": manifest["summary"]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
