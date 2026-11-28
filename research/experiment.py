"""Phase 11 - experiment command-line workflow.

Twenty-two separate commands. There is deliberately **no** command that calibrates
and evaluates in one step: the split between "fit on dev" and "measure on test"
is enforced by the process boundary, the experiment lock, and the leakage guard
inside :mod:`research.calibration`.

Intended order::

    capacity -> split -> pairs
    -> features --split dev  -> scores --split dev
    -> features --split test -> scores --split test
    -> calibrate-global -> calibrate-quality -> calibrate-oracle
    -> lock
    -> evaluate-test
    -> bootstrap
    -> discriminability
    -> validate

``evaluate-test`` refuses to run without a verified lock.

``discriminability`` runs last among the reporting steps and is purely additive:
it writes new files, never touches a locked artefact, and cannot change a
threshold. It exists because ``test_metrics.csv`` describes one operating point
and therefore cannot distinguish "the threshold is in the wrong place" from
"the score distributions overlap". See :mod:`research.discriminability`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import (  # noqa: E402
    QualityBins, calibrate_global, calibrate_oracle,
    calibrate_quality_conditioned, fit_quality_bins,
)
from research.discriminability import (  # noqa: E402
    analyse_by_condition, matched_fmr_comparison,
)
from research.discriminability import write_outputs as write_discriminability  # noqa: E402
from research.evaluate import build_strategies, evaluate_all, load_trials, write_outputs  # noqa: E402
from research.lock import create_lock, verify_lock  # noqa: E402
from research.statistics import identity_bootstrap, percentile_ci  # noqa: E402

logger = logging.getLogger("research.experiment")
DEFAULT_OUT = REPO_ROOT / "research" / "outputs" / "main_experiment"
XQLFW_OUT = REPO_ROOT / "research" / "outputs" / "xqlfw_experiment"
XQLFW_RAW_DIR = REPO_ROOT / "research" / "raw" / "xqlfw"
SURVFACE_OUT = REPO_ROOT / "research" / "outputs" / "survface_experiment"
SURVFACE_RAW_DIR = REPO_ROOT / "research" / "raw" / "survface"
QUALITY_FEATURE = "probe_blur_score"


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote %s", path.name)


def _alphas(args) -> list[float]:
    return [float(a) for a in str(args.alpha).split(",") if a.strip()]


# --------------------------------------------------------------------------- #
def cmd_calibrate_global(args) -> dict[str, Any]:
    dev = load_trials(args.out_dir / "dev_scores.csv", "dev", QUALITY_FEATURE)
    res = calibrate_global(dev, _alphas(args), end_to_end=not args.recognition_only)
    _dump(args.out_dir / "global_thresholds.json", res)
    return {a: {k: v for k, v in r.items()
                if k in ("selected_threshold", "development_FMR", "development_FNMR",
                         "genuine_trials", "impostor_trials")}
            for a, r in res["per_alpha"].items()}


def cmd_calibrate_quality(args) -> dict[str, Any]:
    dev = load_trials(args.out_dir / "dev_scores.csv", "dev", QUALITY_FEATURE)
    primary = min(_alphas(args))
    bins = fit_quality_bins(dev, feature=QUALITY_FEATURE, n_bins=args.bins,
                            alpha=primary)
    _dump(args.out_dir / "quality_bin_definition.json", bins.as_dict())
    res = calibrate_quality_conditioned(dev, bins, _alphas(args),
                                        end_to_end=not args.recognition_only)
    _dump(args.out_dir / "quality_conditioned_thresholds.json", res)
    return {"final_bin_count": bins.final_bin_count, "edges": bins.edges,
            "merge_history": bins.merge_history,
            "per_alpha": {a: {k: v.get("selected_threshold", v.get("unavailable"))
                              for k, v in r.items()}
                          for a, r in res["per_alpha"].items()}}


def cmd_calibrate_oracle(args) -> dict[str, Any]:
    dev = load_trials(args.out_dir / "dev_scores.csv", "dev", QUALITY_FEATURE)
    res = calibrate_oracle(dev, _alphas(args), end_to_end=not args.recognition_only)
    _dump(args.out_dir / "oracle_thresholds.json", res)
    return {a: {k: v.get("selected_threshold", v.get("unavailable"))
                for k, v in r.items()} for a, r in res["per_alpha"].items()}


def cmd_lock(args) -> dict[str, Any]:
    cfg = {"alphas": _alphas(args), "quality_feature": QUALITY_FEATURE,
           "bins": args.bins, "recognition_only": args.recognition_only}
    artefact_overrides: dict[str, str] = {}
    features_manifest = args.out_dir / "test_features_manifest.json"
    if features_manifest.is_file():
        fm = json.loads(features_manifest.read_text(encoding="utf-8"))
        cfg["feature_extraction"] = {
            "no_detect": bool(fm.get("no_detect")),
            "conditions": fm.get("conditions", []),
            "detector_sha256": fm.get("detector_sha256"),
        }
        if fm.get("no_detect"):
            artefact_overrides["detector"] = "NO_DETECT"
    dataset_hash = _dataset_archive_hash_from_manifest(args.out_dir)
    if dataset_hash:
        artefact_overrides["dataset_archive"] = dataset_hash
    extra_locked_files = [
        name for name in ("xqlfw_manifest.json", "survface_manifest.json",
                          "imported_calibration_manifest.json",
                          "test_features_manifest.json",
                          "test_scores_manifest.json")
        if (args.out_dir / name).is_file()
    ]
    dataset_archive = _dataset_archive_for_lock(args)
    lock = create_lock(
        args.out_dir, experiment_id=args.experiment_id, repo_root=REPO_ROOT,
        model_path=args.model,
        detector_path=REPO_ROOT / "models" / args.pack_name / args.expected_detector,
        dataset_archive=dataset_archive,
        config=cfg, overwrite=args.overwrite_lock,
        extra_locked_files=extra_locked_files,
        artefact_overrides=artefact_overrides)
    return {"experiment_id": lock["experiment_id"],
            "files_locked": len(lock["locked_files"]),
            "configuration_sha256": lock["configuration_sha256"]}


def _dataset_archive_for_lock(args) -> Path:
    for manifest_name, key in (
        ("survface_manifest.json", "root"),
        ("xqlfw_manifest.json", "database"),
    ):
        p = args.out_dir / manifest_name
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            src = m.get("source_assets", {}).get(key)
            if src:
                return Path(src)
    return REPO_ROOT / "research/raw/lfw/lfw-dataset.zip"


def _dataset_archive_hash_from_manifest(out_dir: Path) -> str | None:
    for manifest_name, key in (
        ("survface_manifest.json", "archive_sha256"),
        ("xqlfw_manifest.json", "database_sha256"),
    ):
        p = out_dir / manifest_name
        if not p.is_file():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        value = m.get("source_assets", {}).get(key)
        if value and value != "DIRECTORY-NOT-HASHED":
            return value
    return None


def _load_calibration(out_dir: Path):
    g = json.loads((out_dir / "global_thresholds.json").read_text(encoding="utf-8"))
    q = json.loads((out_dir / "quality_conditioned_thresholds.json").read_text(encoding="utf-8"))
    b = json.loads((out_dir / "quality_bin_definition.json").read_text(encoding="utf-8"))
    o = json.loads((out_dir / "oracle_thresholds.json").read_text(encoding="utf-8"))
    bins = QualityBins(
        feature=b["feature"], edges=b["edges"], labels=b["labels"],
        initial_bin_count=b["initial_bin_count"], final_bin_count=b["final_bin_count"],
        quantile_method=b["quantile_method"], initial_edges=b["initial_edges"],
        merge_history=b.get("merge_history", []))
    return g, q, bins, o


def cmd_evaluate_test(args) -> dict[str, Any]:
    # Lock verification happens BEFORE the test scores are opened.
    lock_info = verify_lock(args.out_dir, allow_experiment_id=args.experiment_id)
    logger.info("lock verified: %s (%d files)", lock_info["experiment_id"],
                lock_info["files_verified"])

    g, q, bins, o = _load_calibration(args.out_dir)
    test = load_trials(args.out_dir / "test_scores.csv", "test", QUALITY_FEATURE)

    strategies = {a: build_strategies(a, g, q, bins, o) for a in g["per_alpha"]}
    metrics, decisions = evaluate_all(test, strategies, bins)
    write_outputs(args.out_dir, metrics, decisions, lock_info,
                  {"quality_feature": QUALITY_FEATURE,
                   "quality_feature_label": ("observable operational image-quality "
                                             "indicator (NOT a FIQA score)")})

    pooled = [m for m in metrics if m["condition"] == "POOLED"
              and m["evaluation_mode"] == "end_to_end"]
    return {"metric_rows": len(metrics), "decision_rows": len(decisions),
            "pooled_end_to_end": [
                {k: m[k] for k in ("strategy", "alpha", "observed_FMR",
                                   "observed_FNMR", "meets_alpha_on_test")}
                for m in pooled]}


def cmd_discriminability(args) -> dict[str, Any]:
    """Threshold-independent statistics plus the matched-FMR strategy comparison.

    Runs after ``evaluate-test`` and writes only new files: nothing here is part
    of the lock, and nothing here can alter a threshold. The lock is still
    verified first, because the matched-FMR half reads the frozen thresholds and
    a reader must be able to trust that they are the same ones that produced
    ``test_metrics.csv``.
    """
    lock_info = verify_lock(args.out_dir, allow_experiment_id=args.experiment_id)
    test = load_trials(args.out_dir / "test_scores.csv", "test", QUALITY_FEATURE)
    target = _alphas(args)[0]

    rows = analyse_by_condition(test, target)

    matched = None
    if not args.skip_matched_fmr:
        g, q, bins, o = _load_calibration(args.out_dir)
        alpha = sorted(g["per_alpha"], key=float)[0]
        S = build_strategies(alpha, g, q, bins, o)
        matched = matched_fmr_comparison(
            test, {name: s.threshold_of for name, s in S.items()},
            fmr_target=target, end_to_end=not args.recognition_only)

    write_discriminability(args.out_dir, rows, matched, {
        "source_scores": "test_scores.csv",
        "split": "test",
        "fmr_target": target,
        "quality_feature": QUALITY_FEATURE,
        "lock_verification": lock_info,
    })

    pooled = next((r for r in rows if r["condition"] == "POOLED"), {})
    return {
        "conditions": [r["condition"] for r in rows],
        "pooled": {k: pooled.get(k) for k in
                   ("auc", "eer", "d_prime", "impostor_mean",
                    "tar_at_fmr_target")},
        "matched_fmr_rows": 0 if matched is None else len(matched),
    }


def cmd_bootstrap(args) -> dict[str, Any]:
    verify_lock(args.out_dir, allow_experiment_id=args.experiment_id)
    g, q, bins, o = _load_calibration(args.out_dir)
    test = load_trials(args.out_dir / "test_scores.csv", "test", QUALITY_FEATURE)
    alpha = sorted(g["per_alpha"], key=float)[0]
    S = build_strategies(alpha, g, q, bins, o)

    res = identity_bootstrap(
        test, {k: v.decide for k, v in S.items()},
        n_replicates=args.replicates, seed=args.seed,
        end_to_end=not args.recognition_only)

    with (args.out_dir / "bootstrap_replicates.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        if res.replicates:
            w = csv.DictWriter(fh, fieldnames=sorted(res.replicates[0]))
            w.writeheader()
            w.writerows(res.replicates)

    keys = [f"{s}_{m}" for s in S for m in ("FMR", "FNMR")] + \
           ["delta_FNMR_quality_minus_global", "delta_FMR_quality_minus_global"]
    summary = []
    for k in keys:
        ci = percentile_ci(res.series(k))
        summary.append({"quantity": k, **ci})
    with (args.out_dir / "statistical_summary.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({x for r in summary for x in r}))
        w.writeheader()
        w.writerows(summary)

    manifest = {
        "code_version": "experiment.py/1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": ("paired identity-level (cluster) bootstrap; genuine weighted "
                   "m_i, impostor weighted m_i*m_j; all strategies share each "
                   "replicate's weights"),
        "alpha_used": alpha, "seed": args.seed,
        "replicates_requested": res.n_requested, "replicates_valid": res.n_valid,
        "degenerate_replicates": len(res.degenerate),
        "degenerate_examples": res.degenerate[:5],
        "evaluation_mode": "recognition_only" if args.recognition_only else "end_to_end",
        "confidence_level": 0.95,
        "note": "Fixed-threshold test bootstrap. Thresholds are NOT refitted inside replicates.",
    }
    _dump(args.out_dir / "statistical_manifest.json", manifest)
    return {"replicates_valid": res.n_valid,
            "degenerate": len(res.degenerate),
            "intervals": {s["quantity"]: (s["lo"], s["hi"]) for s in summary}}


def _images_by_identity(zip_path: Path) -> tuple[dict[str, list], str]:
    """Enumerate every image in the archive as ``ImageRef`` with its SHA-256.

    Reads bytes straight from the ZIP: no extraction, so the hashes describe the
    exact bytes the feature extractor will later consume.
    """
    import hashlib
    import os
    import zipfile
    from collections import defaultdict

    from research.lfw_prepare import IMAGE_EXTS, detect_image_root_in_names
    from research.split import ImageRef

    zf = zipfile.ZipFile(zip_path)
    names = zf.namelist()
    root = detect_image_root_in_names(names)

    by_id: dict[str, list] = defaultdict(list)
    for n in sorted(names):
        if os.path.splitext(n)[1].lower() not in IMAGE_EXTS:
            continue
        if not n.startswith(root + "/"):
            continue
        ident = n[len(root) + 1:].split("/")[0]
        sha = hashlib.sha256(zf.read(n)).hexdigest()
        by_id[ident].append(ImageRef(ident, f"{_rel_zip(zip_path)}::{n}", sha))
    return dict(by_id), root


def _rel_zip(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def cmd_split(args) -> dict[str, Any]:
    """Identity-disjoint dev/test split, stratified by image-count band."""
    from research.lock import sha256_file
    from research.split import assert_disjoint, check_capacity, create_split, save_split

    by_id, root = _images_by_identity(args.zip)
    exclude_identities = _read_identity_list(args.exclude_identities)
    result = create_split(by_id, dev_fraction=args.dev_fraction, seed=args.seed,
                          min_images=2, stratify=True,
                          exclude_identities=exclude_identities)

    dev_ids, test_ids = result.identity_sets()
    assert_disjoint(dev_ids, test_ids)          # raises before anything is written

    capacity = check_capacity(
        result, min_genuine=args.n_genuine, min_impostor=args.n_impostor,
        max_genuine_per_identity=args.max_genuine_per_identity,
        max_impostor_per_identity_pair=args.max_impostor_per_identity_pair)

    manifest = save_split(result, args.out_dir, overwrite=args.overwrite_split,
                          dataset_archive_sha256=sha256_file(args.zip),
                          image_root=root, capacity_report=capacity,
                          repo_root=REPO_ROOT)
    return {"dev_identities": len(result.dev), "test_identities": len(result.test),
            "excluded_identities": len(result.excluded),
            "explicitly_excluded_identities": len(exclude_identities),
            "identity_overlap": 0, "capacity": capacity,
            "split_manifest": manifest.get("code_version", "written")}


def _read_identity_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    if not path.is_file():
        raise SystemExit(f"--exclude-identities file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return set()
    if "identity" not in rows[0]:
        raise SystemExit(
            f"--exclude-identities requires a CSV with an 'identity' column: {path}"
        )
    return {r["identity"] for r in rows}


def cmd_pairs(args) -> dict[str, Any]:
    """Genuine and impostor pair lists for both splits."""
    from research.protocol import generate_pairs, save_pairs
    from research.split import load_split

    dev_ids, test_ids, _ = load_split(args.out_dir)
    by_id, _ = _images_by_identity(args.zip)

    dev_imgs = {k: v for k, v in by_id.items() if k in set(dev_ids)}
    test_imgs = {k: v for k, v in by_id.items() if k in set(test_ids)}

    caps = {"max_genuine_per_identity": args.max_genuine_per_identity,
            "max_impostor_per_identity_pair": args.max_impostor_per_identity_pair}
    requested = {"genuine": args.n_genuine, "impostor": args.n_impostor}

    dev_pairs = generate_pairs(dev_imgs, "dev", n_genuine=args.n_genuine,
                               n_impostor=args.n_impostor, seed=args.seed, **caps)
    # Same seed for both splits: the identity sets are disjoint, so the draws are
    # already independent, and a single seed is what the protocol manifest
    # records. Using seed+1 here would leave an undocumented parameter.
    test_pairs = generate_pairs(test_imgs, "test", n_genuine=args.n_genuine,
                                n_impostor=args.n_impostor, seed=args.seed, **caps)

    manifest = save_pairs(dev_pairs, test_pairs, args.out_dir, seed=args.seed,
                          caps=caps, requested=requested,
                          dev_identities=set(dev_ids), test_identities=set(test_ids))
    return {"dev_pairs": len(dev_pairs), "test_pairs": len(test_pairs),
            "dev": manifest["dev"], "test": manifest["test"],
            "alpha_feasibility": manifest["alpha_feasibility"]}


# --------------------------------------------------------------------------- #
# XQLFW cross-quality benchmark (independent TEST set; never calibrated on)
# --------------------------------------------------------------------------- #
def _guard_not_main_experiment(args, what: str) -> None:
    """Refuse to write benchmark artefacts over the main LFW experiment."""
    if args.out_dir.resolve() == DEFAULT_OUT.resolve() and not args.force_out_dir:
        raise SystemExit(
            f"Refusing to write {what} into the main experiment directory\n"
            f"  {DEFAULT_OUT}\n"
            "Doing so would overwrite the LFW results. Use a separate directory:\n"
            f"  --out-dir {XQLFW_OUT}\n"
            "(or pass --force-out-dir if this really is what you want)."
        )


def cmd_xqlfw_pairs(args) -> dict[str, Any]:
    """Build the XQLFW pair list in the pipeline's own CSV schema."""
    from research.xqlfw_prepare import prepare

    _guard_not_main_experiment(args, "XQLFW pairs")
    cal = args.calibration_dir / "dev_identities.csv"
    return prepare(args.xqlfw_raw_dir, args.out_dir, seed=args.seed,
                   calibration_identities_csv=cal if cal.is_file() else None,
                   overwrite=args.overwrite_pairs,
                   allow_duplicate_pairs=args.allow_duplicate_pairs,
                   allow_calibration_overlap_for_diagnostic=(
                       args.allow_xqlfw_leakage_for_diagnostic))


def cmd_xqlfw_check_leakage(args) -> dict[str, Any]:
    """Assert the calibration identities do not appear in the XQLFW protocol."""
    from research.xqlfw_prepare import (
        assert_no_calibration_overlap, locate_assets, parse_pairs_file,
        read_identities,
    )

    assets = locate_assets(args.xqlfw_raw_dir)
    raw = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
    xq = {r.identity_a for r in raw} | {r.identity_b for r in raw}
    return assert_no_calibration_overlap(
        read_identities(args.calibration_dir / "dev_identities.csv"), xq)


def cmd_xqlfw_exclusion_list(args) -> dict[str, Any]:
    """Write the identity list that an XQLFW-safe LFW split must exclude.

    Feeding this back into the split stage is what makes XQLFW a genuinely
    independent test set rather than a second look at the calibration data.
    """
    from research.xqlfw_prepare import locate_assets, parse_pairs_file

    assets = locate_assets(args.xqlfw_raw_dir)
    raw = parse_pairs_file(assets.pairs_file.read_text(encoding="utf-8"))
    xq = sorted({r.identity_a for r in raw} | {r.identity_b for r in raw})

    out = args.out_dir / "xqlfw_excluded_identities.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["identity"])
        w.writerows([[i] for i in xq])

    overlap = 0
    cal_csv = args.calibration_dir / "dev_identities.csv"
    if cal_csv.is_file():
        from research.xqlfw_prepare import read_identities
        overlap = len(read_identities(cal_csv) & set(xq))

    return {"excluded_identities": len(xq), "written": str(out),
            "current_dev_overlap": overlap,
            "note": ("Rebuild the LFW split with these identities removed, then "
                     "re-run pairs/features/scores/calibration before evaluating "
                     "on XQLFW.")}


def cmd_survface_inspect(args) -> dict[str, Any]:
    """Report the real archive layout before any pair list is built."""
    from research.survface_prepare import inspect_layout, locate_assets

    return inspect_layout(locate_assets(args.survface_raw_dir))


def cmd_survface_pairs(args) -> dict[str, Any]:
    """Build the SurvFace pair list from its official verification protocol."""
    from research.survface_prepare import prepare

    _guard_not_main_experiment(args, "SurvFace pairs")
    return prepare(args.survface_raw_dir, args.out_dir, seed=args.seed,
                   positive=args.positive, negative=args.negative,
                   identity_pattern=args.identity_pattern,
                   images_subdir=args.images_subdir,
                   overwrite=args.overwrite_pairs)


def cmd_survface_train_split(args) -> dict[str, Any]:
    """Build a calibration split from the SurvFace **training** set.

    This is the only calibration source in the project that is disjoint from
    every evaluation set: LFW, XQLFW (derived from LFW) and the SurvFace test
    split. Calibrating here turns all three into genuinely independent test
    sets, which is what lets XQLFW be reported as a main result instead of a
    diagnostic.

    Reuses ``split.py`` and ``protocol.py`` unchanged; only the image source
    differs.
    """
    from research.lock import sha256_file
    from research.protocol import generate_pairs, save_pairs
    from research.split import assert_disjoint, check_capacity, create_split, save_split
    from research.survface_prepare import build_train_index, locate_assets

    _guard_not_main_experiment(args, "a SurvFace-train calibration split")
    assets = locate_assets(args.survface_raw_dir)
    by_id = build_train_index(
        assets, max_identities=args.max_identities,
        max_images_per_identity=args.max_images_per_identity,
        seed=args.seed, identity_pattern=args.identity_pattern)

    result = create_split(by_id, dev_fraction=args.dev_fraction, seed=args.seed,
                          min_images=2, stratify=True)
    dev_ids, test_ids = result.identity_sets()
    assert_disjoint(dev_ids, test_ids)

    capacity = check_capacity(
        result, min_genuine=args.n_genuine, min_impostor=args.n_impostor,
        max_genuine_per_identity=args.max_genuine_per_identity,
        max_impostor_per_identity_pair=args.max_impostor_per_identity_pair)

    save_split(result, args.out_dir, overwrite=args.overwrite_split,
               dataset_archive_sha256=sha256_file(assets.root)
               if assets.root.is_file() else "DIRECTORY-NOT-HASHED",
               image_root="QMUL-SurvFace/training_set", capacity_report=capacity,
               repo_root=REPO_ROOT)

    caps = {"max_genuine_per_identity": args.max_genuine_per_identity,
            "max_impostor_per_identity_pair": args.max_impostor_per_identity_pair}
    dev_imgs = {k: v for k, v in by_id.items() if k in dev_ids}
    test_imgs = {k: v for k, v in by_id.items() if k in test_ids}
    dev_pairs = generate_pairs(dev_imgs, "dev", n_genuine=args.n_genuine,
                               n_impostor=args.n_impostor, seed=args.seed, **caps)
    test_pairs = generate_pairs(test_imgs, "test", n_genuine=args.n_genuine,
                                n_impostor=args.n_impostor, seed=args.seed, **caps)
    pm = save_pairs(dev_pairs, test_pairs, args.out_dir, seed=args.seed, caps=caps,
                    requested={"genuine": args.n_genuine, "impostor": args.n_impostor},
                    dev_identities=set(dev_ids), test_identities=set(test_ids))

    return {"source": "QMUL-SurvFace training_set",
            "dev_identities": len(result.dev), "test_identities": len(result.test),
            "unique_images": sum(len(v) for v in by_id.values()),
            "capacity": capacity, "dev": pm["dev"], "test": pm["test"],
            "note": ("disjoint from LFW and XQLFW by construction (different "
                     "source dataset), so all three benchmarks stay independent")}


def cmd_import_calibration(args) -> dict[str, Any]:
    """Copy a *frozen* calibration into a benchmark directory.

    The thresholds are reused **byte-identically**; nothing is re-fitted. This is
    what lets an independent benchmark be evaluated under exactly the operating
    points chosen on the LFW development split.
    """
    import shutil

    _guard_not_main_experiment(args, "an imported calibration")
    src, dst = args.calibration_dir, args.out_dir
    dst.mkdir(parents=True, exist_ok=True)

    wanted = ["dev_identities.csv", "dev_pairs.csv", "dev_scores.csv",
              "global_thresholds.json", "quality_bin_definition.json",
              "quality_conditioned_thresholds.json", "oracle_thresholds.json"]
    missing = [f for f in wanted if not (src / f).is_file()]
    if missing:
        raise SystemExit(
            f"Cannot import calibration from {src}: missing {missing}. "
            "Run the calibration stages on the main experiment first."
        )

    copied = {}
    for f in wanted:
        shutil.copy2(src / f, dst / f)
        copied[f] = hashlib.sha256((dst / f).read_bytes()).hexdigest()

    manifest = {
        "code_version": "experiment.py/1.1.0",
        "imported_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_source": str(src),
        "files": copied,
        "note": (f"Thresholds were fitted on the development split of {src.name} "
                 "and are reused unchanged. No re-fitting occurred. The benchmark "
                 "test set is therefore evaluated at operating points chosen "
                 "without any sight of it."),
    }
    _dump(dst / "imported_calibration_manifest.json", manifest)
    return {"imported": len(copied), "from": str(src), "to": str(dst)}


def cmd_validate(args) -> dict[str, Any]:
    """Full validation: artefact presence, lock state, and the test suite."""
    import subprocess

    required = ["dev_identities.csv", "test_identities.csv", "dev_pairs.csv",
                "test_pairs.csv", "dev_scores.csv", "test_scores.csv",
                "global_thresholds.json", "quality_bin_definition.json",
                "quality_conditioned_thresholds.json", "oracle_thresholds.json",
                "experiment_lock.json", "test_metrics.csv", "test_decisions.csv"]
    present = {f: (args.out_dir / f).is_file() for f in required}

    lock_state: Any
    try:
        lock_state = verify_lock(args.out_dir)
    except Exception as exc:  # noqa: BLE001
        lock_state = f"{type(exc).__name__}: {exc}"

    r = subprocess.run([sys.executable, "-m", "pytest", "research/tests", "-q"],
                       cwd=REPO_ROOT, capture_output=True, text=True)
    return {"artefacts_present": present,
            "artefacts_missing": [k for k, v in present.items() if not v],
            "lock_state": lock_state,
            "pytest_exit_code": r.returncode,
            "pytest_tail": r.stdout.strip().splitlines()[-3:] if r.stdout else []}


# --------------------------------------------------------------------------- #
def _delegate(module: str, extra: list[str]):
    """Run one of the existing sub-tools so the workflow has a single entry point."""
    import runpy

    sys.argv = [module, *extra]
    runpy.run_module(module, run_name="__main__")
    return {"delegated_to": module, "argv": extra}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    # comma-separated, NOT nargs="*": a greedy list argument swallows the
    # positional command (e.g. `--alpha 0.01 calibrate-global`).
    ap.add_argument("--alpha", default="0.01",
                    help="comma-separated FMR targets, e.g. 0.01 or 0.01,0.001")
    ap.add_argument("--bins", type=int, default=3)
    ap.add_argument("--experiment-id", default="main_v1")
    ap.add_argument("--model", type=Path,
                    default=REPO_ROOT / "models/buffalo_l/w600k_r50.onnx")
    ap.add_argument("--pack-name", default="buffalo_l")
    ap.add_argument("--expected-detector", default="det_10g.onnx")
    ap.add_argument("--recognition-only", action="store_true",
                    help="calibrate/evaluate excluding processing failures")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260727)
    ap.add_argument("--overwrite-lock", action="store_true")
    ap.add_argument("--overwrite-split", action="store_true")
    ap.add_argument("--zip", type=Path,
                    default=REPO_ROOT / "research/raw/lfw/lfw-dataset.zip")
    ap.add_argument("--exclude-identities", type=Path, default=None,
                    help="CSV with an identity column to remove before splitting; "
                         "used to rebuild an XQLFW-safe LFW calibration split")
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--n-genuine", type=int, default=1500)
    ap.add_argument("--n-impostor", type=int, default=5000)
    ap.add_argument("--max-genuine-per-identity", type=int, default=4)
    ap.add_argument("--max-impostor-per-identity-pair", type=int, default=1)
    ap.add_argument("--xqlfw-raw-dir", type=Path, default=XQLFW_RAW_DIR)
    ap.add_argument("--survface-raw-dir", type=Path, default=SURVFACE_RAW_DIR)
    ap.add_argument("--positive", default=None,
                    help="SurvFace matched-pair table (auto-detected if omitted)")
    ap.add_argument("--negative", default=None,
                    help="SurvFace unmatched-pair table (auto-detected if omitted)")
    ap.add_argument("--identity-pattern", default=r"^(?P<identity>\d+)",
                    help="regex extracting identity from a SurvFace filename")
    ap.add_argument("--max-identities", type=int, default=1200,
                    help="cap identities sampled from the SurvFace training set")
    ap.add_argument("--max-images-per-identity", type=int, default=4)
    ap.add_argument("--images-subdir", default=None,
                    help="restrict the SurvFace image index to this sub-path")
    ap.add_argument("--calibration-dir", type=Path, default=DEFAULT_OUT,
                    help="experiment directory whose calibration is reused "
                         "(import-calibration)")
    ap.add_argument("--skip-matched-fmr", action="store_true",
                    help="discriminability: report only the threshold-free "
                         "statistics and omit the diagnostic matched-FMR "
                         "comparison, which reads test impostor scores")
    ap.add_argument("--overwrite-pairs", action="store_true")
    ap.add_argument("--allow-duplicate-pairs", action="store_true")
    ap.add_argument("--allow-xqlfw-leakage-for-diagnostic", action="store_true",
                    help=("permit XQLFW pair generation despite LFW calibration "
                          "identity overlap; diagnostic/protocol review only"))
    ap.add_argument("--force-out-dir", action="store_true",
                    help="permit an XQLFW command to write into the main "
                         "experiment directory (refused by default)")
    ap.add_argument("command", choices=[
        "capacity", "split", "pairs",
        "features-dev", "features-test", "scores-dev", "scores-test",
        "calibrate-global", "calibrate-quality", "calibrate-oracle",
        "lock", "evaluate-test", "bootstrap", "discriminability", "validate",
        # XQLFW cross-quality benchmark (test-only; never calibrated on)
        "xqlfw-pairs", "xqlfw-check-leakage", "xqlfw-exclusion-list",
        # QMUL-SurvFace native low-resolution benchmark (test-only)
        "survface-inspect", "survface-pairs", "survface-train-split",
        "import-calibration",
    ])
    ap.add_argument("rest", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    delegated = {
        "capacity": ("research.lfw_prepare", ["inventory"]),
        "features-dev": ("research.features", ["features", "--split", "dev"]),
        "features-test": ("research.features", ["features", "--split", "test"]),
        "scores-dev": ("research.features", ["scores", "--split", "dev"]),
        "scores-test": ("research.features", ["scores", "--split", "test"]),
    }
    if args.command in delegated:
        mod, base = delegated[args.command]
        rest = list(args.rest)
        # Forward --out-dir so a benchmark in its own directory (e.g. XQLFW)
        # works with the unchanged feature/score stages. Both tools share the
        # same default, so this is a no-op for the main experiment.
        if args.command != "capacity" and not any(
                r == "--out-dir" or r.startswith("--out-dir=") for r in rest):
            rest = ["--out-dir", str(args.out_dir), *rest]
        return _delegate(mod, base + rest) and 0

    handlers = {
        "split": cmd_split,
        "pairs": cmd_pairs,
        "xqlfw-pairs": cmd_xqlfw_pairs,
        "xqlfw-check-leakage": cmd_xqlfw_check_leakage,
        "xqlfw-exclusion-list": cmd_xqlfw_exclusion_list,
        "survface-inspect": cmd_survface_inspect,
        "survface-pairs": cmd_survface_pairs,
        "survface-train-split": cmd_survface_train_split,
        "import-calibration": cmd_import_calibration,
        "calibrate-global": cmd_calibrate_global,
        "calibrate-quality": cmd_calibrate_quality,
        "calibrate-oracle": cmd_calibrate_oracle,
        "lock": cmd_lock,
        "evaluate-test": cmd_evaluate_test,
        "bootstrap": cmd_bootstrap,
        "discriminability": cmd_discriminability,
        "validate": cmd_validate,
    }
    result = handlers[args.command](args)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
