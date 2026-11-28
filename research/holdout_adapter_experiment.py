"""Run the adapter with identity-disjoint fitting and threshold calibration.

The fit split and threshold-calibration split must come from disjoint identity
sets. All methods are calibrated from the same held-out SurvFace-training
partition before any benchmark test scores are evaluated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research import (
    calibration,
    discriminability,
    evaluate,
    fair_selective_comparison,
    metric_adapter,
    paired_delta,
)
from research.calibration import (
    Trial,
    assert_no_test_data,
    calibrate_global,
    calibrate_oracle,
    calibrate_quality_conditioned,
    fit_quality_bins,
)
from research.discriminability import matched_fmr_comparison, roc_auc, split_scores
from research.evaluate import (
    DECISION_FIELDS,
    METRIC_FIELDS,
    build_strategies,
    evaluate_all,
    load_trials,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_TARGETS = ("main_experiment", "xqlfw_experiment", "survface_experiment")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _ids_from_trials(rows: Sequence[Trial]) -> set[str]:
    return {identity for row in rows
            for identity in (row.ref_identity, row.probe_identity) if identity}


def _ids_from_metric_rows(rows: Sequence[metric_adapter.MetricRow]) -> set[str]:
    return metric_adapter._row_identities(rows)


def _identity_hash(identities: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(identities)).encode("utf-8")).hexdigest()


def _diagnostics(
        outputs: Path,
        target_dirs: Sequence[str],
        adapter_decisions: Path,
        out_csv: Path,
        fmr_target: float) -> list[dict[str, Any]]:
    by_target: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    with adapter_decisions.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("method") != "metric_adapter":
                continue
            key = (row["pair_id"], row.get("condition", ""))
            by_target.setdefault(row["target_dataset"], {})[key] = row

    result: list[dict[str, Any]] = []
    for target in target_dirs:
        cosine_trials = load_trials(outputs / target / "test_scores.csv", "test")
        adapter_map = by_target.get(target, {})
        adapter_trials: list[Trial] = []
        for row in cosine_trials:
            rec = adapter_map.get((row.pair_id, row.condition))
            if rec is None:
                raise RuntimeError(f"adapter decision missing for {(target, row.pair_id, row.condition)}")
            try:
                probability = float(rec["probability_same"])
            except (TypeError, ValueError):
                probability = float("nan")
            processed = row.processed and math.isfinite(probability)
            adapter_trials.append(Trial(
                pair_id=row.pair_id, label=row.label,
                score=probability if processed else float("nan"),
                condition=row.condition, quality=row.quality,
                ref_identity=row.ref_identity, probe_identity=row.probe_identity,
                processed=processed, split="test"))

        cosine_scores = split_scores(cosine_trials)
        adapter_scores = split_scores(adapter_trials)
        cosine_match = next(r for r in matched_fmr_comparison(
            cosine_trials, {"cosine": lambda _: 0.0}, fmr_target)
            if r["condition"] == "POOLED")
        adapter_match = next(r for r in matched_fmr_comparison(
            adapter_trials, {"adapter": lambda _: 0.0}, fmr_target)
            if r["condition"] == "POOLED")
        result.append({
            "target_dataset": target,
            "cosine_AUC": roc_auc(cosine_scores.genuine, cosine_scores.impostor),
            "adapter_AUC": roc_auc(adapter_scores.genuine, adapter_scores.impostor),
            "delta_AUC": roc_auc(adapter_scores.genuine, adapter_scores.impostor)
                          - roc_auc(cosine_scores.genuine, cosine_scores.impostor),
            "fmr_target": fmr_target,
            "cosine_matched_FMR": cosine_match["achieved_FMR"],
            "cosine_TAR_at_matched_FMR": cosine_match["TAR_at_matched_FMR"],
            "adapter_matched_FMR": adapter_match["achieved_FMR"],
            "adapter_TAR_at_matched_FMR": adapter_match["TAR_at_matched_FMR"],
            "diagnostic_only": True,
            "note": "Uses held-out test impostor scores to place the operating point; not deployable.",
        })

    _write_csv(out_csv, result, [
        "target_dataset", "cosine_AUC", "adapter_AUC", "delta_AUC", "fmr_target",
        "cosine_matched_FMR", "cosine_TAR_at_matched_FMR", "adapter_matched_FMR",
        "adapter_TAR_at_matched_FMR", "diagnostic_only", "note",
    ])
    return result


def run(*, outputs: Path = OUTPUTS,
        train_dir: Path | None = None,
        calibration_dir: Path | None = None,
        calibration_split: str = "test",
        out_dir: Path | None = None,
        target_dirs: Sequence[str] = DEFAULT_TARGETS,
        alpha: float = 0.01,
        seed: int = 20260727,
        bootstrap_replicates: int = 2000,
        bootstrap_seed: int = 20260829) -> dict[str, Any]:
    train_dir = train_dir or outputs / "survface_calib"
    calibration_dir = calibration_dir or train_dir
    out_dir = out_dir or outputs / "survface_holdout_adapter_split_v1"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: fit and calibrate from separate identity sets only.
    fit_rows = metric_adapter.load_metric_rows(train_dir, "dev")
    calibration_rows = metric_adapter.load_metric_rows(
        calibration_dir, calibration_split, split_override="dev")
    fit_ids = _ids_from_metric_rows(fit_rows)
    calibration_ids = _ids_from_metric_rows(calibration_rows)
    overlap = fit_ids & calibration_ids
    if overlap:
        raise RuntimeError(f"fit/calibration identity leakage: {len(overlap)} shared IDs")
    if not fit_rows or not calibration_rows:
        raise RuntimeError("fit and calibration partitions must both contain rows")

    feature_profile = "survface_supported_12"
    feature_specs = metric_adapter.FEATURE_PROFILES[feature_profile]
    adapter = metric_adapter.fit_metric_adapter(
        fit_rows, seed=seed, feature_specs=feature_specs)
    adapter_calibration = metric_adapter.calibrate_metric_adapter(
        calibration_rows, adapter, alpha=alpha)

    calibration_scores = calibration_dir / f"{calibration_split}_scores.csv"
    calibration_trials = load_trials(calibration_scores, "dev")
    assert_no_test_data(calibration_trials, "holdout_adapter_experiment.baseline_calibration")
    global_cal = calibrate_global(calibration_trials, [alpha])
    quality_bins = fit_quality_bins(calibration_trials, n_bins=3, alpha=alpha)
    quality_cal = calibrate_quality_conditioned(calibration_trials, quality_bins, [alpha])
    oracle_cal = calibrate_oracle(calibration_trials, [alpha])

    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "metric_adapter_model.json").write_text(
        json.dumps(adapter.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _write_json(adapter_dir / "metric_adapter_thresholds.json", adapter_calibration)
    _write_json(out_dir / "global_thresholds.json", global_cal)
    _write_json(out_dir / "quality_bin_definition.json", quality_bins.as_dict())
    _write_json(out_dir / "quality_conditioned_thresholds.json", quality_cal)
    _write_json(out_dir / "oracle_thresholds.json", oracle_cal)

    # Record exact inputs and frozen calibration artefacts before reading test rows.
    lock_paths = [
        Path(__file__), Path(metric_adapter.__file__),
        Path(calibration.__file__), Path(evaluate.__file__),
        Path(discriminability.__file__), Path(fair_selective_comparison.__file__),
        Path(paired_delta.__file__),
        train_dir / "split_manifest.json", train_dir / "pair_protocol_manifest.json",
        train_dir / "dev_pairs.csv", train_dir / "dev_images.csv",
        train_dir / "dev_scores.csv", train_dir / "dev_image_features.csv",
        train_dir / "dev_embeddings.npy", train_dir / "dev_features_manifest.json",
        train_dir / "dev_scores_manifest.json",
        calibration_dir / "split_manifest.json",
        calibration_dir / "pair_protocol_manifest.json",
        calibration_dir / f"{calibration_split}_pairs.csv",
        calibration_dir / f"{calibration_split}_images.csv",
        calibration_scores,
        calibration_dir / f"{calibration_split}_image_features.csv",
        calibration_dir / f"{calibration_split}_embeddings.npy",
        calibration_dir / f"{calibration_split}_features_manifest.json",
        calibration_dir / f"{calibration_split}_scores_manifest.json",
        REPO_ROOT / "models/buffalo_l/w600k_r50.onnx",
        adapter_dir / "metric_adapter_model.json",
        adapter_dir / "metric_adapter_thresholds.json",
        out_dir / "global_thresholds.json",
        out_dir / "quality_bin_definition.json",
        out_dir / "quality_conditioned_thresholds.json",
        out_dir / "oracle_thresholds.json",
    ]
    target_inputs: dict[str, dict[str, str]] = {}
    for target in target_dirs:
        for name in ("test_scores.csv", "test_pairs.csv", "test_images.csv",
                     "test_image_features.csv", "test_embeddings.npy"):
            candidate = outputs / target / name
            if candidate.is_file():
                lock_paths.append(candidate)
                target_inputs.setdefault(target, {})[name] = str(candidate)

    pretest_lock = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproducibility snapshot created after all calibration thresholds were frozen and before benchmark test rows were loaded by this runner.",
        "test_data_prior_exposure": "The benchmark results were examined in earlier preliminary runs; this snapshot does not restore blind-test status and the new results are retrospective.",
        "fit_split": {"directory": str(train_dir), "split": "dev",
                      "identities": len(fit_ids), "identity_sha256": _identity_hash(fit_ids),
                      "pair_rows": len(fit_rows)},
        "threshold_calibration_split": {
            "directory": str(calibration_dir), "source_split": calibration_split,
            "role": "development threshold calibration only; not reported as a test result",
            "identities": len(calibration_ids),
            "identity_sha256": _identity_hash(calibration_ids),
            "pair_rows": len(calibration_rows),
            "identity_overlap_with_fit": len(overlap),
        },
        "alpha": alpha,
        "adapter_hyperparameters": {
            "learning_rate": 0.05,
            "l2": 1e-3,
            "max_iter": 1600,
            "seed": seed,
        },
        "threshold_policy": "maximize development TAR subject to development FMR <= alpha; tie rule inherited from research.calibration.select_threshold",
        "quality_baseline_bins_requested": 3,
        "feature_profile": feature_profile,
        "target_inputs": target_inputs,
        "sha256": {str(p): _sha256(p) for p in lock_paths},
    }
    _write_json(out_dir / "pretest_input_lock.json", pretest_lock)

    # Stage 2: thresholds are now frozen. Read benchmark test scores and evaluate.
    targets = {target: metric_adapter.load_metric_rows(outputs / target, "test")
               for target in target_dirs}
    calibration_source = f"{train_dir.name}/{calibration_split}_identity_holdout"
    adapter_metrics, adapter_decisions = metric_adapter.evaluate_targets(
        adapter, adapter_calibration, targets,
        calibration_source=calibration_source, alpha=alpha, beta=0.05)
    sweep = metric_adapter.evaluate_coverage_sweep(
        adapter, adapter_calibration, calibration_rows, targets,
        calibration_source=calibration_source, alpha=alpha,
        coverage_levels=(0.2, 0.4, 0.6, 0.8, 1.0))
    metric_adapter._write_csv(adapter_dir / "metric_adapter_metrics.csv",
                              adapter_metrics, metric_adapter.METRIC_FIELDS)
    metric_adapter._write_csv(adapter_dir / "metric_adapter_decisions.csv",
                              adapter_decisions, metric_adapter.DECISION_FIELDS)
    metric_adapter._write_csv(adapter_dir / "coverage_sweep_metrics.csv",
                              sweep, metric_adapter.SWEEP_FIELDS)
    adapter_manifest = {
        "code_version": metric_adapter.CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "adapter fit on dev identities; probability threshold selected on a disjoint SurvFace-training identity holdout",
        "train_dir": str(train_dir),
        "fit_split": "dev",
        "fit_pair_rows": len(fit_rows),
        "fit_identity_count": len(fit_ids),
        "fit_identity_sha256": _identity_hash(fit_ids),
        "calibration_dir": str(calibration_dir),
        "calibration_split": calibration_split,
        "calibration_role": "development threshold calibration only",
        "calibration_pair_rows": len(calibration_rows),
        "calibration_identity_count": len(calibration_ids),
        "calibration_identity_sha256": _identity_hash(calibration_ids),
        "fit_calibration_identity_overlap": len(overlap),
        "feature_profile": feature_profile,
        "feature_names": [name for name, _ in feature_specs],
        "excluded_features": sorted(
            set(name for name, _ in metric_adapter.PAIR_FEATURE_SPECS)
            - set(name for name, _ in feature_specs)),
        "test_data_prior_exposure": pretest_lock["test_data_prior_exposure"],
        "outputs": ["metric_adapter_model.json", "metric_adapter_thresholds.json",
                    "metric_adapter_metrics.csv", "metric_adapter_decisions.csv",
                    "coverage_sweep_metrics.csv", "metric_adapter_manifest.json"],
    }
    _write_json(adapter_dir / "metric_adapter_manifest.json", adapter_manifest)
    metric_adapter._render_html(adapter_dir / "metric_adapter_report.html",
                                adapter_metrics, [], sweep)

    strategies = build_strategies(str(alpha), global_cal, quality_cal,
                                  quality_bins, oracle_cal)
    baseline_root = out_dir / "baselines"
    baseline_dirs: dict[str, str] = {}
    for target in target_dirs:
        test_trials = load_trials(outputs / target / "test_scores.csv", "test")
        metrics, decisions = evaluate_all(test_trials, {str(alpha): strategies}, quality_bins)
        baseline_dir = baseline_root / target
        baseline_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(baseline_dir / "test_metrics.csv", metrics, METRIC_FIELDS)
        _write_csv(baseline_dir / "test_decisions.csv", decisions, DECISION_FIELDS)
        baseline_dirs[target] = baseline_dir.resolve().relative_to(
            outputs.resolve()).as_posix()

    fair_dir = out_dir / "fair_comparison"
    fair_manifest = fair_selective_comparison.run(
        fair_dir, outputs=outputs,
        metric_decisions=adapter_dir / "metric_adapter_decisions.csv",
        target_dirs=target_dirs, baseline_dirs=baseline_dirs,
        coverage_levels=(0.2, 0.4, 0.6, 0.8, 1.0), alpha=alpha)
    paired_dir = out_dir / "paired_delta"
    paired_manifest = paired_delta.run(
        paired_dir, outputs=outputs,
        adapter_csv=adapter_dir / "metric_adapter_decisions.csv",
        pairings=baseline_dirs,
        calibration_source=calibration_source,
        n_replicates=bootstrap_replicates, seed=bootstrap_seed, ci_level=0.95)

    diagnostic_csv = out_dir / "adapter_score_diagnostics.csv"
    diagnostics = _diagnostics(outputs, target_dirs,
                               adapter_dir / "metric_adapter_decisions.csv",
                               diagnostic_csv, alpha)
    _write_json(out_dir / "adapter_score_diagnostics_manifest.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "matched_fmr_status": "DIAGNOSTIC ONLY; uses held-out benchmark test impostor scores; not deployable",
        "target_data_prior_exposure": pretest_lock["test_data_prior_exposure"],
        "outputs": [diagnostic_csv.name],
    })

    # Verify none of the captured inputs changed during the run.
    changed_inputs = [path for path, digest in pretest_lock["sha256"].items()
                      if _sha256(Path(path)) != digest]
    if changed_inputs:
        raise RuntimeError(f"input changed during evaluation: {changed_inputs}")

    manifest = {
        "code_version": "holdout_adapter_experiment.py/1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed retrospective evaluation; external test data were inspected in earlier preliminary runs",
        "fit_split": pretest_lock["fit_split"],
        "threshold_calibration_split": pretest_lock["threshold_calibration_split"],
        "feature_profile": feature_profile,
        "thresholds_frozen_before_test_evaluation": True,
        "input_hashes_verified_unchanged": True,
        "test_data_prior_exposure": pretest_lock["test_data_prior_exposure"],
        "fair_comparison": fair_manifest,
        "paired_bootstrap": paired_manifest,
        "adapter_score_diagnostics": diagnostics,
        "outputs": [
            "pretest_input_lock.json", "adapter/metric_adapter_model.json",
            "adapter/metric_adapter_thresholds.json", "adapter/metric_adapter_metrics.csv",
            "baselines/", "fair_comparison/fair_selective_comparison.csv",
            "paired_delta/paired_delta.csv", "adapter_score_diagnostics.csv",
        ],
    }
    _write_json(out_dir / "experiment_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--train-dir", type=Path, default=OUTPUTS / "survface_calib")
    parser.add_argument("--calibration-dir", type=Path, default=OUTPUTS / "survface_calib")
    parser.add_argument("--calibration-split", choices=("dev", "test"), default="test")
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUTS / "survface_holdout_adapter_split_v1")
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260829)
    args = parser.parse_args()
    result = run(
        outputs=args.outputs, train_dir=args.train_dir,
        calibration_dir=args.calibration_dir,
        calibration_split=args.calibration_split, out_dir=args.out_dir,
        target_dirs=[x.strip() for x in args.targets.split(",") if x.strip()],
        alpha=args.alpha, seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
