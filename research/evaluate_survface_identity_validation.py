"""Evaluate the frozen candidate on a newly selected identity cohort.

Thresholds and the pass criterion are read from protocol_lock.json. This
script never fits the adapter or selects a threshold from validation scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from research.metric_adapter import MetricAdapter, MetricPreprocessor, load_metric_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "research/outputs/survface_identity_validation_v1"
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261028
FMR_LIMIT = 0.01
TARGET_FMR = 0.005


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest_identities(values: set[str]) -> str:
    h = hashlib.sha256()
    for value in sorted(values):
        h.update(value.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def load_adapter(path: Path) -> MetricAdapter:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["preprocessor"] = MetricPreprocessor(**data["preprocessor"])
    for key in ("model_type", "output", "uses_condition_label", "feature_family"):
        data.pop(key, None)
    return MetricAdapter(**data)


def bootstrap(
    rows: list[Any],
    accepted: dict[str, np.ndarray],
    *,
    n_replicates: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    identities = sorted({r.ref_identity for r in rows} | {r.probe_identity for r in rows})
    index = {identity: i for i, identity in enumerate(identities)}
    ref = np.fromiter((index[r.ref_identity] for r in rows), dtype=np.int32)
    probe = np.fromiter((index[r.probe_identity] for r in rows), dtype=np.int32)
    genuine = np.fromiter((r.label == 1 for r in rows), dtype=bool)
    impostor_ok = np.fromiter((r.label == 0 and r.processed for r in rows), dtype=bool)
    gen_processed = np.fromiter((r.label == 1 and r.processed for r in rows), dtype=bool)

    point: dict[str, dict[str, float]] = {}
    for name, decisions in accepted.items():
        gen_n = int(genuine.sum())
        imp_n = int(impostor_ok.sum())
        gen_accepts = int((genuine & gen_processed & decisions).sum())
        false_accepts = int((impostor_ok & decisions).sum())
        point[name] = {
            "TAR": gen_accepts / gen_n if gen_n else float("nan"),
            "FMR": false_accepts / imp_n if imp_n else float("nan"),
            "genuine_accepts": gen_accepts,
            "genuine_attempts": gen_n,
            "false_accepts": false_accepts,
            "impostor_attempts": imp_n,
        }

    rng = np.random.default_rng(seed)
    metrics = ("TAR", "FMR")
    samples = {
        name: {metric: np.empty(n_replicates, dtype=np.float64) for metric in metrics}
        for name in accepted
    }
    deltas = np.empty(n_replicates, dtype=np.float64)
    valid = 0
    for _ in range(n_replicates):
        draws = rng.integers(0, len(identities), size=len(identities))
        weights = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        gen_w = weights[ref[genuine]]
        imp_w = weights[ref[impostor_ok]] * weights[probe[impostor_ok]]
        gen_den = float(gen_w.sum())
        imp_den = float(imp_w.sum())
        if gen_den == 0 or imp_den == 0:
            continue
        for name, decisions in accepted.items():
            gen_num = float((gen_w * decisions[genuine] * gen_processed[genuine]).sum())
            imp_num = float((imp_w * decisions[impostor_ok]).sum())
            samples[name]["TAR"][valid] = gen_num / gen_den
            samples[name]["FMR"][valid] = imp_num / imp_den
        deltas[valid] = samples["adapter"]["TAR"][valid] - samples["global"]["TAR"][valid]
        valid += 1
    if valid < n_replicates:
        samples = {name: {m: v[:valid] for m, v in ms.items()} for name, ms in samples.items()}
        deltas = deltas[:valid]
    if valid < int(0.99 * n_replicates):
        raise RuntimeError(f"Too few valid bootstrap replicates: {valid}/{n_replicates}")

    intervals: dict[str, dict[str, float]] = {}
    for name, by_metric in samples.items():
        intervals[name] = {}
        for metric, values in by_metric.items():
            lo, hi = np.quantile(values, [0.025, 0.975])
            intervals[name][metric + "_ci_low_95_two_sided"] = float(lo)
            intervals[name][metric + "_ci_high_95_two_sided"] = float(hi)
        intervals[name]["FMR_upper_95_one_sided"] = float(np.quantile(by_metric["FMR"], 0.95))
    delta_low, delta_high = np.quantile(deltas, [0.025, 0.975])
    return intervals, {
        "identity_count": len(identities),
        "valid_replicates": valid,
        "paired_TAR_delta_adapter_minus_global": (
            point["adapter"]["TAR"] - point["global"]["TAR"]
        ),
        "paired_TAR_delta_ci_low_95_two_sided": float(delta_low),
        "paired_TAR_delta_ci_high_95_two_sided": float(delta_high),
    }


def evaluate(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    lock_path = out_dir / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing pre-inference protocol lock: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("threshold_selection_used_new_validation_scores") is not False:
        raise RuntimeError("Protocol lock does not confirm score-blind threshold selection")
    if lock["predeclared_thresholds"]["development_fmr_target"] != TARGET_FMR:
        raise RuntimeError("Locked development target differs from the registered candidate")

    # Newer protocol locks carry hashes for every source partition used during
    # cohort selection. Verify them before reading predictions so a changed
    # source file cannot silently invalidate the disjointness record.
    locked_sources = lock.get("source_input_sha256_before_scoring", {})
    for relative_path, expected_hash in locked_sources.items():
        source_path = ROOT / relative_path
        if not source_path.is_file() or sha256(source_path) != expected_hash:
            raise RuntimeError(f"Locked source input changed or is missing: {source_path}")

    model_path = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
    backbone_path = ROOT / "models/buffalo_l/w600k_r50.onnx"
    for path, expected in (
        (model_path, lock["predeclared_thresholds"]["adapter_model_sha256"]),
        (ROOT / "research/outputs/survface_conservative_threshold_dev_v1/development_threshold_sweep.csv",
         lock["predeclared_thresholds"]["threshold_source_sha256"]),
    ):
        if sha256(path) != expected:
            raise RuntimeError(f"Frozen input changed since protocol lock: {path}")

    feature_manifest = json.loads((out_dir / "test_features_manifest.json").read_text(encoding="utf-8"))
    score_manifest = json.loads((out_dir / "test_scores_manifest.json").read_text(encoding="utf-8"))
    if feature_manifest["model_sha256"] != sha256(backbone_path):
        raise RuntimeError("Validation embeddings used a different backbone than the locked model")
    if feature_manifest.get("no_detect") is not True:
        raise RuntimeError("Validation preprocessing differs from the locked no-detect protocol")
    if score_manifest["score_rows"] != lock["pair_protocol"]["pair_report"]["pairs"]:
        raise RuntimeError("Validation score count does not match the locked pair count")

    validation_ids = {row["identity"] for row in read_csv(out_dir / "test_identities.csv")}
    fit_ids = {row["identity"] for row in read_csv(ROOT / "research/outputs/survface_calib/dev_identities.csv")}
    calibration_ids = {row["identity"] for row in read_csv(ROOT / "research/outputs/survface_calib/test_identities.csv")}
    official_test_ids: set[str] = set()
    pair_file_rows = read_csv(out_dir / "test_pairs.csv")
    for row in read_csv(ROOT / "research/outputs/survface_experiment/test_pairs.csv"):
        official_test_ids.update((row["reference_identity"], row["probe_identity"]))
    for name, used in (("fit", fit_ids), ("threshold calibration", calibration_ids),
                       ("official benchmark test", official_test_ids)):
        overlap = validation_ids & used
        if overlap:
            raise RuntimeError(f"Validation identity overlap with {name}: {len(overlap)}")
    if digest_identities(validation_ids) != lock["identity_hashes"]["new_validation"]:
        raise RuntimeError("Validation identity list changed since the protocol was locked")
    if any(row["reference_identity"] not in validation_ids
           or row["probe_identity"] not in validation_ids for row in pair_file_rows):
        raise RuntimeError("A validation pair contains an identity outside the locked cohort")

    rows = load_metric_rows(out_dir, "test", split_override="test")
    if len(rows) != lock["pair_protocol"]["pair_report"]["pairs"]:
        raise RuntimeError("Metric rows do not match the locked validation pair count")
    if {row.pair_id for row in rows} != {row["pair_id"] for row in pair_file_rows}:
        raise RuntimeError("Score rows do not match the locked validation pair IDs")
    adapter = load_adapter(model_path)
    probabilities = adapter.predict_proba(rows)
    thresholds = lock["predeclared_thresholds"]
    global_tau = float(thresholds["global_cosine"])
    adapter_tau = float(thresholds["quality_aware_metric_adapter"])
    processed = np.fromiter((r.processed for r in rows), dtype=bool)
    global_scores = np.fromiter((r.score for r in rows), dtype=np.float64)
    accepted = {
        "global": (global_scores >= global_tau) & processed,
        "adapter": (probabilities >= adapter_tau) & processed,
    }
    uncertainty = lock.get("predeclared_uncertainty_method", {})
    n_bootstrap = int(uncertainty.get("replicates", N_BOOTSTRAP))
    bootstrap_seed = int(uncertainty.get("seed", BOOTSTRAP_SEED))
    intervals, comparison = bootstrap(
        rows, accepted, n_replicates=n_bootstrap, seed=bootstrap_seed
    )

    output_rows: list[dict[str, Any]] = []
    for name, method, threshold in (
        ("global", "Global cosine", global_tau),
        ("adapter", "Quality-Aware Metric Adapter", adapter_tau),
    ):
        p = intervals[name]
        # Compute point counts from the frozen decisions without recalibration.
        genuine = np.asarray([r.label == 1 for r in rows], dtype=bool)
        impostor = np.asarray([r.label == 0 and r.processed for r in rows], dtype=bool)
        gen_ok = np.asarray([r.label == 1 and r.processed for r in rows], dtype=bool)
        decisions = accepted[name]
        counts = {
            "true_accepts": int((genuine & gen_ok & decisions).sum()),
            "genuine_attempts": int(genuine.sum()),
            "false_accepts": int((impostor & decisions).sum()),
            "impostor_attempts": int(impostor.sum()),
            "genuine_processing_failures": int((genuine & ~gen_ok).sum()),
            "impostor_processing_failures": int(sum(
                r.label == 0 and not r.processed for r in rows
            )),
        }
        tar = counts["true_accepts"] / counts["genuine_attempts"]
        fmr = counts["false_accepts"] / counts["impostor_attempts"]
        upper = p["FMR_upper_95_one_sided"]
        output_rows.append({
            "method": method,
            "threshold_source": "frozen development FMR target 0.50%",
            "threshold": threshold,
            **counts,
            "TAR": tar,
            "FMR": fmr,
            "TAR_ci_low_95_two_sided": p["TAR_ci_low_95_two_sided"],
            "TAR_ci_high_95_two_sided": p["TAR_ci_high_95_two_sided"],
            "FMR_ci_low_95_two_sided": p["FMR_ci_low_95_two_sided"],
            "FMR_ci_high_95_two_sided": p["FMR_ci_high_95_two_sided"],
            "FMR_upper_95_one_sided": upper,
            "passes_predeclared_FMR_criterion": fmr <= FMR_LIMIT and upper <= FMR_LIMIT,
        })

    metrics_path = out_dir / "validation_metrics.csv"
    comparison_path = out_dir / "validation_comparison.json"
    manifest_path = out_dir / "validation_evaluation_manifest.json"
    for path in (metrics_path, comparison_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing validation result: {path}")
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    comparison = {
        **comparison,
        "adapter_minus_global_TAR_ci_excludes_zero": (
            comparison["paired_TAR_delta_ci_low_95_two_sided"] > 0
            or comparison["paired_TAR_delta_ci_high_95_two_sided"] < 0
        ),
        "interpretation": "paired identity-cluster interval for TAR difference at the frozen 0.50% development operating point",
    }
    comparison_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    inputs = [
        lock_path,
        out_dir / "test_identities.csv",
        out_dir / "test_pairs.csv",
        out_dir / "test_scores.csv",
        out_dir / "test_image_features.csv",
        out_dir / "test_features_manifest.json",
        out_dir / "test_scores_manifest.json",
        model_path,
        backbone_path,
    ]
    manifest = {
        "experiment_id": lock.get("experiment_id", "survface_identity_validation_v1"),
        "status": "completed with frozen predeclared thresholds and criterion",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "test_data_role": "new identity-disjoint validation cohort from unused SurvFace training identities",
        "threshold_selection_on_validation": False,
        "model_refit": False,
        "threshold_refit": False,
        "primary_criterion": lock["predeclared_primary_criterion"],
        "fmr_limit": FMR_LIMIT,
        "development_fmr_target": TARGET_FMR,
        "identity_overlap_counts": lock["overlap_counts"],
        "pair_counts": lock["pair_protocol"]["pair_report"],
        "bootstrap": {
            "identity_count": comparison["identity_count"],
            "valid_replicates": comparison["valid_replicates"],
            "replicates": n_bootstrap,
            "seed": bootstrap_seed,
            "FMR_upper_bound": "one-sided 95th percentile of identity-cluster bootstrap",
        },
        "results": output_rows,
        "paired_comparison": comparison,
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "outputs": [metrics_path.name, comparison_path.name, manifest_path.name],
        "limitation": (
            "Identity-disjoint and score-blind validation within the SurvFace training source; "
            "not an external camera/site cohort. Treat as an internal validation result."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = evaluate(args.out_dir)
    print(json.dumps({
        "status": result["status"],
        "results": result["results"],
        "paired_comparison": result["paired_comparison"],
        "limitation": result["limitation"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
