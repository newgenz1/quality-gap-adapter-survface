"""Score the locked never-scored SurvFace cohort exactly as `protocol_lock.json` specifies.

Run once, after `prepare_mdpi_r1_fresh_idtest_cohort.py` and feature extraction:

    python -m research.features features --split test --out-dir <OUT> --clean-only --no-detect
    python -m research.features scores   --split test --out-dir <OUT> --clean-only --no-detect
    python -m research.qmagface_extract_embeddings --images-csv <OUT>/test_images.csv --out-dir <OUT>/test_magface
    python -m research.evaluate_mdpi_r1_fresh_idtest_cohort

Every locked input hash is re-checked before any score is computed. Thresholds,
models, and the success rule come only from the lock; nothing is fitted here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import analyze_qmagface_survface_comparison as prior  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.evaluate_survface_identity_validation import load_adapter as load_13d  # noqa: E402

OUT = ROOT / "research/outputs/mdpi_r1_fresh_idtest_cohort_v1"
MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
GAP_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
MODEL_13D = ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1/13D_no_blur_interactions_model.json"
TARGETS = (0.01, 0.005)
SYSTEMS = (
    "buffalo_l_global_cosine",
    "buffalo_l_pair_mean_adapter",
    "buffalo_l_13d_no_blur_interactions",
    "buffalo_l_quality_gap_adapter",
    "magface50_cosine",
    "qmagface50",
)
PRIMARY = ("buffalo_l_pair_mean_adapter", "buffalo_l_quality_gap_adapter")
COMPARISONS = [
    PRIMARY,
    ("buffalo_l_13d_no_blur_interactions", "buffalo_l_quality_gap_adapter"),
    ("buffalo_l_global_cosine", "buffalo_l_quality_gap_adapter"),
    ("qmagface50", "buffalo_l_quality_gap_adapter"),
    ("magface50_cosine", "qmagface50"),
]
CAMERA = re.compile(r"_cam(\d+)_\d+\.\w+$")
OUTPUTS = ("head_to_head_metrics.csv", "paired_comparisons.csv", "pair_predictions.csv",
           "camera_strata.csv", "quality_summary.csv", "success_evaluation.json", "REPORT.md")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_lock(lock: dict[str, Any]) -> None:
    for relative, expected in lock["input_sha256"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Locked input changed or missing: {relative}")
    if sha256(OUT / "test_pairs.csv") != lock["pair_protocol"]["pair_file_sha256"]:
        raise RuntimeError("Pair list changed after the protocol lock")
    if sha256(OUT / "frozen_thresholds.csv") != lock["threshold_protocol"]["frozen_threshold_file_sha256"]:
        raise RuntimeError("Frozen threshold table changed after the protocol lock")
    systems = lock["frozen_systems"]
    for path, key, field in ((MEAN_MODEL, "buffalo_l_pair_mean_adapter_12d", "model_sha256"),
                             (GAP_MODEL, "buffalo_l_quality_gap_adapter_15d", "model_sha256"),
                             (MODEL_13D, "buffalo_l_13d_no_blur_interactions", "model_sha256")):
        if sha256(path) != systems[key][field]:
            raise RuntimeError(f"Model file does not match the lock: {path}")


def quality_rows(rows: list[Any], labels: np.ndarray, cohort: str) -> list[dict[str, Any]]:
    out = []
    for feature in ("pair_blur_abs_gap", "pair_brightness_abs_gap", "pair_contrast_abs_gap",
                    "pair_blur_mean", "pair_brightness_mean", "pair_contrast_mean"):
        for label, name in ((1, "genuine"), (0, "impostor")):
            values = [r.features.get(feature, float("nan")) for r, y in zip(rows, labels) if y == label]
            values = [v for v in values if np.isfinite(v)]
            out.append({"cohort": cohort, "class": name, "feature": feature, "n": len(values),
                        "median": statistics.median(values) if values else ""})
    return out


def evaluate() -> dict[str, Any]:
    lock_path = OUT / "protocol_lock.json"
    lock = read_json(lock_path)
    existing = [name for name in OUTPUTS if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f"Evaluation outputs already exist (run once only): {existing}")
    check_lock(lock)
    lock_sha_at_start = sha256(lock_path)

    score_manifest = read_json(OUT / "test_scores_manifest.json")
    mag_manifest = read_json(OUT / "test_magface" / "extract_manifest.json")
    pairs, mag_cosine, qmag = prior.magface_pair_scores(
        OUT / "test_pairs.csv", OUT / "test_magface" / "magface_image_features.csv",
        OUT / "test_magface" / "magface_embeddings.npy")
    expected = lock["pair_protocol"]
    if len(pairs) != expected["genuine_pairs"] + expected["impostor_pairs"]:
        raise RuntimeError("Pair count differs from the lock")
    if score_manifest.get("processed") != len(pairs) or score_manifest.get("failed") != 0:
        raise RuntimeError(f"Buffalo-L processing failures: {score_manifest}")
    if mag_manifest.get("image_hashes_verified") is not True:
        raise RuntimeError("MagFace image hashes were not verified")
    if mag_manifest.get("source_image_manifest_sha256") != sha256(OUT / "test_images.csv"):
        raise RuntimeError("MagFace embeddings come from a different image manifest")
    if mag_manifest.get("checkpoint_sha256") != lock["frozen_systems"]["magface50_cosine"]["checkpoint_sha256"]:
        raise RuntimeError("MagFace checkpoint differs from the lock")

    original = mean_base.prepare_rows(OUT, "test", mode="original", split_override="test")
    pair_mean = mean_base.prepare_rows(OUT, "test", mode="pair_mean", split_override="test")
    gap = gap_base.prepare_gap_rows(OUT, "test", split_override="test")
    pair_ids = [row["pair_id"] for row in pairs]
    for name, rows in (("original", original), ("pair_mean", pair_mean), ("gap", gap)):
        if [r.pair_id for r in rows] != pair_ids:
            raise RuntimeError(f"{name} rows use a different pair order")
        if not all(r.processed for r in rows):
            raise RuntimeError(f"{name} rows contain processing failures")

    scores = {
        "buffalo_l_global_cosine": np.asarray([r.score for r in original], dtype=np.float64),
        "buffalo_l_pair_mean_adapter": np.asarray(mean_base.load_adapter(MEAN_MODEL).predict_proba(pair_mean)),
        "buffalo_l_13d_no_blur_interactions": np.asarray(load_13d(MODEL_13D).predict_proba(gap)),
        "buffalo_l_quality_gap_adapter": np.asarray(mean_base.load_adapter(GAP_MODEL).predict_proba(gap)),
        "magface50_cosine": np.asarray(mag_cosine, dtype=np.float64),
        "qmagface50": np.asarray(qmag, dtype=np.float64),
    }
    labels = np.fromiter((int(r["label"]) for r in pairs), dtype=np.int8)
    thresholds = {(r["system"], float(r["target_development_FMR"])): float(r["score_threshold"])
                  for r in prior.read_csv(OUT / "frozen_thresholds.csv")}
    if len(thresholds) != len(SYSTEMS) * len(TARGETS):
        raise RuntimeError("Frozen threshold table is incomplete")
    bootstrap_seed = lock["statistics"]["bootstrap_seed"]
    replicates = lock["statistics"]["bootstrap_replicates"]

    same_cam = np.asarray([
        CAMERA.search(r["reference_path"]).group(1) == CAMERA.search(r["probe_path"]).group(1)
        for r in pairs])
    metrics, comparisons, strata = [], [], []
    accepted_by_target: dict[float, dict[str, np.ndarray]] = {}
    for target in TARGETS:
        accepted = {s: scores[s] >= thresholds[(s, target)] for s in SYSTEMS}
        accepted_by_target[target] = accepted
        intervals, deltas = prior.cluster_bootstrap(pairs, accepted, COMPARISONS,
                                                    n_bootstrap=replicates, seed=bootstrap_seed)
        for s in SYSTEMS:
            point = prior.point_metrics(labels, scores[s], accepted[s])
            metrics.append({"system": s, "development_FMR_target": target,
                            "frozen_threshold": thresholds[(s, target)], **point, **intervals[s]})
        for left, right in COMPARISONS:
            comparisons.append({"development_FMR_target": target, "contrast": f"{right} minus {left}",
                                "primary": bool(target == 0.01 and (left, right) == PRIMARY),
                                **deltas[(left, right)]})
        for s in ("buffalo_l_pair_mean_adapter", "buffalo_l_13d_no_blur_interactions",
                  "buffalo_l_quality_gap_adapter"):
            for stratum, mask in (("same_camera_token", same_cam), ("cross_camera_token", ~same_cam)):
                g, i = mask & (labels == 1), mask & (labels == 0)
                strata.append({
                    "development_FMR_target": target, "system": s, "stratum": stratum,
                    "genuine_pairs": int(g.sum()), "genuine_accepts": int(accepted[s][g].sum()),
                    "TAR": float(accepted[s][g].mean()) if g.any() else "",
                    "impostor_pairs": int(i.sum()), "false_matches": int(accepted[s][i].sum()),
                    "FMR": float(accepted[s][i].mean()) if i.any() else "",
                })

    def metric(system: str, target: float) -> dict[str, Any]:
        return next(m for m in metrics if m["system"] == system and m["development_FMR_target"] == target)

    def contrast(left: str, right: str, target: float) -> dict[str, Any]:
        return next(c for c in comparisons if c["development_FMR_target"] == target
                    and c["contrast"] == f"{right} minus {left}")

    primary = contrast(*PRIMARY, 0.01)
    gap_1 = metric("buffalo_l_quality_gap_adapter", 0.01)
    criteria = [
        {"criterion": lock["success_criteria_all_required"][0],
         "value": primary["delta_TAR_ci_low_95"], "met": primary["delta_TAR_ci_low_95"] > 0},
        {"criterion": lock["success_criteria_all_required"][1],
         "value": gap_1["FMR"], "met": gap_1["FMR"] <= 0.01},
        {"criterion": lock["success_criteria_all_required"][2],
         "value": gap_1["FMR_upper_95_one_sided"], "met": gap_1["FMR_upper_95_one_sided"] <= 0.01},
    ]
    success = {
        "primary_hypothesis": lock["primary_hypothesis"],
        "criteria": criteria,
        "all_success_criteria_met": all(c["met"] for c in criteria),
        "primary_contrast": primary,
        "auc_difference_gap_minus_pair_mean": float(
            metric("buffalo_l_quality_gap_adapter", 0.01)["AUC"]
            - metric("buffalo_l_pair_mean_adapter", 0.01)["AUC"]),
    }

    predictions = []
    for index, row in enumerate(pairs):
        out_row: dict[str, Any] = {"pair_id": row["pair_id"], "reference_identity": row["reference_identity"],
                                   "probe_identity": row["probe_identity"], "label": row["label"],
                                   "same_camera_token": int(same_cam[index])}
        for s in SYSTEMS:
            out_row[f"{s}_score"] = float(scores[s][index])
            for target, suffix in ((0.01, "1pct"), (0.005, "0_5pct")):
                out_row[f"{s}_accept_{suffix}"] = int(accepted_by_target[target][s][index])
        predictions.append(out_row)

    quality = quality_rows(gap, labels, "fresh_idtest_cohort")
    holdout = ROOT / "research/outputs/qmagface_survface_comparison_v2"
    holdout_rows = gap_base.prepare_gap_rows(holdout, "test", split_override="test")
    holdout_labels = np.asarray([r.label for r in holdout_rows], dtype=np.int8)
    quality += quality_rows(holdout_rows, holdout_labels, "519_identity_holdout_reference")

    prior.write_csv(OUT / "head_to_head_metrics.csv", metrics)
    prior.write_csv(OUT / "paired_comparisons.csv", comparisons)
    prior.write_csv(OUT / "pair_predictions.csv", predictions)
    prior.write_csv(OUT / "camera_strata.csv", strata)
    prior.write_csv(OUT / "quality_summary.csv", quality)
    write_json(OUT / "success_evaluation.json", success)

    lines = [
        "# Fresh never-scored SurvFace cohort — locked evaluation",
        "",
        f"Cohort: {len({r['reference_identity'] for r in pairs} | {r['probe_identity'] for r in pairs})} identities, "
        f"{int((labels == 1).sum())} genuine and {int((labels == 0).sum())} impostor pairs. "
        "Models, thresholds, success rule, and analysis plan were fixed in `protocol_lock.json` before scoring.",
        "",
        f"**All pre-specified success criteria met: {success['all_success_criteria_met']}**",
        "",
    ]
    for c in criteria:
        lines.append(f"- {'MET' if c['met'] else 'NOT MET'}: {c['criterion']} (value {c['value']:.4%})")
    lines += ["", "## Systems", ""]
    for target in TARGETS:
        for m in [m for m in metrics if m["development_FMR_target"] == target]:
            lines.append(
                f"- {target:.2%} target, {m['system']}: TAR {m['TAR']:.2%} ({m['genuine_accepts']}/{m['genuine_pairs']}), "
                f"FMR {m['FMR']:.3%} ({m['false_matches']}/{m['impostor_pairs']}), "
                f"one-sided 95% upper FMR {m['FMR_upper_95_one_sided']:.3%}, AUC {m['AUC']:.4f}")
        for c in [c for c in comparisons if c["development_FMR_target"] == target]:
            lines.append(
                f"- {target:.2%} target, {c['contrast']}: ΔTAR {c['delta_TAR'] * 100:+.2f} pp "
                f"(95% CI [{c['delta_TAR_ci_low_95'] * 100:+.2f}, {c['delta_TAR_ci_high_95'] * 100:+.2f}])")
        lines.append("")
    lines.append("This cohort is drawn from the same QMUL-SurvFace source; it is not external-site validation.")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if sha256(lock_path) != lock_sha_at_start:
        raise RuntimeError("Protocol lock changed during evaluation")
    check_lock(lock)
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_created_utc": lock["created_utc"],
        "protocol_lock_sha256_at_evaluation": lock_sha_at_start,
        "locked_inputs_unchanged": True,
        "magface_device": mag_manifest.get("device"),
        "magface_torch_version": mag_manifest.get("torch_version"),
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in [
            OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
            OUT / "test_scores_manifest.json", OUT / "test_magface" / "extract_manifest.json",
            OUT / "test_magface" / "magface_embeddings.npy", Path(__file__)]},
        "outputs_sha256": {name: sha256(OUT / name) for name in OUTPUTS},
    }
    write_json(OUT / "results_manifest.json", manifest)
    return {"success": success, "manifest": manifest}


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result["success"], indent=2, ensure_ascii=False))
