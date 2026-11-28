"""Tests for proposed-method CI and quality-feature ablation reports."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.constrained_selective_ci import load_decisions, run as run_ci  # noqa: E402
from research.method_strengthening_report import run as run_strengthening  # noqa: E402
from research.quality_feature_ablation import run as run_ablation  # noqa: E402


SCORE_FIELDS = [
    "pair_id", "split", "condition", "label", "reference_identity",
    "probe_identity", "reference_feature_id", "probe_feature_id",
    "similarity_score", "processing_success", "probe_blur_score",
    "probe_brightness", "probe_contrast", "probe_face_area", "probe_det_score",
]

IMAGE_FIELDS = [
    "feature_id", "split", "image_path", "identity", "role", "condition",
    "processing_success", "face_area", "blur_score", "brightness",
    "contrast", "det_score", "embedding_index", "embedding_store",
]


def _write_scores_for_ci(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(8):
        label = 1 if i < 4 else 0
        rows.append({
            "pair_id": f"p{i}", "split": "test", "condition": "clean",
            "label": label, "reference_identity": f"id{i if label else i}",
            "probe_identity": f"id{i if label else i + 100}",
            "reference_feature_id": f"r{i}", "probe_feature_id": f"q{i}",
            "similarity_score": 0.9 if label else 0.1,
            "processing_success": 1, "probe_blur_score": 100,
            "probe_brightness": 100, "probe_contrast": 40,
            "probe_face_area": 9000, "probe_det_score": 0.8,
        })
    with (path / "test_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_decisions(path: Path) -> None:
    fields = [
        "target_dataset", "target_coverage", "pair_id", "condition", "label",
        "probability_same", "decision", "accept_threshold", "reject_threshold",
        "processing_success", "score",
    ]
    rows = []
    decisions = ["accept", "accept", "reject", "inconclusive",
                 "reject", "reject", "accept", "inconclusive"]
    for i, decision in enumerate(decisions):
        rows.append({
            "target_dataset": "target", "target_coverage": 0.5,
            "pair_id": f"p{i}", "condition": "clean",
            "label": 1 if i < 4 else 0, "probability_same": 0.8,
            "decision": decision, "accept_threshold": 0.7,
            "reject_threshold": 0.2, "processing_success": 1,
            "score": 0.8,
        })
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_selective_ci_joins_identities_and_writes_outputs(tmp_path):
    outputs = tmp_path / "outputs"
    _write_scores_for_ci(outputs / "target")
    decisions_csv = tmp_path / "decisions.csv"
    _write_decisions(decisions_csv)

    decisions = load_decisions(decisions_csv, outputs=outputs)
    assert decisions[0].ref_identity == "id0"

    manifest = run_ci(decisions_csv, outputs / "ci", outputs=outputs,
                      n_replicates=20, seed=1)
    assert manifest["status"].startswith("additive")
    assert (outputs / "ci" / "constrained_selective_ci.csv").is_file()
    assert (outputs / "ci" / "constrained_selective_ci.html").is_file()


def _write_experiment(path: Path, split: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    score_rows = []
    image_rows = []
    embeddings = []
    for i in range(30):
        label = 1 if i < 10 else 0
        ref = f"r{i}"
        probe = f"p{i}"
        ref_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        probe_vec = np.array([0.98, 0.02, 0.0], dtype=np.float32) if label else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for fid, identity, role, vec in (
            (ref, f"a{i}", "reference", ref_vec),
            (probe, f"a{i}" if label else f"b{i}", "probe", probe_vec),
        ):
            image_rows.append({
                "feature_id": fid, "split": split, "image_path": f"{fid}.jpg",
                "identity": identity, "role": role, "condition": "clean",
                "processing_success": 1, "face_area": 9000 if label else 3000,
                "blur_score": 100 if label else 20, "brightness": 100,
                "contrast": 40 if label else 25, "det_score": 0.8,
                "embedding_index": len(embeddings),
                "embedding_store": f"{split}_embeddings.npy",
            })
            embeddings.append(vec)
        score_rows.append({
            "pair_id": f"pair{i}", "split": split, "condition": "clean",
            "label": label, "reference_identity": f"a{i}",
            "probe_identity": f"a{i}" if label else f"b{i}",
            "reference_feature_id": ref, "probe_feature_id": probe,
            "similarity_score": 0.9 if label else 0.1,
            "processing_success": 1, "probe_blur_score": 100 if label else 20,
            "probe_brightness": 100, "probe_contrast": 40 if label else 25,
            "probe_face_area": 9000 if label else 3000, "probe_det_score": 0.8,
        })
    with (path / f"{split}_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(score_rows)
    with (path / f"{split}_image_features.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=IMAGE_FIELDS)
        writer.writeheader()
        writer.writerows(image_rows)
    np.save(path / f"{split}_embeddings.npy", np.vstack(embeddings))


def test_quality_feature_ablation_writes_supplementary_report(tmp_path):
    outputs = tmp_path / "outputs"
    train = outputs / "train"
    target = outputs / "target"
    _write_experiment(train, "dev")
    _write_experiment(target, "test")

    manifest = run_ablation(train, ["target"], outputs / "ablation",
                            outputs=outputs, coverage_levels=[0.4],
                            max_iter=5)
    assert manifest["status"].startswith("additive")
    assert (outputs / "ablation" / "quality_feature_ablation.csv").is_file()
    assert (outputs / "ablation" / "quality_feature_ablation.html").is_file()


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_method_strengthening_report_writes_md_and_html(tmp_path):
    outputs = tmp_path / "outputs"
    metric_fields = [
        "target_dataset", "condition", "target_coverage", "coverage",
        "observed_FMR", "observed_FNMR", "observed_TAR",
        "inconclusive_rate",
    ]
    for dirname in ("constrained_selective_survcalib",
                    "constrained_selective_survcalib_alpha005"):
        _write_csv(
            outputs / dirname / "constrained_selective_metrics.csv",
            metric_fields,
            [{
                "target_dataset": "survface_experiment", "condition": "POOLED",
                "target_coverage": 0.2, "coverage": 0.2,
                "observed_FMR": 0.005, "observed_FNMR": 0.1,
                "observed_TAR": 0.2, "inconclusive_rate": 0.8,
            }],
        )
    ci_fields = [
        "target_dataset", "target_coverage", "metric", "point",
        "ci_low", "ci_high",
    ]
    ci_rows = [
        {"target_dataset": "survface_experiment", "target_coverage": 0.2,
         "metric": m, "point": 0.01, "ci_low": 0.0, "ci_high": 0.02}
        for m in ("FMR", "FNMR", "TAR", "coverage")
    ]
    _write_csv(outputs / "constrained_selective_ci" / "constrained_selective_ci.csv",
               ci_fields, ci_rows)
    _write_csv(outputs / "constrained_selective_ci_alpha005" / "constrained_selective_ci.csv",
               ci_fields, ci_rows)

    ablation_fields = [
        "target_dataset", "condition", "target_coverage", "ablation",
        "observed_FMR", "observed_TAR", "observed_FNMR", "coverage",
    ]
    _write_csv(
        outputs / "quality_feature_ablation" / "quality_feature_ablation.csv",
        ablation_fields,
        [{"target_dataset": "survface_experiment", "condition": "POOLED",
          "target_coverage": 0.2, "ablation": "score_only",
          "observed_FMR": 0.005, "observed_TAR": 0.2,
          "observed_FNMR": 0.1, "coverage": 0.2}],
    )
    fair_fields = [
        "target_dataset", "metric_scope", "target_coverage", "method",
        "actual_coverage", "observed_FMR", "observed_FNMR", "observed_TAR",
        "meets_alpha_on_decided",
    ]
    _write_csv(
        outputs / "fair_selective_comparison_survcalib" / "fair_selective_comparison.csv",
        fair_fields,
        [{"target_dataset": "survface_experiment", "metric_scope": "operational_all",
          "target_coverage": 0.2, "method": "proposed",
          "actual_coverage": 0.2, "observed_FMR": 0.0,
          "observed_FNMR": 0.1, "observed_TAR": 0.2,
          "meets_alpha_on_decided": True}],
    )
    delta_fields = [
        "target_dataset", "method_a", "method_b", "metric", "point_a",
        "point_b", "delta", "ci_low", "ci_high", "significant",
    ]
    _write_csv(
        outputs / "paired_delta" / "paired_delta.csv",
        delta_fields,
        [{"target_dataset": "survface_experiment", "method_a": "global",
          "method_b": "proposed_metric_adapter", "metric": "TAR",
          "point_a": 0.1, "point_b": 0.2, "delta": 0.1,
          "ci_low": 0.05, "ci_high": 0.15, "significant": True}],
    )
    (outputs / "constrained_selective_survcalib" / "constrained_selective_thresholds.json").write_text(
        '{"quality_aware_definition":"uses quality features"}', encoding="utf-8")

    manifest = run_strengthening(outputs / "strengthening", outputs=outputs)
    assert manifest["summary"]["recommended_conservative_operating_point"].startswith("alpha=0.005")
    assert (outputs / "strengthening" / "METHOD_STRENGTHENING_REPORT.md").is_file()
    assert (outputs / "strengthening" / "METHOD_STRENGTHENING_REPORT.html").is_file()
