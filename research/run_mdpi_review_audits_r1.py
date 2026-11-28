"""Post-hoc reproducibility audits for the MDPI R1 revision.

Uses only cached pair, score, and image-feature files already in the repository.
It does not read or redistribute face-image pixels. These analyses are
exploratory because the evaluation cohorts had been inspected previously.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/outputs/mdpi_review_audits_r1_v2"
if OUT.exists() and any(OUT.iterdir()):
    raise FileExistsError(f"Refusing to overwrite {OUT}")
OUT.mkdir(parents=True, exist_ok=True)

INPUTS = {
    "paper_predictions": ROOT / "research/outputs/frozen_quality_gap_benchmark_reanalysis_v1/pair_predictions.csv",
    "lfw_scores": ROOT / "research/outputs/lfw_survcalib/test_scores.csv",
    "lfw_features": ROOT / "research/outputs/lfw_survcalib/test_image_features.csv",
    "lfw_pairs": ROOT / "research/outputs/lfw_survcalib/test_pairs.csv",
    "xqlfw_scores": ROOT / "research/outputs/xqlfw_survcalib/test_scores.csv",
    "xqlfw_features": ROOT / "research/outputs/xqlfw_survcalib/test_image_features.csv",
    "xqlfw_pairs": ROOT / "research/outputs/xqlfw_survcalib/test_pairs.csv",
    "official_scores": ROOT / "research/outputs/survface_experiment/test_scores.csv",
    "official_features": ROOT / "research/outputs/survface_experiment/test_image_features.csv",
    "official_pairs": ROOT / "research/outputs/survface_experiment/test_pairs.csv",
    "strict_predictions": ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1/pair_predictions.csv",
    "holdout_pairs": ROOT / "research/outputs/qmagface_survface_comparison_v2/test_pairs.csv",
    "internal1_pairs": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/test_pairs.csv",
    "internal2_pairs": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1/test_pairs.csv",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def percentile_summary(values: pd.Series) -> dict[str, float | int]:
    v = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if not len(v):
        return {"n": 0, "median": np.nan, "q25": np.nan, "q75": np.nan}
    return {"n": int(len(v)), "median": float(np.median(v)),
            "q25": float(np.quantile(v, .25)), "q75": float(np.quantile(v, .75))}


def add_pair_quality(dataset: str, pairs_path: Path, scores_path: Path,
                     features_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pd.read_csv(pairs_path)
    scores = pd.read_csv(scores_path)
    scores = scores.drop(columns=[c for c in scores.columns
                                 if (c.startswith("probe_") and c != "probe_feature_id")
                                 or c == "reference_condition"], errors="ignore")
    feats = pd.read_csv(features_path)
    qcols = ["blur_score", "brightness", "contrast"]
    feats = feats[["feature_id", "condition", *qcols, "processing_success"]].copy()
    ref = feats.rename(columns={"feature_id": "reference_feature_id",
                               "condition": "reference_condition",
                               **{c: f"reference_{c}" for c in qcols},
                               "processing_success": "reference_processing_success"})
    probe = feats.rename(columns={"feature_id": "probe_feature_id",
                                 "condition": "probe_condition",
                                 **{c: f"probe_{c}" for c in qcols},
                                 "processing_success": "probe_processing_success"})
    joined = scores.merge(ref, on="reference_feature_id", how="left", validate="many_to_one")
    joined = joined.merge(probe, on="probe_feature_id", how="left", validate="many_to_one")
    joined = joined.merge(pairs[["pair_id", "reference_path", "probe_path", "label"]],
                          on=["pair_id", "label"], how="left", validate="many_to_one")
    for name in qcols:
        a, b = joined[f"reference_{name}"], joined[f"probe_{name}"]
        base = name.removesuffix("_score")
        joined[f"pair_{base}_mean"] = (a + b) / 2
        joined[f"pair_{base}_abs_gap"] = (a - b).abs()
    joined["dataset"] = dataset
    return joined, feats.assign(dataset=dataset)


def camera_number(path: str) -> str | None:
    m = re.search(r"_cam(\d+)_", str(path))
    return m.group(1) if m else None


def camera_partition(path: str) -> str:
    s = str(path).split("::", 1)[-1].replace("\\", "/")
    if "Face_Verification_Test_Set/" in s:
        return "official_verification_set"
    if "training_set/" in s:
        return "training_set"
    return "unparsed"


def main() -> None:
    all_pairs: list[pd.DataFrame] = []
    all_images: list[pd.DataFrame] = []
    for dataset, stem in [("LFW", "lfw"), ("XQLFW", "xqlfw"),
                          ("QMUL-SurvFace official", "official")]:
        pairs, images = add_pair_quality(dataset, INPUTS[f"{stem}_pairs"],
                                         INPUTS[f"{stem}_scores"],
                                         INPUTS[f"{stem}_features"])
        all_pairs.append(pairs)
        all_images.append(images)

    image_summary = []
    for images in all_images:
        for (dataset, condition), group in images.groupby(["dataset", "condition"], dropna=False):
            for feature in ["blur_score", "brightness", "contrast"]:
                image_summary.append({"dataset": dataset, "condition": condition,
                                      "level": "image", "class": "all",
                                      "feature": feature,
                                      **percentile_summary(group[feature])})
    pair_summary = []
    pair_features = ["pair_blur_abs_gap", "pair_brightness_abs_gap", "pair_contrast_abs_gap",
                     "pair_blur_mean", "pair_brightness_mean", "pair_contrast_mean"]
    for joined in all_pairs:
        for (dataset, condition, label), group in joined.groupby(
                ["dataset", "condition", "label"], dropna=False):
            cls = "genuine" if int(label) == 1 else "impostor"
            for feature in pair_features:
                pair_summary.append({"dataset": dataset, "condition": condition,
                                     "level": "pair", "class": cls,
                                     "feature": feature,
                                     **percentile_summary(group[feature])})
    pd.DataFrame(image_summary + pair_summary).to_csv(OUT / "quality_distribution_summary.csv", index=False)

    # AUC is threshold-independent. LFW has two rows per pair ID, one per
    # condition; occurrence index preserves the cached order without a many-to-many join.
    pred = pd.read_csv(INPUTS["paper_predictions"])
    condition_rows = []
    for dataset, stem in [("LFW", "lfw"), ("XQLFW", "xqlfw"),
                          ("QMUL-SurvFace official", "official")]:
        scores = pd.read_csv(INPUTS[f"{stem}_scores"])
        ds_name = "LFW" if dataset == "LFW" else ("XQLFW" if dataset == "XQLFW" else "QMUL-SurvFace")
        p = pred[pred.dataset.eq(ds_name)].copy()
        scores = scores.copy()
        p["occ"] = p.groupby("pair_id", sort=False).cumcount()
        scores["occ"] = scores.groupby("pair_id", sort=False).cumcount()
        joined = scores.merge(p, on=["pair_id", "occ", "label"], how="inner", suffixes=("_raw", "_pred"))
        for condition, g in joined.groupby("condition", dropna=False):
            for method, column in [("pair_mean", "symmetric_pair_mean_score"),
                                   ("quality_gap", "symmetric_mean_plus_gap_score")]:
                ok = g.processed.astype(bool) & g[column].notna()
                auc = roc_auc_score(g.loc[ok, "label"], g.loc[ok, column]) if ok.sum() else np.nan
                condition_rows.append({"dataset": dataset, "condition": condition,
                                       "method": method, "n": int(ok.sum()), "auc": float(auc)})
    pd.DataFrame(condition_rows).to_csv(OUT / "condition_auc.csv", index=False)

    pred_strict = pd.read_csv(INPUTS["strict_predictions"])
    pair_paths = {
        "internal_validation_1": INPUTS["internal1_pairs"],
        "internal_replication_2": INPUTS["internal2_pairs"],
        "519_identity_holdout": INPUTS["holdout_pairs"],
        "official_survface_test_retrospective": INPUTS["official_pairs"],
    }
    comp_rows, rate_rows, match_rows = [], [], []
    for cohort, path in pair_paths.items():
        pairs = pd.read_csv(path)
        pairs["ref_cam"] = pairs.reference_path.map(camera_number)
        pairs["probe_cam"] = pairs.probe_path.map(camera_number)
        pairs["source_pair"] = "QMUL-SurvFace"
        pairs["path_partition_pair"] = pairs.apply(
            lambda r: f"{camera_partition(r.reference_path)} × {camera_partition(r.probe_path)}", axis=1)
        pairs["camera_relation"] = np.where(
            pairs.ref_cam.isna() | pairs.probe_cam.isna(), "camera_unavailable",
            np.where(pairs.ref_cam.eq(pairs.probe_cam), "same_camera", "cross_camera"))
        for (label, relation, partition), g in pairs.groupby(
                ["label", "camera_relation", "path_partition_pair"], dropna=False):
            comp_rows.append({"cohort": cohort, "dataset_source": "QMUL-SurvFace",
                              "path_partition_pair": partition,
                              "pair_class": "genuine" if int(label) else "impostor",
                              "camera_relation": relation, "pairs": int(len(g))})
        cohort_pred = pred_strict[pred_strict.cohort.eq(cohort)]
        merged = cohort_pred.merge(pairs[["pair_id", "camera_relation"]], on="pair_id",
                                   how="left", validate="many_to_one")
        for (target, model, label, relation), g in merged.groupby(
                ["development_fmr_target", "model", "label", "camera_relation"], dropna=False):
            denom = int(g.processed.astype(bool).sum())
            accepted = int((g.accept.astype(bool) & g.processed.astype(bool)).sum())
            rate_rows.append({"cohort": cohort, "development_fmr_target": float(target),
                              "model": model,
                              "pair_class": "genuine" if int(label) else "impostor",
                              "camera_relation": relation,
                              "accepted": accepted, "denominator": denom,
                              "rate_percent": 100 * accepted / denom if denom else np.nan})
        for (target, model), g in merged.groupby(["development_fmr_target", "model"]):
            pos = g[(g.label.eq(1)) & g.processed.astype(bool)]
            neg = g[(g.label.eq(0)) & g.processed.astype(bool)]
            pos_shares = pos.camera_relation.value_counts(normalize=True).to_dict()
            raw_n = int(neg.accept.astype(bool).sum())
            raw_d = int(len(neg))
            raw_fmr = raw_n / raw_d if raw_d else np.nan
            by = {}
            for rel in ["same_camera", "cross_camera"]:
                ng = neg[neg.camera_relation.eq(rel)]
                by[rel] = (int(ng.accept.astype(bool).sum()), int(len(ng)))
            weighted_fmr = 0.0
            valid_weight = 0.0
            for rel, share in pos_shares.items():
                n, d = by.get(rel, (0, 0))
                if d:
                    weighted_fmr += share * (n / d)
                    valid_weight += share
            match_rows.append({"cohort": cohort, "development_fmr_target": float(target),
                               "model": model,
                               "genuine_same_camera_share": pos_shares.get("same_camera", 0.0),
                               "genuine_cross_camera_share": pos_shares.get("cross_camera", 0.0),
                               "genuine_TAR_percent": 100 * pos.accept.astype(bool).mean() if len(pos) else np.nan,
                               "impostor_FMR_raw_percent": 100 * raw_fmr,
                               "impostor_FMR_camera_matched_percent": 100 * weighted_fmr / valid_weight if valid_weight else np.nan,
                               "impostor_same_camera_accepts": by.get("same_camera", (0, 0))[0],
                               "impostor_same_camera_pairs": by.get("same_camera", (0, 0))[1],
                               "impostor_cross_camera_accepts": by.get("cross_camera", (0, 0))[0],
                               "impostor_cross_camera_pairs": by.get("cross_camera", (0, 0))[1]})

    pd.DataFrame(comp_rows).to_csv(OUT / "source_camera_pair_counts.csv", index=False)
    pd.DataFrame(rate_rows).to_csv(OUT / "source_camera_stratified_rates.csv", index=False)
    pd.DataFrame(match_rows).to_csv(OUT / "camera_composition_matched_fmr.csv", index=False)

    manifest = {"analysis_id": "mdpi_review_audits_r1",
                "purpose": "post-hoc reviewer-response audits using cached pair/score/feature data",
                "not_confirmatory": True,
                "source_scope": "all SurvFace camera analyses use one dataset source; camera identifiers are filename tokens",
                "camera_matched_fmr": "reweights impostor same/cross-camera strata to the observed genuine stratum mix; descriptive and has no bootstrap interval",
                "inputs": {k: {"path": str(v.relative_to(ROOT)), "sha256": sha256(v)} for k, v in INPUTS.items()},
                "script_sha256": sha256(Path(__file__))}
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# MDPI reviewer audit outputs\n\n"
        "Post-hoc descriptive audits over existing cached results. No face-image pixels were opened. "
        "All SurvFace camera labels are parsed from filename tokens and should not be interpreted as verified physical-camera/session metadata. "
        "The matched-composition FMR reweights the two available camera-relation strata to the genuine-pair mixture; it is descriptive and lacks a bootstrap interval. "
        "See `analysis_manifest.json` for input hashes.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
