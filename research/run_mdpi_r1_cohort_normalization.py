"""Cohort score-normalization baselines (Z-, T-, and S-norm) for MDPI R1 comment 1.4.

Post-hoc analysis. The cohort is the 600-identity fitting partition (survface_calib/dev),
which is identity-disjoint from the calibration partition and from every evaluation cohort.
For each image, the mean and standard deviation of its scores against all cohort images are
computed; Z-norm uses the reference-image statistics, T-norm the probe-image statistics, and
S-norm their average. Two base scores are normalized: the global cosine similarity and the
logit of the frozen 12-feature pair-mean adapter. Thresholds are selected on the calibration
partition with the same strict rule as Tables 6 and 8 (empirical FMR and one-sided 95%
identity-cluster bootstrap upper bound at or below the target). Nothing is refitted.

Usage: python -m research.run_mdpi_r1_cohort_normalization
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import analyze_qmagface_survface_comparison as prior  # noqa: E402
from research import analyze_qmagface_survface_comparison_v2 as strict  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402

OUT = ROOT / "research/outputs/mdpi_r1_cohort_normalization_v1"
CAL = ROOT / "research/outputs/survface_calib"
MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
GAP_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
COHORTS = {
    "internal_validation_1": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1",
    "internal_replication_2": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1",
    "519_identity_holdout": ROOT / "research/outputs/qmagface_survface_comparison_v2",
    "official_survface_test_retrospective": ROOT / "research/outputs/survface_experiment",
    "fresh_never_scored_cohort": ROOT / "research/outputs/mdpi_r1_fresh_idtest_cohort_v1",
}
TARGETS = (0.01, 0.005)
SEED = 20261128
N_BOOTSTRAP = 5000
CHUNK = 12
GAP = "quality_gap_adapter_15d"
SYSTEMS = ["cosine", "cosine_znorm", "cosine_tnorm", "cosine_snorm",
           "pair_mean_12d", "pair_mean_znorm", "pair_mean_tnorm", "pair_mean_snorm", GAP]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def images(directory: Path, split: str) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """feature_id -> row index, embeddings (n,512), quality (n,3: blur, brightness, contrast)."""
    feats = read_csv(directory / f"{split}_image_features.csv")
    emb = np.load(directory / f"{split}_embeddings.npy").astype(np.float64)
    idx, rows_e, q = {}, [], []
    for k, r in enumerate(feats):
        idx[r["feature_id"]] = k
        rows_e.append(int(r["embedding_index"]))
        q.append([float(r["blur_score"]), float(r["brightness"]), float(r["contrast"])])
    q = np.asarray(q, dtype=np.float64)
    if not np.isfinite(q).all():
        raise RuntimeError(f"Non-finite quality features in {directory}")
    return idx, emb[np.asarray(rows_e)], q


def feature_block(model, ea: np.ndarray, eb: np.ndarray, qa: np.ndarray, qb: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """Standardized adapter logits for paired arrays (broadcastable leading shapes)."""
    diff = np.abs(ea - eb)
    prod = ea * eb
    blur = (qa[..., 0] + qb[..., 0]) / 2.0
    feats = {
        "similarity_score": sim,
        "embedding_l2_distance": np.sqrt(np.sum((ea - eb) ** 2, axis=-1)),
        "embedding_abs_diff_mean": diff.mean(axis=-1),
        "embedding_abs_diff_std": diff.std(axis=-1),
        "embedding_abs_diff_max": diff.max(axis=-1),
        "embedding_product_mean": prod.mean(axis=-1),
        "embedding_product_std": prod.std(axis=-1),
        "pair_blur_mean": blur,
        "pair_brightness_mean": (qa[..., 1] + qb[..., 1]) / 2.0,
        "pair_contrast_mean": (qa[..., 2] + qb[..., 2]) / 2.0,
    }
    logb = np.log1p(np.maximum(blur, 0.0))
    feats["similarity_x_log_pair_blur_mean"] = sim * logb
    feats["l2_x_log_pair_blur_mean"] = feats["embedding_l2_distance"] * logb
    pre = model.preprocessor
    cols = []
    for j, name in enumerate(pre.feature_names):
        v = feats[name]
        if pre.transforms[name] == "log1p":
            v = np.log1p(np.maximum(v, 0.0))
        cols.append((v - pre.means[j]) / pre.scales[j])
    x = np.stack(cols, axis=-1)
    return np.clip(x @ np.asarray(model.weights) + model.intercept, -50.0, 50.0)


def cohort_stats(model, eq: np.ndarray, qq: np.ndarray, ec: np.ndarray, qc: np.ndarray) -> dict[str, np.ndarray]:
    """Mean and SD of cosine and pair-mean logits of each query image against all cohort images."""
    mu_c, sd_c, mu_l, sd_l = [], [], [], []
    for i in range(0, len(eq), CHUNK):
        a = eq[i:i + CHUNK][:, None, :]
        s = eq[i:i + CHUNK] @ ec.T
        lg = feature_block(model, a, ec[None, :, :], qq[i:i + CHUNK][:, None, :], qc[None, :, :], s)
        mu_c.append(s.mean(1)); sd_c.append(s.std(1)); mu_l.append(lg.mean(1)); sd_l.append(lg.std(1))
    return {"cos_mu": np.concatenate(mu_c), "cos_sd": np.concatenate(sd_c),
            "logit_mu": np.concatenate(mu_l), "logit_sd": np.concatenate(sd_l)}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def score_set(directory: Path, split: str, split_override: str | None, model_mean, model_gap,
              cohort: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    mean_rows = mean_base.prepare_rows(directory, split, mode="pair_mean", split_override=split_override)
    gap_rows = gap_base.prepare_gap_rows(directory, split, split_override=split_override)
    if [r.pair_id for r in mean_rows] != [r.pair_id for r in gap_rows]:
        raise RuntimeError("Row order differs")
    if not all(r.processed for r in mean_rows):
        raise RuntimeError(f"Processing failures in {directory}")
    scores_csv = {r["pair_id"]: r for r in read_csv(directory / f"{split}_scores.csv")}
    idx, emb, qual = images(directory, split)
    ref = np.asarray([idx[scores_csv[r.pair_id]["reference_feature_id"]] for r in mean_rows])
    prb = np.asarray([idx[scores_csv[r.pair_id]["probe_feature_id"]] for r in mean_rows])
    cos = np.asarray([r.score for r in mean_rows], dtype=np.float64)
    p_mean = np.asarray(model_mean.predict_proba(mean_rows))
    p_gap = np.asarray(model_gap.predict_proba(gap_rows))
    # Validate the vectorized feature code against the pipeline on the actual pairs.
    check = feature_block(model_mean, emb[ref], emb[prb], qual[ref], qual[prb], cos)
    max_err = float(np.max(np.abs(check - np.clip(logit(p_mean), -50, 50))))
    if max_err > 1e-6:
        raise RuntimeError(f"Vectorized pair-mean logits differ from the pipeline by {max_err:g} in {directory}")
    st = cohort_stats(model_mean, emb, qual, *cohort)
    lg = np.clip(logit(p_mean), -50, 50)
    out = {"cosine": cos, "pair_mean_12d": p_mean, GAP: p_gap}
    for base, x, mu, sd in (("cosine", cos, st["cos_mu"], st["cos_sd"]), ("pair_mean", lg, st["logit_mu"], st["logit_sd"])):
        z = (x - mu[ref]) / sd[ref]
        t = (x - mu[prb]) / sd[prb]
        out[f"{base}_znorm"], out[f"{base}_tnorm"], out[f"{base}_snorm"] = z, t, (z + t) / 2.0
    pairs = [{"pair_id": r.pair_id, "label": str(r.label), "reference_identity": r.ref_identity,
              "probe_identity": r.probe_identity} for r in mean_rows]
    return {"scores": out, "pairs": pairs, "validation_max_abs_logit_error": max_err}


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    model_mean = mean_base.load_adapter(MEAN_MODEL)
    model_gap = mean_base.load_adapter(GAP_MODEL)
    c_idx, c_emb, c_q = images(CAL, "dev")
    cohort = (c_emb, c_q)
    fit_ids = {r["identity"] for r in read_csv(CAL / "dev_identities.csv")}

    cal = score_set(CAL, "test", "dev", model_mean, model_gap, cohort)
    identities = sorted(r["identity"] for r in read_csv(CAL / "test_identities.csv"))
    counts, boot_meta = strict.calibration_bootstrap_multiplicities(cal["pairs"], identities)
    thresholds, threshold_rows = {}, []
    for s in SYSTEMS:
        for target in TARGETS:
            res = strict.conservative_threshold(cal["pairs"], cal["scores"][s], counts, identities, target)
            thresholds[(s, target)] = res["score_threshold"]
            threshold_rows.append({"system": s, "target": target, **res})

    metrics, contrasts, checks = [], [], {"calibration": cal["validation_max_abs_logit_error"]}
    for name, directory in COHORTS.items():
        ids = {r["identity"] for r in read_csv(directory / "test_identities.csv")}
        if ids & fit_ids:
            raise RuntimeError(f"{name} overlaps the cohort (fitting) identities")
        res = score_set(directory, "test", "test", model_mean, model_gap, cohort)
        checks[name] = res["validation_max_abs_logit_error"]
        labels = np.asarray([int(p["label"]) for p in res["pairs"]], dtype=np.int8)
        for target in TARGETS:
            accepted = {s: res["scores"][s] >= thresholds[(s, target)] for s in SYSTEMS}
            comps = [(s, GAP) for s in SYSTEMS if s != GAP] + [
                ("cosine", "cosine_znorm"), ("cosine", "cosine_tnorm"), ("cosine", "cosine_snorm"),
                ("pair_mean_12d", "pair_mean_znorm"), ("pair_mean_12d", "pair_mean_tnorm"), ("pair_mean_12d", "pair_mean_snorm")]
            intervals, deltas = prior.cluster_bootstrap(res["pairs"], accepted, comps, n_bootstrap=N_BOOTSTRAP, seed=SEED)
            for s in SYSTEMS:
                point = prior.point_metrics(labels, res["scores"][s], accepted[s])
                metrics.append({"cohort": name, "target": target, "system": s,
                                "threshold": thresholds[(s, target)], **point, **intervals[s]})
            for left, right in comps:
                contrasts.append({"cohort": name, "target": target, "contrast": f"{right} minus {left}", **deltas[(left, right)]})

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "frozen_thresholds.csv", threshold_rows)
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "paired_contrasts.csv", contrasts)
    lines = ["# Cohort score normalization baselines (Z-, T-, S-norm)", "",
             "Post-hoc analysis for reviewer comment 1.4. Cohort: the 600-identity fitting partition (survface_calib dev, "
             f"{len(c_emb)} images), disjoint from calibration and all evaluation cohorts. Base scores: cosine and the logit "
             "of the frozen 12-feature pair-mean adapter. Thresholds: strict rule on the calibration partition.", ""]
    for name in COHORTS:
        lines += [f"## {name}", ""]
        for target in TARGETS:
            for m in [m for m in metrics if m["cohort"] == name and m["target"] == target]:
                lines.append(f"- {target:.2%}, {m['system']}: TAR {m['TAR']:.2%}, FMR {m['FMR']:.3%} "
                             f"({m['false_matches']}/{m['impostor_pairs']}), upper {m['FMR_upper_95_one_sided']:.3%}, AUC {m['AUC']:.4f}")
            for c in [c for c in contrasts if c["cohort"] == name and c["target"] == target and c["contrast"].startswith(GAP)]:
                lines.append(f"- {target:.2%}, {c['contrast']}: {c['delta_TAR']*100:+.2f} pp "
                             f"[{c['delta_TAR_ci_low_95']*100:+.2f}, {c['delta_TAR_ci_high_95']*100:+.2f}]")
        lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post-hoc baseline; cohorts and models previously inspected",
        "cohort": {"source": "survface_calib dev (fitting partition)", "images": int(len(c_emb)),
                   "identities": len(fit_ids)},
        "normalization": "Z: (x - mu_ref)/sd_ref; T: (x - mu_probe)/sd_probe; S: (Z + T)/2; stats over all cohort images",
        "base_scores": {"cosine": "similarity_score", "pair_mean": "logit of the frozen 12-feature adapter probability"},
        "threshold_rule": "strict: empirical calibration FMR and one-sided 95% identity-cluster bootstrap upper bound <= target",
        "threshold_bootstrap": boot_meta,
        "evaluation_bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED},
        "vectorized_feature_check_max_abs_logit_error": checks,
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [MEAN_MODEL, GAP_MODEL, Path(__file__),
                          CAL / "dev_embeddings.npy", CAL / "dev_image_features.csv", CAL / "test_pairs.csv"]},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2)[:2000])
