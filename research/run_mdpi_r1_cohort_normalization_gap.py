"""Does cohort normalization subsume the quality gaps? (follow-up to run_mdpi_r1_cohort_normalization.py)

Applies the same Z-, T-, and S-norm (cohort = 600-identity fitting partition) to the logit of
the frozen 15-feature quality-gap adapter and compares it with the normalized 12-feature
pair-mean adapter, so that the gap contribution is measured after normalization. Thresholds
use the same strict rule on the calibration partition. Post-hoc analysis; nothing is refitted.

Usage: python -m research.run_mdpi_r1_cohort_normalization_gap
"""

from __future__ import annotations

import json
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
from research import run_mdpi_r1_cohort_normalization as base  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402

OUT = ROOT / "research/outputs/mdpi_r1_cohort_normalization_gap_v1"
SEED = 20261129
SYSTEMS = ["pair_mean_12d", "pair_mean_snorm", "gap_15d", "gap_znorm", "gap_tnorm", "gap_snorm", "cosine_snorm"]


def logits(model, ea, eb, qa, qb, sim):
    """Adapter logits for 12- or 15-feature models (adds absolute quality gaps when needed)."""
    diff = np.abs(ea - eb); prod = ea * eb
    blur = (qa[..., 0] + qb[..., 0]) / 2.0
    l2 = np.sqrt(np.sum((ea - eb) ** 2, axis=-1)); logb = np.log1p(np.maximum(blur, 0.0))
    f = {"similarity_score": sim, "embedding_l2_distance": l2,
         "embedding_abs_diff_mean": diff.mean(-1), "embedding_abs_diff_std": diff.std(-1), "embedding_abs_diff_max": diff.max(-1),
         "embedding_product_mean": prod.mean(-1), "embedding_product_std": prod.std(-1),
         "similarity_x_log_pair_blur_mean": sim * logb, "l2_x_log_pair_blur_mean": l2 * logb,
         "pair_blur_mean": blur, "pair_brightness_mean": (qa[..., 1] + qb[..., 1]) / 2.0,
         "pair_contrast_mean": (qa[..., 2] + qb[..., 2]) / 2.0,
         "pair_blur_abs_gap": np.abs(qa[..., 0] - qb[..., 0]),
         "pair_brightness_abs_gap": np.abs(qa[..., 1] - qb[..., 1]),
         "pair_contrast_abs_gap": np.abs(qa[..., 2] - qb[..., 2])}
    pre = model.preprocessor; cols = []
    for j, name in enumerate(pre.feature_names):
        v = f[name]
        if pre.transforms[name] == "log1p":
            v = np.log1p(np.maximum(v, 0.0))
        cols.append((v - pre.means[j]) / pre.scales[j])
    return np.clip(np.stack(cols, -1) @ np.asarray(model.weights) + model.intercept, -50.0, 50.0)


def stats(model, eq, qq, ec, qc):
    mu, sd, cmu, csd = [], [], [], []
    for i in range(0, len(eq), base.CHUNK):
        s = eq[i:i + base.CHUNK] @ ec.T
        lg = logits(model, eq[i:i + base.CHUNK][:, None, :], ec[None], qq[i:i + base.CHUNK][:, None, :], qc[None], s)
        mu.append(lg.mean(1)); sd.append(lg.std(1)); cmu.append(s.mean(1)); csd.append(s.std(1))
    return [np.concatenate(a) for a in (mu, sd, cmu, csd)]


def score_set(directory, split, override, m_mean, m_gap, cohort):
    mean_rows = mean_base.prepare_rows(directory, split, mode="pair_mean", split_override=override)
    gap_rows = gap_base.prepare_gap_rows(directory, split, split_override=override)
    sc = {r["pair_id"]: r for r in base.read_csv(directory / f"{split}_scores.csv")}
    idx, emb, q = base.images(directory, split)
    ref = np.asarray([idx[sc[r.pair_id]["reference_feature_id"]] for r in gap_rows])
    prb = np.asarray([idx[sc[r.pair_id]["probe_feature_id"]] for r in gap_rows])
    cos = np.asarray([r.score for r in gap_rows])
    lg_mean = np.clip(base.logit(np.asarray(m_mean.predict_proba(mean_rows))), -50, 50)
    lg_gap = np.clip(base.logit(np.asarray(m_gap.predict_proba(gap_rows))), -50, 50)
    err = float(np.max(np.abs(logits(m_gap, emb[ref], emb[prb], q[ref], q[prb], cos) - lg_gap)))
    if err > 1e-6:
        raise RuntimeError(f"Gap-adapter vectorized logits differ by {err:g} in {directory}")
    gmu, gsd, cmu, csd = stats(m_gap, emb, q, *cohort)
    mmu, msd, _, _ = stats(m_mean, emb, q, *cohort)
    out = {"pair_mean_12d": lg_mean, "gap_15d": lg_gap}
    z = (lg_gap - gmu[ref]) / gsd[ref]; t = (lg_gap - gmu[prb]) / gsd[prb]
    out["gap_znorm"], out["gap_tnorm"], out["gap_snorm"] = z, t, (z + t) / 2
    out["pair_mean_snorm"] = ((lg_mean - mmu[ref]) / msd[ref] + (lg_mean - mmu[prb]) / msd[prb]) / 2
    out["cosine_snorm"] = ((cos - cmu[ref]) / csd[ref] + (cos - cmu[prb]) / csd[prb]) / 2
    pairs = [{"pair_id": r.pair_id, "label": str(r.label), "reference_identity": r.ref_identity,
              "probe_identity": r.probe_identity} for r in gap_rows]
    return out, pairs, err


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    m_mean = mean_base.load_adapter(base.MEAN_MODEL); m_gap = mean_base.load_adapter(base.GAP_MODEL)
    _, c_emb, c_q = base.images(base.CAL, "dev"); cohort = (c_emb, c_q)
    cal, cal_pairs, err = score_set(base.CAL, "test", "dev", m_mean, m_gap, cohort)
    ids = sorted(r["identity"] for r in base.read_csv(base.CAL / "test_identities.csv"))
    counts, boot = strict.calibration_bootstrap_multiplicities(cal_pairs, ids)
    thr, thr_rows = {}, []
    for s in SYSTEMS:
        for t in base.TARGETS:
            r = strict.conservative_threshold(cal_pairs, cal[s], counts, ids, t)
            thr[(s, t)] = r["score_threshold"]; thr_rows.append({"system": s, "target": t, **r})
    metrics, contrasts, checks = [], [], {"calibration": err}
    comps = [("pair_mean_snorm", "gap_snorm"), ("cosine_snorm", "gap_snorm"), ("gap_15d", "gap_snorm"),
             ("pair_mean_12d", "gap_15d"), ("cosine_snorm", "gap_15d")]
    for name, d in base.COHORTS.items():
        sc, pairs, err = score_set(d, "test", "test", m_mean, m_gap, cohort); checks[name] = err
        labels = np.asarray([int(p["label"]) for p in pairs], dtype=np.int8)
        for t in base.TARGETS:
            acc = {s: sc[s] >= thr[(s, t)] for s in SYSTEMS}
            iv, dl = prior.cluster_bootstrap(pairs, acc, comps, n_bootstrap=base.N_BOOTSTRAP, seed=SEED)
            for s in SYSTEMS:
                metrics.append({"cohort": name, "target": t, "system": s, "threshold": thr[(s, t)],
                                **prior.point_metrics(labels, sc[s], acc[s]), **iv[s]})
            for a, b in comps:
                contrasts.append({"cohort": name, "target": t, "contrast": f"{b} minus {a}", **dl[(a, b)]})
    OUT.mkdir(parents=True, exist_ok=True)
    base.write_csv(OUT / "frozen_thresholds.csv", thr_rows)
    base.write_csv(OUT / "metrics.csv", metrics)
    base.write_csv(OUT / "paired_contrasts.csv", contrasts)
    man = {"created_utc": datetime.now(timezone.utc).isoformat(),
           "status": "post-hoc follow-up to mdpi_r1_cohort_normalization_v1",
           "normalization": "S-norm/Z-norm/T-norm of adapter logits; cohort = survface_calib dev (fitting partition)",
           "threshold_bootstrap": boot, "evaluation_bootstrap": {"replicates": base.N_BOOTSTRAP, "seed": SEED},
           "vectorized_check_max_abs_logit_error": checks,
           "inputs_sha256": {str(p.relative_to(ROOT)): base.sha256(p) for p in [base.MEAN_MODEL, base.GAP_MODEL, Path(__file__), Path(base.__file__)]}}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


if __name__ == "__main__":
    print(json.dumps(main(), indent=2)[:1500])
