"""Identity-resampling stability audit for the 15-D adapter.

Uses identity-cluster bootstrap resamples of the existing fitting identities
at draw sizes 300, 450, and 600. It reports standardized coefficient
distributions and threshold-free AUC on the already-viewed 519-identity
holdout. This remains retrospective sensitivity evidence, not confirmation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import reanalyze_frozen_quality_gap_benchmarks as evaluation  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap  # noqa: E402
from research.metric_adapter import fit_metric_adapter  # noqa: E402

FIT_DIR = ROOT / "research/outputs/survface_calib"
HOLDOUT_DIR = ROOT / "research/outputs/qmagface_survface_comparison_v2"
OUT = ROOT / "research/outputs/mdpi_r1_fit_identity_stability_v1"
SIZES = (300, 450, 600)
REPLICATES = 20
SAMPLE_SEED = 20261124
FIT_SEED = 20260727


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Empty result refused: {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    fit_rows = gap.prepare_gap_rows(FIT_DIR, "dev", split_override="dev")
    holdout_rows = gap.prepare_gap_rows(HOLDOUT_DIR, "test", split_override="test")
    identities = sorted({r.ref_identity for r in fit_rows} | {r.probe_identity for r in fit_rows})
    if len(identities) != 600 or len(holdout_rows) != 6500:
        raise RuntimeError(f"Unexpected inputs: {len(identities)} fit IDs, {len(holdout_rows)} holdout pairs")
    id_index = {identity: i for i, identity in enumerate(identities)}
    pair_ref = np.asarray([id_index[r.ref_identity] for r in fit_rows], dtype=np.int32)
    pair_probe = np.asarray([id_index[r.probe_identity] for r in fit_rows], dtype=np.int32)
    labels = np.asarray([r.label for r in fit_rows], dtype=np.int8)
    rng = np.random.default_rng(SAMPLE_SEED)
    replicate_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    coefficient_by_name: dict[str, dict[int, list[float]]] = {}
    features = None

    for draw_size in SIZES:
        aucs: list[float] = []
        for rep in range(REPLICATES):
            draw = rng.integers(0, len(identities), size=draw_size, dtype=np.int32)
            multiplicity = np.bincount(draw, minlength=len(identities))
            pair_weight = multiplicity[pair_ref] * multiplicity[pair_probe]
            genuine = labels == 1
            pair_weight[genuine] = multiplicity[pair_ref[genuine]]
            sampled_rows = [r for r, w in zip(fit_rows, pair_weight) if w > 0 and r.processed]
            expanded = [r for r, w in zip(fit_rows, pair_weight) if w > 0 and r.processed for _ in range(int(w))]
            if not expanded or len({r.label for r in expanded}) != 2:
                raise RuntimeError(f"Degenerate resample size={draw_size} replicate={rep}")
            model = fit_metric_adapter(expanded, seed=FIT_SEED, feature_specs=gap.GAP_FEATURES)
            features = list(model.preprocessor.feature_names)
            scores = np.asarray(model.predict_proba(holdout_rows), dtype=np.float64)
            y = np.asarray([r.label for r in holdout_rows], dtype=np.int8)
            ok = np.asarray([r.processed for r in holdout_rows], dtype=bool) & np.isfinite(scores)
            auc = evaluation.auc_rank(y[ok], scores[ok])
            aucs.append(auc)
            replicate_rows.append({
                "identity_draws": draw_size,
                "replicate": rep + 1,
                "unique_sampled_identities": int(np.count_nonzero(multiplicity)),
                "effective_weighted_pair_rows": int(pair_weight.sum()),
                "unique_retained_pairs": len(sampled_rows),
                "genuine_rows_expanded": int(sum(r.label == 1 for r in expanded)),
                "impostor_rows_expanded": int(sum(r.label == 0 for r in expanded)),
                "holdout_auc": auc,
            })
            for j, (name, coef) in enumerate(zip(model.preprocessor.feature_names, model.weights)):
                coefficient_by_name.setdefault(name, {}).setdefault(draw_size, []).append(float(coef))
        # Store across-replicate summary rows after all draws for a size.
        replicate_rows.append({
            "identity_draws": draw_size,
            "replicate": "SUMMARY",
            "holdout_auc_mean": float(np.mean(aucs)),
            "holdout_auc_sd": float(np.std(aucs, ddof=1)),
            "holdout_auc_min": float(np.min(aucs)),
            "holdout_auc_max": float(np.max(aucs)),
        })

    for name, by_size in coefficient_by_name.items():
        for size, values in by_size.items():
            a = np.asarray(values, dtype=np.float64)
            coefficient_rows.append({
                "feature": name,
                "identity_draws": size,
                "replicates": len(a),
                "coefficient_mean_standardized": float(a.mean()),
                "coefficient_sd_standardized": float(a.std(ddof=1)),
                "percentile_2_5": float(np.quantile(a, 0.025)),
                "percentile_97_5": float(np.quantile(a, 0.975)),
                "positive_fraction": float(np.mean(a > 0)),
                "negative_fraction": float(np.mean(a < 0)),
            })

    OUT.mkdir(parents=True)
    write_csv(OUT / "resample_metrics.csv", replicate_rows)
    write_csv(OUT / "coefficient_stability.csv", coefficient_rows)
    source = [
        Path(__file__), ROOT / "research/metric_adapter.py", Path(gap.__file__),
        Path(evaluation.__file__),
        *(FIT_DIR / f"dev_{n}" for n in ("pairs.csv", "scores.csv", "image_features.csv", "embeddings.npy", "identities.csv")),
        *(HOLDOUT_DIR / f"test_{n}" for n in ("pairs.csv", "scores.csv", "image_features.csv", "embeddings.npy", "identities.csv")),
    ]
    manifest = {
        "analysis_id": "mdpi_r1_fit_identity_stability_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post-hoc identity-bootstrap sensitivity analysis; holdout outcomes were previously inspected",
        "model": "15-D adapter; same optimizer and feature transformations as the manuscript model",
        "resampling": "identity-cluster bootstrap with endpoint multiplicity product applied to pair rows; 20 draws at each size",
        "draw_sizes": list(SIZES), "replicates_per_size": REPLICATES,
        "sampling_seed": SAMPLE_SEED, "optimizer_seed": FIT_SEED,
        "evaluation": "threshold-free AUC on the 519-identity, 6,500-pair holdout; descriptive only",
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source},
        "outputs": ["resample_metrics.csv", "coefficient_stability.csv"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
