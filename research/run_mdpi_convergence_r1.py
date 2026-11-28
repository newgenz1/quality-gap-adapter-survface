"""Training-only convergence audit for the 15-D SurvFace adapter."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import symmetric_quality_gap_exploratory as gap  # noqa: E402
from research.metric_adapter import _fit_preprocessor, fit_metric_adapter  # noqa: E402

OUT = ROOT / "research/outputs/mdpi_r1_convergence_v1"
FIT_DIR = ROOT / "research/outputs/survface_calib"
ITERATIONS = (50, 100, 200, 400, 800, 1200, 1600, 2400, 3200)
L2 = 1e-3
SEED = 20260727


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    paths = [FIT_DIR / f"dev_{n}" for n in ("pairs.csv", "scores.csv", "image_features.csv", "embeddings.npy")]
    rows = gap.prepare_gap_rows(FIT_DIR, "dev", split_override="dev")
    usable = [r for r in rows if r.processed and np.isfinite(r.score)]
    y = np.asarray([r.label for r in usable], dtype=np.float64)
    pos = y.size / (2.0 * y.sum())
    neg = y.size / (2.0 * (y.size - y.sum()))
    weights = np.where(y == 1, pos, neg)
    pre = _fit_preprocessor(usable, gap.GAP_FEATURES)
    x = pre.to_matrix(usable)
    records = []
    reference_at_1600 = None
    for steps in ITERATIONS:
        model = fit_metric_adapter(rows, l2=L2, max_iter=steps, seed=SEED, feature_specs=gap.GAP_FEATURES)
        z = np.clip(x @ np.asarray(model.weights) + model.intercept, -50, 50)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * weights
        grad_w = (x.T @ err) / y.size + L2 * np.asarray(model.weights)
        grad_b = float(err.mean())
        rec = {
            "iterations": steps,
            "train_loss": model.train_loss,
            "gradient_l2_norm_including_intercept": float(np.sqrt(np.dot(grad_w, grad_w) + grad_b * grad_b)),
            "gradient_max_abs": float(max(np.max(np.abs(grad_w)), abs(grad_b))),
            "processed_training_pairs": len(usable),
            "fit_identities": 600,
        }
        records.append(rec)
        if steps == 1600:
            reference_at_1600 = model
    if reference_at_1600 is None:
        raise RuntimeError("1600-step reference missing")
    OUT.mkdir(parents=True)
    with (OUT / "convergence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader(); w.writerows(records)
    manifest = {
        "analysis_id": "mdpi_r1_convergence_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "training-only convergence; no evaluation or calibration outcomes read",
        "model": "15-D symmetric quality-gap adapter",
        "optimizer": {"learning_rate": 0.05, "l2": L2, "class_weights": {"positive": float(pos), "negative": float(neg)}, "seed": SEED},
        "iterations": list(ITERATIONS),
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in paths},
        "code_sha256": sha256(Path(__file__)),
        "output": "convergence.csv",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "records": records}, indent=2))


if __name__ == "__main__":
    main()
