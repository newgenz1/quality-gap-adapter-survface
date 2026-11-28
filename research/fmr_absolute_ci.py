"""Identity-bootstrap confidence intervals for frozen verification rates.

This analysis reports absolute TAR/FMR intervals for the fixed thresholds in
an existing experiment. It does not refit the adapter or recalibrate any
threshold. Intervals are conditional on the fitted model and frozen decisions.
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

from research import paired_delta

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIMENT = REPO_ROOT / "research" / "outputs" / "survface_holdout_adapter_split_v1"
DEFAULT_OUTPUT = DEFAULT_EXPERIMENT / "fmr_absolute_ci"
TARGET = "survface_experiment"
BASELINE_DIR = "survface_experiment"
METHODS = ("global", "quality_conditioned", "oracle", "proposed_metric_adapter")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rates(rows: list[paired_delta.PairDecision], n_replicates: int,
           seed: int) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray], int]:
    identities = sorted({r.ref_identity for r in rows} | {r.probe_identity for r in rows})
    index = {identity: i for i, identity in enumerate(identities)}

    ref = np.fromiter((index[r.ref_identity] for r in rows), dtype=np.int32)
    probe = np.fromiter((index[r.probe_identity] for r in rows), dtype=np.int32)
    genuine = np.fromiter((r.label == 1 for r in rows), dtype=bool)
    eligible_impostor = np.fromiter((r.label == 0 and r.processed for r in rows), dtype=bool)
    processed_genuine = np.fromiter((r.label == 1 and r.processed for r in rows), dtype=bool)

    accepted: dict[str, np.ndarray] = {}
    for name, field in (("baseline", "accepted_a"),
                        ("proposed_metric_adapter", "accepted_b")):
        accepted[name] = np.fromiter((getattr(r, field) for r in rows), dtype=bool)

    point: dict[str, dict[str, float]] = {}
    for name, decisions in accepted.items():
        gen_den = float(genuine.sum())
        gen_num = float(np.count_nonzero(genuine & processed_genuine & decisions))
        imp_den = float(eligible_impostor.sum())
        imp_num = float(np.count_nonzero(eligible_impostor & decisions))
        point[name] = {"TAR": gen_num / gen_den, "FMR": imp_num / imp_den}

    rng = np.random.default_rng(seed)
    samples = {name: {metric: np.empty(n_replicates, dtype=np.float64)
                      for metric in ("TAR", "FMR")} for name in accepted}
    valid = 0
    for rep in range(n_replicates):
        drawn = rng.integers(0, len(identities), size=len(identities))
        weights = np.bincount(drawn, minlength=len(identities)).astype(np.float64)
        gen_w = weights[ref[genuine]]
        imp_w = weights[ref[eligible_impostor]] * weights[probe[eligible_impostor]]
        gen_den = float(gen_w.sum())
        imp_den = float(imp_w.sum())
        if gen_den == 0 or imp_den == 0:
            continue
        for name, decisions in accepted.items():
            gen_num = float((gen_w * decisions[genuine] * processed_genuine[genuine]).sum())
            imp_num = float((imp_w * decisions[eligible_impostor]).sum())
            samples[name]["TAR"][valid] = gen_num / gen_den
            samples[name]["FMR"][valid] = imp_num / imp_den
        valid += 1
    if valid == 0:
        raise RuntimeError("identity bootstrap produced no valid replicates")
    trimmed = {name: {metric: values[:valid] for metric, values in metrics.items()}
               for name, metrics in samples.items()}
    return point, trimmed, valid


def run(*, experiment_dir: Path = DEFAULT_EXPERIMENT,
        out_dir: Path = DEFAULT_OUTPUT, n_replicates: int = 5000,
        seed: int = 20261025, ci_level: float = 0.95) -> dict[str, Any]:
    outputs = REPO_ROOT / "research" / "outputs"
    baseline_dir = experiment_dir / "baselines" / BASELINE_DIR
    adapter_csv = experiment_dir / "adapter" / "metric_adapter_decisions.csv"
    identities = paired_delta._identity_index(outputs, TARGET)
    adapter = paired_delta.load_adapter_accepts(adapter_csv, TARGET)
    result_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []

    for strategy in ("global", "quality_conditioned", "oracle"):
        baseline = paired_delta.load_baseline_accepts(baseline_dir, strategy)
        joined = paired_delta.join(baseline, adapter, identities)
        point, samples, valid = _rates(joined, n_replicates, seed)
        for method, source in ((strategy, "baseline"),
                               ("proposed_metric_adapter", "proposed_metric_adapter")):
            point_rows.append({"comparison": strategy, "method": method, **point[source]})
            for metric in ("TAR", "FMR"):
                values = samples[source][metric]
                tail = (1.0 - ci_level) / 2.0
                lo, hi = np.quantile(values, [tail, 1.0 - tail])
                result_rows.append({
                    "comparison": strategy,
                    "target_dataset": TARGET,
                    "method": method,
                    "metric": metric,
                    "point_estimate": point[source][metric],
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "ci_level": ci_level,
                    "n_identities": len({r.ref_identity for r in joined} |
                                         {r.probe_identity for r in joined}),
                    "n_replicates": n_replicates,
                    "n_valid": valid,
                    "seed": seed,
                    "note": "identity-cluster percentile bootstrap of frozen decisions; conditional on fitted model and threshold",
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "absolute_rate_ci.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective uncertainty analysis; no model fit or threshold selection",
        "target_dataset": TARGET,
        "experiment_dir": str(experiment_dir),
        "resampling_unit": "identity; impostor pair weight is w[ref] * w[probe]",
        "interval": "two-sided percentile bootstrap conditional on frozen model and decisions",
        "ci_level": ci_level,
        "n_replicates": n_replicates,
        "seed": seed,
        "point_estimates": point_rows,
        "input_sha256": {
            str(path): _sha256(path) for path in (
                adapter_csv,
                baseline_dir / "test_decisions.csv",
                outputs / TARGET / "test_scores.csv",
            )
        },
        "script_sha256": _sha256(Path(__file__).resolve()),
        "output": "absolute_rate_ci.csv",
    }
    (out_dir / "absolute_rate_ci_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--ci-level", type=float, default=0.95)
    args = parser.parse_args()
    print(json.dumps(run(experiment_dir=args.experiment_dir, out_dir=args.out_dir,
                         n_replicates=args.replicates, seed=args.seed,
                         ci_level=args.ci_level), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
