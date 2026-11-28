"""Evaluate development-selected FMR margins on SurvFace test scores.

This is a retrospective sensitivity analysis. Thresholds are read from the
development-only sweep and are never selected using the benchmark test labels.
The existing v1 experiment and outputs are left untouched.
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

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "research" / "outputs"
DEFAULT_OUT = OUTPUTS / "survface_threshold_margin_sensitivity_v1"
SWEEP = OUTPUTS / "survface_conservative_threshold_dev_v1" / "development_threshold_sweep.csv"
PAIRS = OUTPUTS / "survface_experiment" / "test_pairs.csv"
SCORES = OUTPUTS / "survface_experiment" / "test_scores.csv"
BASELINE = OUTPUTS / "survface_holdout_adapter_split_v1" / "baselines" / "survface_experiment" / "test_decisions.csv"
ADAPTER = OUTPUTS / "survface_holdout_adapter_split_v1" / "adapter" / "metric_adapter_decisions.csv"

DUPLICATE_PAIR = frozenset(("7508_cam1_1.jpg", "9587_cam2_65.jpg"))
ALPHAS = (0.01, 0.005, 0.0025)
N_BOOTSTRAP = 5000
SEED = 20261025
CI_LEVEL = 0.95


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_thresholds(path: Path) -> dict[tuple[float, str], float]:
    result: dict[tuple[float, str], float] = {}
    names = {
        "global_cosine": "global_cosine",
        "quality_aware_metric_adapter": "quality_aware_metric_adapter",
    }
    for row in read_csv(path):
        alpha = float(row["alpha_target"])
        method = names[row["method"]]
        result[(alpha, method)] = float(row["selected_threshold"])
    missing = {(a, m) for a in ALPHAS for m in names} - result.keys()
    if missing:
        raise ValueError(f"Missing development thresholds: {sorted(missing)}")
    return result


def load_trials() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs = read_csv(PAIRS)
    scores = read_csv(SCORES)
    baseline_rows = read_csv(BASELINE)
    adapter_rows = [
        row for row in read_csv(ADAPTER)
        if row["target_dataset"] == "survface_experiment"
        and row["method"] == "metric_adapter"
    ]
    maps = {
        "scores": {row["pair_id"]: row for row in scores},
        "baseline": {row["pair_id"]: row for row in baseline_rows},
        "adapter": {row["pair_id"]: row for row in adapter_rows},
    }
    pair_ids = {row["pair_id"] for row in pairs}
    if len(pair_ids) != len(pairs):
        raise ValueError("SurvFace test pair file contains duplicate pair_id values")
    if any(set(mapping) != pair_ids for mapping in maps.values()):
        raise ValueError("Pair IDs do not match across frozen SurvFace artifacts")

    trials: list[dict[str, Any]] = []
    repeated_pair_ids: list[str] = []
    for pair in pairs:
        pid = pair["pair_id"]
        score = maps["scores"][pid]
        names = frozenset((
            Path(pair["reference_path"].replace("::", "/")).name,
            Path(pair["probe_path"].replace("::", "/")).name,
        ))
        multiplicity = 2 if names == DUPLICATE_PAIR else 1
        if multiplicity == 2:
            repeated_pair_ids.append(pid)
        trials.append({
            "pair_id": pid,
            "label": int(pair["label"]),
            "ref": pair["reference_identity"],
            "probe": pair["probe_identity"],
            "processed": int(score["processing_success"]) == 1,
            "global_score": float(score["similarity_score"]),
            "adapter_score": float(maps["adapter"][pid]["probability_same"]),
            "archive_multiplicity": multiplicity,
        })
    if len(repeated_pair_ids) != 1:
        raise ValueError(
            "Expected to locate the one repeated official impostor pair in the "
            f"prepared test pairs; found {repeated_pair_ids}"
        )
    if any(t["label"] != 0 for t in trials if t["archive_multiplicity"] == 2):
        raise ValueError("The repeated archive pair must be an impostor trial")
    return trials, {
        "unique_pair_rows": len(trials),
        "genuine_rows": sum(t["label"] == 1 for t in trials),
        "impostor_rows_unique": sum(t["label"] == 0 for t in trials),
        "impostor_rows_archive_weighted": sum(
            t["archive_multiplicity"] for t in trials if t["label"] == 0
        ),
        "repeated_pair_id": repeated_pair_ids[0],
        "processing_failures": sum(not t["processed"] for t in trials),
    }


def bootstrap_rates(
    trials: list[dict[str, Any]],
    thresholds: dict[tuple[float, str], float],
    *,
    archive_weighted: bool,
) -> tuple[dict[tuple[float, str], dict[str, float]], dict[float, dict[str, float]]]:
    identities = sorted({t["ref"] for t in trials} | {t["probe"] for t in trials})
    index = {identity: i for i, identity in enumerate(identities)}
    ref = np.fromiter((index[t["ref"]] for t in trials), dtype=np.int32)
    probe = np.fromiter((index[t["probe"]] for t in trials), dtype=np.int32)
    labels = np.fromiter((t["label"] for t in trials), dtype=np.int8)
    processed = np.fromiter((t["processed"] for t in trials), dtype=bool)
    multiplicity = np.fromiter((
        t["archive_multiplicity"] if archive_weighted else 1 for t in trials
    ), dtype=np.float64)
    scores = {
        "global_cosine": np.fromiter((t["global_score"] for t in trials), dtype=np.float64),
        "quality_aware_metric_adapter": np.fromiter((t["adapter_score"] for t in trials), dtype=np.float64),
    }
    accepted = {
        (alpha, method): (scores[method] >= threshold) & processed
        for (alpha, method), threshold in thresholds.items()
    }

    def point_rate(mask: np.ndarray, good: np.ndarray) -> float:
        weights = multiplicity * good
        denominator = float(weights.sum())
        return float((weights * mask).sum() / denominator) if denominator else float("nan")

    genuine = (labels == 1)
    impostor = (labels == 0) & processed
    points: dict[tuple[float, str], dict[str, float]] = {}
    for key, decisions in accepted.items():
        points[key] = {
            "TAR": point_rate(decisions, genuine),
            "FMR": point_rate(decisions, impostor),
        }

    rng = np.random.default_rng(SEED)
    samples = {
        key: {metric: np.empty(N_BOOTSTRAP, dtype=np.float64) for metric in ("TAR", "FMR")}
        for key in accepted
    }
    deltas = {alpha: np.empty(N_BOOTSTRAP, dtype=np.float64) for alpha in ALPHAS}
    valid = 0
    for _ in range(N_BOOTSTRAP):
        draws = rng.integers(0, len(identities), size=len(identities))
        cluster_w = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        gen_w = cluster_w[ref[genuine]] * multiplicity[genuine]
        imp_w = (cluster_w[ref[impostor]] * cluster_w[probe[impostor]]
                 * multiplicity[impostor])
        gen_den = float(gen_w.sum())
        imp_den = float(imp_w.sum())
        if gen_den == 0 or imp_den == 0:
            continue
        current: dict[tuple[float, str], dict[str, float]] = {}
        for key, decisions in accepted.items():
            t = float((gen_w * decisions[genuine]).sum() / gen_den)
            f = float((imp_w * decisions[impostor]).sum() / imp_den)
            samples[key]["TAR"][valid] = t
            samples[key]["FMR"][valid] = f
            current[key] = {"TAR": t, "FMR": f}
        for alpha in ALPHAS:
            deltas[alpha][valid] = (
                current[(alpha, "quality_aware_metric_adapter")]["TAR"]
                - current[(alpha, "global_cosine")]["TAR"]
            )
        valid += 1
    if valid < N_BOOTSTRAP:
        samples = {key: {m: x[:valid] for m, x in ms.items()} for key, ms in samples.items()}
        deltas = {alpha: values[:valid] for alpha, values in deltas.items()}

    tail = (1.0 - CI_LEVEL) / 2.0
    intervals: dict[tuple[float, str], dict[str, float]] = {}
    for key, metrics in samples.items():
        intervals[key] = {}
        for metric, values in metrics.items():
            lo, hi = np.quantile(values, [tail, 1.0 - tail])
            intervals[key][metric + "_ci_low"] = float(lo)
            intervals[key][metric + "_ci_high"] = float(hi)
    delta_intervals: dict[float, dict[str, float]] = {}
    for alpha, values in deltas.items():
        lo, hi = np.quantile(values, [tail, 1.0 - tail])
        delta_intervals[alpha] = {"TAR_delta_ci_low": float(lo), "TAR_delta_ci_high": float(hi)}
    return ({key: {**points[key], **intervals[key]} for key in points}, delta_intervals)


def run(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    inputs = [SWEEP, PAIRS, SCORES, BASELINE, ADAPTER]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen input files: " + ", ".join(missing))

    thresholds = load_thresholds(SWEEP)
    trials, protocol = load_trials()
    weighted_points, weighted_delta = bootstrap_rates(trials, thresholds, archive_weighted=True)
    unique_points, unique_delta = bootstrap_rates(trials, thresholds, archive_weighted=False)

    rows: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        for method in ("global_cosine", "quality_aware_metric_adapter"):
            key = (alpha, method)
            point = weighted_points[key]
            unique = unique_points[key]
            rows.append({
                "development_fmr_target": alpha,
                "method": method,
                "threshold_from_development_only": thresholds[key],
                "archive_weighted_test_TAR": point["TAR"],
                "archive_weighted_test_FMR": point["FMR"],
                "test_TAR_95CI_low": point["TAR_ci_low"],
                "test_TAR_95CI_high": point["TAR_ci_high"],
                "test_FMR_95CI_low": point["FMR_ci_low"],
                "test_FMR_95CI_high": point["FMR_ci_high"],
                "unique_pair_test_TAR": unique["TAR"],
                "unique_pair_test_FMR": unique["FMR"],
                "paired_TAR_delta_adapter_minus_global": (
                    weighted_points[(alpha, "quality_aware_metric_adapter")]["TAR"]
                    - weighted_points[(alpha, "global_cosine")]["TAR"]
                ),
                "paired_TAR_delta_95CI_low": weighted_delta[alpha]["TAR_delta_ci_low"],
                "paired_TAR_delta_95CI_high": weighted_delta[alpha]["TAR_delta_ci_high"],
                "test_threshold_refit": False,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "threshold_margin_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "experiment_id": "survface_threshold_margin_sensitivity_v1",
        "status": "retrospective sensitivity analysis; not blind confirmation",
        "purpose": "evaluate thresholds selected by the existing development-only sweep",
        "research_scope": "1:1 face verification; frozen backbone and fitted adapter unchanged",
        "test_labels_used_for_threshold_selection": False,
        "test_threshold_refit": False,
        "prior_test_exposure": "benchmark results were inspected in earlier analyses; report as retrospective",
        "development_targets": list(ALPHAS),
        "threshold_rule": "maximize development TAR subject to development FMR <= target; conservative tie rule",
        "resampling": "identity-cluster percentile bootstrap; impostor pair weight w[ref]*w[probe]; 95% two-sided intervals",
        "n_bootstrap": N_BOOTSTRAP,
        "seed": SEED,
        "protocol": protocol,
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "outputs": [csv_path.name, "threshold_margin_manifest.json"],
        "analysis_note": (
            "The development sweep targets were calculated before this analysis and use only "
            "SurvFace training-identity holdout data. Because official benchmark outcomes were "
            "previously viewed, these test results are exploratory. Do not select a final target "
            "by whichever test row looks best."
        ),
    }
    (out_dir / "threshold_margin_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(run(args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
