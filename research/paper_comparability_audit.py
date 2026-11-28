"""Reconcile project results with released benchmark protocols and papers.

This is an additive, read-only audit of frozen outputs. It does not fit the
adapter, alter thresholds, or overwrite prior experiment artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.survface_prepare import (
    _read_member as read_survface_member,
    autodetect_tables as detect_survface_tables,
    locate_assets as locate_survface_assets,
    parse_protocol_table as parse_survface_protocol,
)
from research.xqlfw_prepare import parse_pairs_file
from research import paired_delta
from research.fmr_absolute_ci import _rates as bootstrap_frozen_rates

OUTPUTS = ROOT / "research" / "outputs"
EXPERIMENT = OUTPUTS / "survface_holdout_adapter_split_v1"
SURVFACE_DIR = OUTPUTS / "survface_experiment"
XQLFW_DIR = OUTPUTS / "xqlfw_experiment"
DEFAULT_OUT = OUTPUTS / "paper_comparability_audit_v1"
ALPHA = 0.01


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_key(pair: tuple[str, str] | list[str]) -> tuple[str, str]:
    return tuple(sorted(Path(name).name.casefold() for name in pair))


def _survface_scores(out_dir: Path) -> dict[str, Any]:
    assets = locate_survface_assets(ROOT / "research" / "raw" / "survface")
    pos_name, neg_name = detect_survface_tables(assets)
    positives = parse_survface_protocol(read_survface_member(assets, pos_name), pos_name)
    negatives = parse_survface_protocol(read_survface_member(assets, neg_name), neg_name)

    # The official archive contains one repeated negative row. Preserve the raw
    # rows for official scoring, while also checking the project's unique list.
    neg_counts = Counter(pair_key(pair) for pair in negatives)
    duplicate_keys = {key: count for key, count in neg_counts.items() if count > 1}
    current_pairs = read_csv(SURVFACE_DIR / "test_pairs.csv")
    current_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for row in current_pairs:
        key = pair_key((row["reference_path"], row["probe_path"]))
        if key in current_by_key:
            raise ValueError(f"Duplicate pair remains in prepared SurvFace list: {key}")
        current_by_key[key] = row

    source_unique: Counter[tuple[int, tuple[str, str]]] = Counter()
    for label, source_rows in ((1, positives), (0, negatives)):
        for pair in source_rows:
            source_unique[(label, pair_key(pair))] += 1
    source_unique = Counter({key: 1 for key in source_unique})
    current_counter = Counter(
        (int(row["label"]), pair_key((row["reference_path"], row["probe_path"])))
        for row in current_pairs
    )
    if current_counter != source_unique:
        raise ValueError("Prepared SurvFace pairs do not equal unique archive pairs")

    baseline_rows = read_csv(EXPERIMENT / "baselines" / "survface_experiment" / "test_decisions.csv")
    baseline = {row["pair_id"]: row for row in baseline_rows}
    adapter_rows = read_csv(EXPERIMENT / "adapter" / "metric_adapter_decisions.csv")
    adapter = {
        row["pair_id"]: row for row in adapter_rows
        if row["target_dataset"] == "survface_experiment"
        and row["method"] == "metric_adapter"
    }
    global_thresholds = json.loads((EXPERIMENT / "global_thresholds.json").read_text(encoding="utf-8"))
    adapter_thresholds = json.loads(
        (EXPERIMENT / "adapter" / "metric_adapter_thresholds.json").read_text(encoding="utf-8")
    )
    global_t = float(global_thresholds["per_alpha"]["0.01"]["selected_threshold"])
    adapter_t = float(adapter_thresholds["accept_threshold"])

    def score(pair: tuple[str, str], method: str) -> tuple[float, bool, str]:
        row = current_by_key[pair_key(pair)]
        if method == "global":
            decision = baseline[row["pair_id"]]
            return float(decision["score"]), decision["processing_success"] == "1", row["pair_id"]
        decision = adapter[row["pair_id"]]
        return float(decision["probability_same"]), decision["processing_success"] == "1", row["pair_id"]

    fixed_rows: list[dict[str, Any]] = []
    roc_rows: list[dict[str, Any]] = []
    scorer_name = "QMUL-SurvFace/Face_Verification_Evaluation/test_face_verification.m"
    with zipfile.ZipFile(assets.root) as archive:
        scorer_text = archive.read(scorer_name).decode("utf-8", errors="replace")
    required_scorer_markers = {
        "expected_score_vector_size_5320": "5320_by_1 matrix" in scorer_text,
        "distance_score_lower_is_more_similar": "smaller means more similar" in scorer_text,
        "nearest_far_operating_point": "abs(FARs-0.01)" in scorer_text,
        "ten_fold_mean_accuracy": "fold_length = size(pos_pair_scores,1)/10" in scorer_text,
    }
    if not all(required_scorer_markers.values()):
        raise ValueError("Unexpected official SurvFace scorer; review source before proceeding")

    roc_thresholds = np.arange(0.2, 2.0001, 0.001)
    method_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for method, fixed_threshold in (("global", global_t), ("adapter", adapter_t)):
        positives_score = [score(pair, method) for pair in positives]
        negatives_score = [score(pair, method) for pair in negatives]

        def accepted(item: tuple[float, bool, str]) -> bool:
            value, processed, _ = item
            if not processed:
                return False
            return value >= fixed_threshold

        fixed_ta = sum(accepted(item) for item in positives_score)
        fixed_fa_raw = sum(accepted(item) for item in negatives_score)
        unique_negatives = []
        seen: set[tuple[str, str]] = set()
        for pair, item in zip(negatives, negatives_score):
            key = pair_key(pair)
            if key not in seen:
                seen.add(key)
                unique_negatives.append(item)
        fixed_fa_unique = sum(accepted(item) for item in unique_negatives)
        fixed_rows.append({
            "method": method,
            "threshold_source": "frozen QMUL-SurvFace development holdout",
            "threshold": fixed_threshold,
            "genuine_accepts": fixed_ta,
            "genuine_attempts_archive_rows": len(positives),
            "TAR_archive_rows": fixed_ta / len(positives),
            "false_accepts": fixed_fa_raw,
            "impostor_attempts_archive_rows_including_duplicate": len(negatives),
            "FMR_archive_rows_including_duplicate": fixed_fa_raw / len(negatives),
            "impostor_attempts_unique": len(unique_negatives),
            "FMR_unique_pairs": fixed_fa_unique / len(unique_negatives),
            "processing_failures": sum(not item[1] for item in positives_score + negatives_score),
            "note": "Frozen operating point; test labels did not select this threshold.",
        })

        # Official code expects a distance where lower means a match. Cosine
        # distance is 1-cosine; adapter probability is linearly mapped to [0,2]
        # as 2*(1-p) for a monotone, bounded distance scale.
        pos_distance = np.array([
            (1.0 - item[0]) if method == "global" else (2.0 * (1.0 - item[0]))
            for item in positives_score
        ])
        neg_distance = np.array([
            (1.0 - item[0]) if method == "global" else (2.0 * (1.0 - item[0]))
            for item in negatives_score
        ])
        fars = np.array([(neg_distance < threshold).mean() for threshold in roc_thresholds])
        tars = np.array([(pos_distance < threshold).mean() for threshold in roc_thresholds])
        order = np.argsort(fars, kind="stable")
        nearest_idx = int(order[np.argmin(np.abs(fars[order] - ALPHA))])
        feasible = np.flatnonzero(fars <= ALPHA)
        strict_idx = int(feasible[np.argmax(tars[feasible])]) if len(feasible) else -1
        for rule, index in (("released_matlab_nearest_FAR", nearest_idx),
                            ("strict_FAR_at_most_1pct_grid", strict_idx)):
            roc_rows.append({
                "method": method,
                "operating_point_rule": rule,
                "test_distance_threshold": "" if index < 0 else float(roc_thresholds[index]),
                "TAR": "" if index < 0 else float(tars[index]),
                "FMR": "" if index < 0 else float(fars[index]),
                "false_accepts": "" if index < 0 else int(round(fars[index] * len(negatives))),
                "impostor_trials_including_duplicate": len(negatives),
                "note": (
                    "Test-set ROC diagnostic; not the frozen development-calibrated operating point. "
                    "Adapter output is mapped to distance 2*(1-p) for the released [0,2] grid."
                ),
            })

    archive_manifest = json.loads((SURVFACE_DIR / "survface_manifest.json").read_text(encoding="utf-8"))
    if sha256(assets.root) != archive_manifest["source_assets"]["archive_sha256"]:
        raise ValueError("SurvFace archive hash differs from the previously audited manifest")
    protocol_audit = {
        "archive_sha256": sha256(assets.root),
        "official_positive_table": pos_name,
        "official_negative_table": neg_name,
        "positive_rows": len(positives),
        "negative_rows_raw": len(negatives),
        "negative_rows_unique": len(neg_counts),
        "duplicate_negative_pairs": [
            {"pair": list(key), "count": count}
            for key, count in sorted(duplicate_keys.items())
        ],
        "prepared_pairs": len(current_pairs),
        "prepared_matches_unique_archive_rows": current_counter == source_unique,
        "official_matlab_source": scorer_name,
        "official_matlab_source_sha256": hashlib.sha256(scorer_text.encode()).hexdigest(),
        "scorer_checks": required_scorer_markers,
        "interpretation": (
            "Prepared pairs match every unique labeled pair in the released archive. "
            "The released MATLAB scorer expects 5,320 scores per class and therefore "
            "counts the duplicate negative row as a repeated trial. The challenge web "
            "description says one pair per 5,319 test identities, so the release files "
            "and prose differ by one genuine row; report the exact archive/scorer used."
        ),
    }

    write_csv(out_dir / "survface_frozen_threshold_rates.csv", fixed_rows)
    write_csv(out_dir / "survface_official_roc_diagnostic.csv", roc_rows)
    identities = paired_delta._identity_index(OUTPUTS, "survface_experiment")
    baseline_map = paired_delta.load_baseline_accepts(
        EXPERIMENT / "baselines" / "survface_experiment", "global"
    )
    adapter_map = paired_delta.load_adapter_accepts(
        EXPERIMENT / "adapter" / "metric_adapter_decisions.csv", "survface_experiment"
    )
    joined = paired_delta.join(baseline_map, adapter_map, identities)
    duplicate_key = next(iter(duplicate_keys))
    duplicate_pair_id = current_by_key[duplicate_key]["pair_id"]
    duplicate_decision = next(row for row in joined if row.pair_id == duplicate_pair_id)
    archive_weighted = joined + [
        replace(duplicate_decision, pair_id=f"{duplicate_pair_id}__archive_repeat")
    ]
    ci_point, ci_samples, ci_valid = bootstrap_frozen_rates(
        archive_weighted, n_replicates=5000, seed=20261025
    )
    ci_rows: list[dict[str, Any]] = []
    for method_name, sample_key in (("global", "baseline"),
                                    ("adapter", "proposed_metric_adapter")):
        for metric in ("TAR", "FMR"):
            sample = ci_samples[sample_key][metric]
            low, high = np.quantile(sample, [0.025, 0.975])
            ci_rows.append({
                "method": method_name,
                "metric": metric,
                "point_estimate": ci_point[sample_key][metric],
                "ci_low": float(low),
                "ci_high": float(high),
                "ci_level": 0.95,
                "n_pair_rows_including_archive_duplicate": len(archive_weighted),
                "n_identities": len({row.ref_identity for row in archive_weighted} |
                                     {row.probe_identity for row in archive_weighted}),
                "n_replicates": 5000,
                "n_valid": ci_valid,
                "seed": 20261025,
                "note": "Identity-cluster percentile bootstrap of frozen decisions; duplicate negative row weighted as in released archive.",
            })
    write_csv(out_dir / "survface_archive_weighted_rate_ci.csv", ci_rows)
    (out_dir / "survface_protocol_reconciliation.json").write_text(
        json.dumps(protocol_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"protocol": protocol_audit, "fixed": fixed_rows, "roc": roc_rows,
            "archive_weighted_ci": ci_rows}


def _xqlfw_scores(out_dir: Path) -> dict[str, Any]:
    raw_pairs = parse_pairs_file((ROOT / "research" / "raw" / "xqlfw" / "xqlfw_pairs.txt").read_text(encoding="utf-8-sig"))
    pairs = read_csv(XQLFW_DIR / "test_pairs.csv")
    if len(raw_pairs) != len(pairs):
        raise ValueError("XQLFW source protocol and prepared pair count differ")

    def path_identity_index(path: str) -> tuple[str, int] | None:
        normalized = path.replace("\\", "/")
        match = re.search(r"/([^/]+)/\1_(\d+)\.jpg$", normalized)
        return (match.group(1), int(match.group(2))) if match else None

    for index, (source, row) in enumerate(zip(raw_pairs, pairs)):
        if int(row["label"]) != source.label:
            raise ValueError(f"XQLFW label/order mismatch at row {index}")
        if path_identity_index(row["reference_path"]) != (source.identity_a, source.index_a):
            raise ValueError(f"XQLFW reference/order mismatch at row {index}")
        if path_identity_index(row["probe_path"]) != (source.identity_b, source.index_b):
            raise ValueError(f"XQLFW probe/order mismatch at row {index}")

    baseline_rows = read_csv(EXPERIMENT / "baselines" / "xqlfw_experiment" / "test_decisions.csv")
    baseline = {row["pair_id"]: row for row in baseline_rows}
    adapter_rows = read_csv(EXPERIMENT / "adapter" / "metric_adapter_decisions.csv")
    adapter = {
        row["pair_id"]: row for row in adapter_rows
        if row["target_dataset"] == "xqlfw_experiment"
        and row["method"] == "metric_adapter"
    }
    labels = np.array([int(row["label"]) == 1 for row in pairs], dtype=bool)
    thresholds = np.arange(0.0, 2.0, 0.001)
    fold_size = len(pairs) // 10
    if len(pairs) != 6000 or fold_size * 10 != len(pairs):
        raise ValueError("Unexpected XQLFW 10-fold pair layout")

    summaries: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for method in ("global", "adapter"):
        source_decisions = baseline if method == "global" else adapter
        distances: list[float] = []
        processed: list[bool] = []
        for row in pairs:
            decision = source_decisions[row["pair_id"]]
            okay = decision["processing_success"] == "1"
            value = decision["score"] if method == "global" else decision["probability_same"]
            processed.append(okay)
            distances.append(1.0 - float(value) if okay else float("inf"))
        distances_array = np.asarray(distances)
        processed_array = np.asarray(processed, dtype=bool)
        fold_accuracy_scored: list[float] = []
        fold_accuracy_operational: list[float] = []
        for fold in range(10):
            start, end = fold * fold_size, (fold + 1) * fold_size
            test = np.arange(start, end)
            train = np.concatenate((np.arange(0, start), np.arange(end, len(pairs))))
            train = train[processed_array[train]]
            if not len(train):
                raise ValueError(f"No scored XQLFW training pairs in fold {fold + 1}")
            train_correct = np.array([
                np.mean((distances_array[train] < threshold) == labels[train])
                for threshold in thresholds
            ])
            selected = int(np.argmax(train_correct))
            threshold = float(thresholds[selected])
            prediction = distances_array[test] < threshold
            fold_ok = processed_array[test]
            accuracy_all = float(np.mean(prediction == labels[test]))
            accuracy_scored = float(np.mean(prediction[fold_ok] == labels[test][fold_ok]))
            fold_accuracy_scored.append(accuracy_scored)
            fold_accuracy_operational.append(accuracy_all)
            fold_rows.append({
                "method": method,
                "fold": fold + 1,
                "threshold_selected_on_other_9_folds": threshold,
                "accuracy_scored_only": accuracy_scored,
                "accuracy_all_attempts_fail_closed": accuracy_all,
                "processed_pairs": int(fold_ok.sum()),
                "total_pairs": len(test),
                "processing_failures": int((~fold_ok).sum()),
            })
        summaries.append({
            "method": method,
            "accuracy_scored_only_10fold_mean": float(np.mean(fold_accuracy_scored)),
            "accuracy_scored_only_fold_sd": float(np.std(fold_accuracy_scored, ddof=1)),
            "accuracy_all_attempts_fail_closed_10fold_mean": float(np.mean(fold_accuracy_operational)),
            "accuracy_all_attempts_fold_sd": float(np.std(fold_accuracy_operational, ddof=1)),
            "processed_pairs": int(processed_array.sum()),
            "total_pairs": len(pairs),
            "processing_failures": int((~processed_array).sum()),
            "fold_protocol": "released XQLFW order; KFold(10, shuffle=False); thresholds 0..1.999 by 0.001",
            "note": (
                "Retrospective score-level 10-fold accuracy; thresholds are refit per fold on XQLFW. "
                "This is a benchmark-comparability diagnostic, not the SurvFace-calibrated transfer result."
            ),
        })
    write_csv(out_dir / "xqlfw_10fold_accuracy_summary.csv", summaries)
    write_csv(out_dir / "xqlfw_10fold_accuracy_by_fold.csv", fold_rows)
    return {"summaries": summaries, "folds": fold_rows}


def _literature_rows(survface: dict[str, Any], xqlfw: dict[str, Any]) -> list[dict[str, Any]]:
    fixed = {row["method"]: row for row in survface["fixed"]}
    roc = {
        (row["method"], row["operating_point_rule"]): row
        for row in survface["roc"]
    }
    xq = {row["method"]: row for row in xqlfw["summaries"]}
    rows: list[dict[str, Any]] = []

    def add(work: str, method: str, dataset: str, metric: str, result: Any,
            target_data_use: str, comparability: str, note: str, citation: str) -> None:
        rows.append({
            "work": work, "method": method, "dataset": dataset,
            "metric_and_operating_point": metric, "reported_or_recomputed_result": result,
            "target_domain_data_use": target_data_use,
            "comparability": comparability, "interpretation_note": note,
            "primary_source": citation,
        })

    for method, result in (("global", "Global cosine"), ("adapter", "Quality-Aware Metric Adapter")):
        fixed_row = fixed[method]
        add(
            "This project, frozen dev-threshold result", result, "QMUL-SurvFace",
            "TAR at frozen SurvFace-dev threshold; observed FMR",
            f"TAR={fixed_row['TAR_archive_rows']:.4%}; FMR={fixed_row['FMR_archive_rows_including_duplicate']:.4%}",
            f"Backbone frozen; adapter fit on 600 SurvFace train identities; threshold calibrated on separate 600 identities",
            "Primary operational result; not a published TAR@FAR=1% point",
            "FMR is above the 1% target on this test set.",
            "research/outputs/survface_holdout_adapter_split_v1/",
        )
        r = roc[(method, "released_matlab_nearest_FAR")]
        add(
            "This project, test ROC diagnostic", result, "QMUL-SurvFace",
            "TAR at nearest empirical FAR to 1% using released MATLAB grid",
            f"TAR={float(r['TAR']):.4%} at FMR={float(r['FMR']):.4%}",
            "Same fitted adapter/backbone; operating point selected from benchmark test scores",
            "Metric/protocol contextual; threshold is test-selected and not deployable",
            "Do not substitute for the frozen-threshold transfer result.",
            "research/outputs/paper_comparability_audit_v1/survface_official_roc_diagnostic.csv",
        )
    for method, score in (("FAN", "12.94%"), ("DSN", "21.41%"), ("CSRI", "18.09%")):
        marker = "blank in Fine-Tuned column" if method in {"FAN", "DSN"} else "‡ marker in Fine-Tuned column; meaning needs original note check"
        add(
            "Chai et al., CVPR 2023 Table 3", method, "QMUL-SurvFace",
            "TPR@FAR=0.01 (verification)", score,
            marker,
            "Closest published dataset/metric context; not a controlled head-to-head",
            "ResNet-50 table; training recipe, score extraction and duplicate-row handling differ or are not fully aligned.",
            "https://openaccess.thecvf.com/content/CVPR2023/papers/Chai_Recognizability_Embedding_Enhancement_for_Very_Low-Resolution_Face_Recognition_and_Quality_CVPR_2023_paper.pdf",
        )
    for method, value in (("CentreFace", "53.3%"), ("FaceNet", "40.3%"),
                          ("SphereFace", "34.1%"), ("DeepID2", "28.2%"),
                          ("VGGFace", "20.1%")):
        add(
            "QMUL-SurvFace official benchmark table", method, "QMUL-SurvFace",
            "TAR@FAR=1%", value, "Training details not specified in leaderboard row",
            "Context only", "Published benchmark reference; verify model/training provenance before ranking claims.",
            "https://qmul-survface.github.io/benchmark.html",
        )
    for method, value in (("ArcFace", "74.22%"), ("MagFace", "76.95%"),
                          ("FaceTransformer", "87.90%"), ("ST-M1", "90.97%"),
                          ("ST-M2", "90.82%")):
        add(
            "Knoche et al., XQLFW paper Table 2", method, "XQLFW",
            "10-fold verification accuracy", value, "Paper reports cleaned MS1M training for benchmarked models",
            "Benchmark context; different backbone/training; our pipeline has failed pairs",
            "Original XQLFW paper results use accuracy and the released 10-fold pair protocol.",
            "https://arxiv.org/html/2108.10290v3",
        )
    for method in ("global", "adapter"):
        s = xq[method]
        add(
            "This project, released XQLFW 10-fold score diagnostic",
            "Global cosine" if method == "global" else "Quality-Aware Metric Adapter",
            "XQLFW", "10-fold verification accuracy; scored pairs only",
            f"{s['accuracy_scored_only_10fold_mean']:.2%}",
            "Backbone frozen; adapter fitted on SurvFace train identities; thresholds selected inside XQLFW folds",
            "Partial protocol comparability; secondary diagnostic, not cross-domain transfer",
            f"{s['processed_pairs']}/{s['total_pairs']} pairs processed. Thresholds are selected on 9 XQLFW folds for each test fold.",
            "research/outputs/paper_comparability_audit_v1/xqlfw_10fold_accuracy_summary.csv",
        )
    return rows


def run(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.iterdir())
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing audit output: {out_dir}")
    survface = _survface_scores(out_dir)
    xqlfw = _xqlfw_scores(out_dir)
    literature = _literature_rows(survface, xqlfw)
    write_csv(out_dir / "paper_comparison_matrix.csv", literature)

    xqlfw_manifest = json.loads((XQLFW_DIR / "xqlfw_manifest.json").read_text(encoding="utf-8"))
    input_paths = [
        ROOT / "research" / "raw" / "survface" / "QMUL-SurvFace-v1.zip",
        ROOT / "research" / "raw" / "xqlfw" / "xqlfw_pairs.txt",
        ROOT / "research" / "raw" / "xqlfw" / "xqlfw.zip",
        SURVFACE_DIR / "test_pairs.csv",
        XQLFW_DIR / "test_pairs.csv",
        EXPERIMENT / "baselines" / "survface_experiment" / "test_decisions.csv",
        EXPERIMENT / "baselines" / "xqlfw_experiment" / "test_decisions.csv",
        EXPERIMENT / "adapter" / "metric_adapter_decisions.csv",
    ]
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective comparability audit; no fitting, threshold changes, or prior-file edits",
        "survface_protocol": survface["protocol"],
        "survface_frozen_rates": survface["fixed"],
        "survface_test_roc_diagnostics": survface["roc"],
        "survface_archive_weighted_rate_ci": survface["archive_weighted_ci"],
        "xqlfw_score_level_10fold": xqlfw["summaries"],
        "xqlfw_source_pair_file_sha256": xqlfw_manifest["source_assets"]["pairs_file_sha256"],
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "caveat": (
            "Benchmark outcomes were previously inspected. ROC operating points and XQLFW fold thresholds "
            "are secondary, retrospective diagnostics; neither restores blind-test status."
        ),
    }
    (out_dir / "paper_comparability_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = run(args.out_dir)
    print(json.dumps({
        "output_dir": str(args.out_dir),
        "survface_duplicate_rows": result["survface_protocol"]["duplicate_negative_pairs"],
        "survface_roc": result["survface_test_roc_diagnostics"],
        "xqlfw_10fold": result["xqlfw_score_level_10fold"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
