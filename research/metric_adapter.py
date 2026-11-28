"""Quality-aware metric adapter as an additive fourth method.

This module trains a small supervised adapter from frozen experiment artefacts.
Unlike ``learned_adapter.py``, it does not only reuse the final cosine score:
it joins each score row back to the reference/probe embeddings and learns from
compact pair-embedding statistics plus observable probe-quality features.

The experiment is intentionally additive.  It reads ``*_scores.csv``,
``*_image_features.csv``, and ``*_embeddings.npy`` artefacts, then writes its
own outputs under a separate directory without changing locked baseline files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import Trial, assert_no_test_data, select_threshold  # noqa: E402

CODE_VERSION = "metric_adapter.py/1.3.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_TARGETS = (
    "main_experiment",
    "xqlfw_experiment",
    "survface_experiment",
)

QUALITY_SPECS = [
    ("probe_blur_score", "log1p"),
    ("probe_brightness", "raw"),
    ("probe_contrast", "raw"),
    ("probe_face_area", "log1p"),
    ("probe_det_score", "raw"),
]

PAIR_FEATURE_SPECS = [
    ("similarity_score", "raw"),
    ("embedding_l2_distance", "raw"),
    ("embedding_abs_diff_mean", "raw"),
    ("embedding_abs_diff_std", "raw"),
    ("embedding_abs_diff_max", "raw"),
    ("embedding_product_mean", "raw"),
    ("embedding_product_std", "raw"),
    ("similarity_x_log_blur", "raw"),
    ("similarity_x_log_face_area", "raw"),
    ("similarity_x_det_score", "raw"),
    ("l2_x_log_blur", "raw"),
    ("l2_x_log_face_area", "raw"),
    ("l2_x_det_score", "raw"),
    *QUALITY_SPECS,
]

# SurvFace's no-detect calibration pipeline cannot produce face area or detector
# confidence. Keep those measurements and their interactions out of both fit
# and inference so every target uses the exact schema supported by development.
UNSUPPORTED_WITH_SURVFACE_NO_DETECT = {
    "similarity_x_log_face_area",
    "similarity_x_det_score",
    "l2_x_log_face_area",
    "l2_x_det_score",
    "probe_face_area",
    "probe_det_score",
}
FEATURE_PROFILES = {
    "legacy_full_18": PAIR_FEATURE_SPECS,
    "survface_supported_12": [
        spec for spec in PAIR_FEATURE_SPECS
        if spec[0] not in UNSUPPORTED_WITH_SURVFACE_NO_DETECT
    ],
}
DEFAULT_FEATURE_SPECS = FEATURE_PROFILES["survface_supported_12"]

METRIC_FIELDS = [
    "method", "calibration_source", "target_dataset", "condition",
    "evaluation_mode", "alpha", "beta", "observed_FMR", "observed_FNMR",
    "observed_TAR", "coverage", "inconclusive_rate", "false_matches",
    "false_non_matches", "true_accepts", "genuine_trials", "impostor_trials",
    "decided_genuine_trials", "decided_impostor_trials",
    "processing_failures_genuine", "processing_failures_impostor",
    "meets_alpha_on_decided", "threshold_source", "note",
]

SWEEP_FIELDS = [
    "method", "calibration_source", "target_dataset", "target_coverage",
    "evaluation_mode", "alpha", "accept_threshold", "margin_cutoff",
    "observed_FMR", "observed_FNMR", "observed_TAR", "coverage",
    "inconclusive_rate", "false_matches", "false_non_matches", "true_accepts",
    "genuine_trials", "impostor_trials", "decided_genuine_trials",
    "decided_impostor_trials", "meets_alpha_on_decided", "note",
]

DECISION_FIELDS = [
    "target_dataset", "method", "pair_id", "condition", "label",
    "probability_same", "decision", "calibration_threshold",
    "accept_threshold", "reject_threshold", "processing_success",
    "score", "embedding_l2_distance", "embedding_abs_diff_mean",
    "embedding_abs_diff_std", "embedding_abs_diff_max",
    "embedding_product_mean", "embedding_product_std",
    "similarity_x_log_blur", "similarity_x_log_face_area",
    "similarity_x_det_score", "l2_x_log_blur", "l2_x_log_face_area",
    "l2_x_det_score",
    *[name for name, _ in QUALITY_SPECS],
]


class MetricAdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class MetricRow:
    pair_id: str
    split: str
    condition: str
    label: int
    score: float
    processed: bool
    ref_identity: str
    probe_identity: str
    features: dict[str, float]


@dataclass
class EmbeddingBundle:
    embeddings: np.ndarray
    index_by_feature_id: dict[str, int]

    def get(self, feature_id: str) -> np.ndarray | None:
        idx = self.index_by_feature_id.get(feature_id)
        if idx is None:
            return None
        return self.embeddings[idx]


@dataclass
class MetricPreprocessor:
    feature_names: list[str]
    transforms: dict[str, str]
    medians: dict[str, float]
    means: list[float]
    scales: list[float]

    def to_matrix(self, rows: Sequence[MetricRow]) -> np.ndarray:
        cols: list[list[float]] = []
        for name in self.feature_names:
            vals: list[float] = []
            for r in rows:
                v = r.features.get(name, float("nan"))
                if math.isnan(v):
                    v = self.medians[name]
                if self.transforms[name] == "log1p":
                    v = math.log1p(max(v, 0.0))
                vals.append(float(v))
            cols.append(vals)
        x = np.asarray(cols, dtype=np.float64).T
        return (x - np.asarray(self.means)) / np.asarray(self.scales)


@dataclass
class MetricAdapter:
    weights: list[float]
    intercept: float
    preprocessor: MetricPreprocessor
    train_loss: float
    iterations: int
    class_weight_positive: float
    class_weight_negative: float

    def predict_proba(self, rows: Sequence[MetricRow]) -> np.ndarray:
        x = self.preprocessor.to_matrix(rows)
        z = x @ np.asarray(self.weights, dtype=np.float64) + self.intercept
        z = np.clip(z, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model_type"] = "logistic_regression"
        d["output"] = "probability_same_person"
        d["uses_condition_label"] = False
        d["feature_family"] = "compact pair-embedding statistics plus probe image quality"
        return d


def _float(v: str | None) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def load_embedding_bundle(directory: Path, split: str) -> EmbeddingBundle:
    features_csv = directory / f"{split}_image_features.csv"
    embeddings_path = directory / f"{split}_embeddings.npy"
    if not features_csv.is_file():
        raise MetricAdapterError(f"{features_csv} not found")
    if not embeddings_path.is_file():
        raise MetricAdapterError(f"{embeddings_path} not found")

    embeddings = np.load(embeddings_path)
    index_by_feature_id: dict[str, int] = {}
    with features_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("processing_success") != "1":
                continue
            feature_id = row.get("feature_id", "")
            index = row.get("embedding_index", "")
            if not feature_id or index == "":
                continue
            idx = int(index)
            if idx < 0 or idx >= len(embeddings):
                raise MetricAdapterError(
                    f"embedding_index {idx} out of range for {embeddings_path}"
                )
            index_by_feature_id[feature_id] = idx
    return EmbeddingBundle(embeddings=np.asarray(embeddings, dtype=np.float64),
                           index_by_feature_id=index_by_feature_id)


def _pair_embedding_features(ref: np.ndarray, probe: np.ndarray) -> dict[str, float]:
    ref = np.asarray(ref, dtype=np.float64)
    probe = np.asarray(probe, dtype=np.float64)
    diff = np.abs(ref - probe)
    prod = ref * probe
    return {
        "embedding_l2_distance": float(np.linalg.norm(ref - probe)),
        "embedding_abs_diff_mean": float(np.mean(diff)),
        "embedding_abs_diff_std": float(np.std(diff)),
        "embedding_abs_diff_max": float(np.max(diff)),
        "embedding_product_mean": float(np.mean(prod)),
        "embedding_product_std": float(np.std(prod)),
    }


def _add_quality_interactions(features: dict[str, float]) -> None:
    score = features.get("similarity_score", float("nan"))
    l2 = features.get("embedding_l2_distance", float("nan"))
    blur = features.get("probe_blur_score", float("nan"))
    area = features.get("probe_face_area", float("nan"))
    det = features.get("probe_det_score", float("nan"))
    log_blur = math.log1p(max(blur, 0.0)) if not math.isnan(blur) else float("nan")
    log_area = math.log1p(max(area, 0.0)) if not math.isnan(area) else float("nan")
    features["similarity_x_log_blur"] = score * log_blur
    features["similarity_x_log_face_area"] = score * log_area
    features["similarity_x_det_score"] = score * det
    features["l2_x_log_blur"] = l2 * log_blur
    features["l2_x_log_face_area"] = l2 * log_area
    features["l2_x_det_score"] = l2 * det


def load_metric_rows(directory: Path, split: str, *,
                    split_override: str | None = None) -> list[MetricRow]:
    scores_csv = directory / f"{split}_scores.csv"
    if not scores_csv.is_file():
        raise MetricAdapterError(f"{scores_csv} not found")
    bundle = load_embedding_bundle(directory, split)
    rows: list[MetricRow] = []
    with scores_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            processed = r.get("processing_success") == "1"
            score = _float(r.get("similarity_score")) if processed else float("nan")
            features = {name: _float(r.get(name)) for name, _ in QUALITY_SPECS}
            features["similarity_score"] = score

            ref = bundle.get(r.get("reference_feature_id", ""))
            probe = bundle.get(r.get("probe_feature_id", ""))
            if processed and ref is not None and probe is not None:
                features.update(_pair_embedding_features(ref, probe))
                _add_quality_interactions(features)
            else:
                processed = False
                for name, _ in PAIR_FEATURE_SPECS:
                    features.setdefault(name, float("nan"))

            rows.append(MetricRow(
                pair_id=r["pair_id"],
                split=split_override or r.get("split", split),
                condition=r.get("condition", "unknown"),
                label=int(r["label"]),
                score=score,
                processed=processed,
                ref_identity=r.get("reference_identity", ""),
                probe_identity=r.get("probe_identity", ""),
                features=features,
            ))
    return rows


def _row_identities(rows: Sequence[MetricRow]) -> set[str]:
    return {identity for r in rows
            for identity in (r.ref_identity, r.probe_identity) if identity}


def _identity_digest(identities: set[str]) -> str:
    payload = "\n".join(sorted(identities)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fit_preprocessor(
        rows: Sequence[MetricRow],
        feature_specs: Sequence[tuple[str, str]] = DEFAULT_FEATURE_SPECS,
) -> MetricPreprocessor:
    usable = [r for r in rows if r.processed and not math.isnan(r.score)]
    if not usable:
        raise MetricAdapterError("no usable processed development rows")

    feature_names = [name for name, _ in feature_specs]
    transforms = {name: kind for name, kind in feature_specs}
    medians: dict[str, float] = {}
    raw_cols: list[list[float]] = []
    for name in feature_names:
        vals = [r.features.get(name, float("nan")) for r in usable]
        finite = np.asarray([v for v in vals if not math.isnan(v)], dtype=np.float64)
        med = float(np.median(finite)) if finite.size else 0.0
        medians[name] = med

        col: list[float] = []
        for r in usable:
            v = r.features.get(name, float("nan"))
            if math.isnan(v):
                v = med
            if transforms[name] == "log1p":
                v = math.log1p(max(v, 0.0))
            col.append(float(v))
        raw_cols.append(col)

    x = np.asarray(raw_cols, dtype=np.float64).T
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[scales < 1e-8] = 1.0
    return MetricPreprocessor(feature_names, transforms, medians,
                              [float(v) for v in means],
                              [float(v) for v in scales])


def fit_metric_adapter(dev_rows: Sequence[MetricRow], *, lr: float = 0.05,
                       l2: float = 1e-3, max_iter: int = 1600,
                       seed: int = 20260727,
                       feature_specs: Sequence[tuple[str, str]] = DEFAULT_FEATURE_SPECS,
                       ) -> MetricAdapter:
    trials = [Trial(r.pair_id, r.label, r.score, r.condition,
                    r.features.get("probe_blur_score", float("nan")),
                    r.ref_identity, r.probe_identity, r.processed, r.split)
              for r in dev_rows]
    assert_no_test_data(trials, "metric_adapter.fit_metric_adapter")

    usable = [r for r in dev_rows if r.processed and not math.isnan(r.score)]
    if not usable:
        raise MetricAdapterError("no usable processed development rows")
    y = np.asarray([r.label for r in usable], dtype=np.float64)
    if len(set(y.tolist())) != 2:
        raise MetricAdapterError("development rows must contain both classes")

    pre = _fit_preprocessor(usable, feature_specs)
    x = pre.to_matrix(usable)
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01, size=x.shape[1])
    b = float(math.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))

    n_pos = float(y.sum())
    n_neg = float(y.size - y.sum())
    pos_w = y.size / (2.0 * max(n_pos, 1.0))
    neg_w = y.size / (2.0 * max(n_neg, 1.0))
    sample_weights = np.where(y == 1.0, pos_w, neg_w)

    for _ in range(max_iter):
        z = np.clip(x @ w + b, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sample_weights
        grad_w = (x.T @ err) / y.size + l2 * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b

    z = np.clip(x @ w + b, -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(-z))
    eps = 1e-12
    loss = float(np.mean(sample_weights * (-(y * np.log(p + eps) +
                                             (1.0 - y) * np.log(1.0 - p + eps)))))
    loss += float(0.5 * l2 * np.dot(w, w))
    return MetricAdapter([float(v) for v in w], float(b), pre, loss,
                         max_iter, float(pos_w), float(neg_w))


def _prob_trials(rows: Sequence[MetricRow], probs: np.ndarray, split: str) -> list[Trial]:
    return [
        Trial(
            pair_id=r.pair_id,
            label=r.label,
            score=float(p) if r.processed else float("nan"),
            condition=r.condition,
            quality=r.features.get("probe_blur_score", float("nan")),
            ref_identity=r.ref_identity,
            probe_identity=r.probe_identity,
            processed=r.processed,
            split=split,
        )
        for r, p in zip(rows, probs)
    ]


def calibrate_metric_adapter(dev_rows: Sequence[MetricRow], adapter: MetricAdapter,
                             *, alpha: float = 0.01, beta: float = 0.05,
                             end_to_end: bool = True) -> dict[str, Any]:
    probs = adapter.predict_proba(dev_rows)
    trials = _prob_trials(dev_rows, probs, "dev")
    selected = select_threshold(trials, alpha, end_to_end=end_to_end)

    genuine = np.asarray([p for r, p in zip(dev_rows, probs)
                          if r.label == 1 and r.processed and not math.isnan(p)],
                         dtype=np.float64)
    reject_threshold = 0.0 if genuine.size == 0 else float(np.quantile(genuine, beta, method="linear"))
    accept_threshold = float(selected["selected_threshold"])
    if reject_threshold > accept_threshold:
        reject_threshold = accept_threshold

    return {
        "strategy": "quality_aware_metric_adapter",
        "alpha": alpha,
        "beta": beta,
        "accept_threshold": accept_threshold,
        "reject_threshold": reject_threshold,
        "development_FMR": selected["development_FMR"],
        "development_FNMR": selected["development_FNMR"],
        "development_TAR": selected["development_TAR"],
        "selective_policy": (
            "metric_adapter uses accept_threshold as a forced-decision threshold. "
            "metric_selective accepts above accept_threshold, rejects below "
            "reject_threshold, and marks the middle as inconclusive; coverage is "
            "part of the result."
        ),
        "features": adapter.preprocessor.feature_names,
    }


def _coverage_margin_cutoffs(dev_rows: Sequence[MetricRow], probs: np.ndarray,
                             accept_threshold: float,
                             levels: Sequence[float]) -> dict[float, float]:
    margins = np.asarray([
        abs(float(p) - accept_threshold)
        for r, p in zip(dev_rows, probs)
        if r.processed and not math.isnan(float(p))
    ], dtype=np.float64)
    if margins.size == 0:
        raise MetricAdapterError("no processed development rows for coverage sweep")

    cutoffs: dict[float, float] = {}
    for level in levels:
        c = min(max(float(level), 0.0), 1.0)
        if c >= 1.0:
            cutoffs[c] = -1.0
        elif c <= 0.0:
            cutoffs[c] = float("inf")
        else:
            cutoffs[c] = float(np.quantile(margins, 1.0 - c, method="linear"))
    return cutoffs


def _metric_for(rows: Sequence[MetricRow], probs: np.ndarray, *, method: str,
                calibration_source: str, target: str, condition: str,
                alpha: float, beta: float, threshold: float,
                reject_threshold: float | None,
                end_to_end: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    subset = list(rows) if condition == "POOLED" else [r for r in rows if r.condition == condition]
    prob_by_id = {id(r): float(p) for r, p in zip(rows, probs)}
    gen = [r for r in subset if r.label == 1]
    imp = [r for r in subset if r.label == 0]
    gen_fail = sum(1 for r in gen if not r.processed)
    imp_fail = sum(1 for r in imp if not r.processed)
    imp_ok = [r for r in imp if r.processed and not math.isnan(prob_by_id.get(id(r), float("nan")))]
    gen_used = gen if end_to_end else [r for r in gen if r.processed]

    def decide(r: MetricRow) -> str:
        if not r.processed:
            return "reject" if method == "metric_adapter" else "inconclusive"
        p = prob_by_id[id(r)]
        if method == "metric_selective":
            assert reject_threshold is not None
            if p >= threshold:
                return "accept"
            if p < reject_threshold:
                return "reject"
            return "inconclusive"
        return "accept" if p >= threshold else "reject"

    decisions: list[dict[str, Any]] = []
    for r in subset:
        p = prob_by_id.get(id(r), float("nan"))
        d = decide(r)
        decisions.append({
            "target_dataset": target,
            "method": method,
            "pair_id": r.pair_id,
            "condition": r.condition,
            "label": r.label,
            "probability_same": "" if math.isnan(p) else round(p, 8),
            "decision": d,
            "calibration_threshold": round(threshold, 8),
            "accept_threshold": round(threshold, 8),
            "reject_threshold": "" if reject_threshold is None else round(reject_threshold, 8),
            "processing_success": int(r.processed),
            "score": "" if math.isnan(r.score) else round(r.score, 8),
            **{
                name: ("" if math.isnan(r.features.get(name, float("nan")))
                       else round(r.features[name], 8))
                for name, _ in PAIR_FEATURE_SPECS
                if name != "similarity_score"
            },
        })

    decided_imp = [r for r in imp_ok if decide(r) != "inconclusive"]
    decided_gen = [r for r in gen_used if decide(r) != "inconclusive"]
    fm = sum(1 for r in imp_ok if decide(r) == "accept")
    fnm = sum(1 for r in gen_used if decide(r) == "reject")
    ta = sum(1 for r in gen_used if decide(r) == "accept")
    fmr = fm / len(imp_ok) if imp_ok else float("nan")
    fnmr = fnm / len(gen_used) if gen_used else float("nan")
    # TAR shares FNMR's denominator; with an inconclusive outcome it is not 1-FNMR.
    tar = ta / len(gen_used) if gen_used else float("nan")
    eligible = len(imp_ok) + len(gen_used)
    decided = len(decided_imp) + len(decided_gen)
    coverage = decided / eligible if eligible else float("nan")

    metric = {
        "method": method,
        "calibration_source": calibration_source,
        "target_dataset": target,
        "condition": condition,
        "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
        "alpha": alpha,
        "beta": beta if method == "metric_selective" else "",
        "observed_FMR": round(fmr, 8) if not math.isnan(fmr) else "",
        "observed_FNMR": round(fnmr, 8) if not math.isnan(fnmr) else "",
        "observed_TAR": round(tar, 8) if not math.isnan(tar) else "",
        "coverage": round(coverage, 8) if not math.isnan(coverage) else "",
        "inconclusive_rate": round(1.0 - coverage, 8) if not math.isnan(coverage) else "",
        "false_matches": fm,
        "false_non_matches": fnm,
        "true_accepts": ta,
        "genuine_trials": len(gen_used),
        "impostor_trials": len(imp_ok),
        "decided_genuine_trials": len(decided_gen),
        "decided_impostor_trials": len(decided_imp),
        "processing_failures_genuine": gen_fail,
        "processing_failures_impostor": imp_fail,
        "meets_alpha_on_decided": (not math.isnan(fmr)) and fmr <= alpha,
        "threshold_source": "metric_adapter_thresholds.json",
        "note": ("forced decision from adapted embedding-quality probability"
                 if method == "metric_adapter"
                 else "selective method; inconclusive is a non-decision and must be read with coverage"),
    }
    return metric, decisions


def evaluate_targets(adapter: MetricAdapter, calibration: dict[str, Any],
                     targets: dict[str, Sequence[MetricRow]], *,
                     calibration_source: str, alpha: float, beta: float,
                     end_to_end: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for label, rows in targets.items():
        probs = adapter.predict_proba(rows)
        conditions = sorted({r.condition for r in rows})
        for method in ("metric_adapter", "metric_selective"):
            for cond in [*conditions, "POOLED"]:
                m, d = _metric_for(
                    rows, probs, method=method,
                    calibration_source=calibration_source, target=label,
                    condition=cond, alpha=alpha, beta=beta,
                    threshold=float(calibration["accept_threshold"]),
                    reject_threshold=(float(calibration["reject_threshold"])
                                      if method == "metric_selective" else None),
                    end_to_end=end_to_end,
                )
                metrics.append(m)
                if cond == "POOLED":
                    decisions.extend(d)
    return metrics, decisions


def _coverage_sweep_metric(rows: Sequence[MetricRow], probs: np.ndarray, *,
                           calibration_source: str, target: str,
                           target_coverage: float, alpha: float,
                           accept_threshold: float, margin_cutoff: float,
                           end_to_end: bool) -> dict[str, Any]:
    prob_by_id = {id(r): float(p) for r, p in zip(rows, probs)}
    gen = [r for r in rows if r.label == 1]
    imp = [r for r in rows if r.label == 0]
    imp_ok = [r for r in imp if r.processed and not math.isnan(prob_by_id.get(id(r), float("nan")))]
    gen_used = gen if end_to_end else [
        r for r in gen if r.processed and not math.isnan(prob_by_id.get(id(r), float("nan")))
    ]

    def decide(r: MetricRow) -> str:
        if not r.processed:
            return "reject" if target_coverage >= 1.0 else "inconclusive"
        p = prob_by_id[id(r)]
        if abs(p - accept_threshold) < margin_cutoff:
            return "inconclusive"
        return "accept" if p >= accept_threshold else "reject"

    decided_imp = [r for r in imp_ok if decide(r) != "inconclusive"]
    decided_gen = [r for r in gen_used if decide(r) != "inconclusive"]
    fm = sum(1 for r in imp_ok if decide(r) == "accept")
    fnm = sum(1 for r in gen_used if decide(r) == "reject")
    ta = sum(1 for r in gen_used if decide(r) == "accept")
    fmr = fm / len(imp_ok) if imp_ok else float("nan")
    fnmr = fnm / len(gen_used) if gen_used else float("nan")
    tar = ta / len(gen_used) if gen_used else float("nan")
    eligible = len(imp_ok) + len(gen_used)
    decided = len(decided_imp) + len(decided_gen)
    coverage = decided / eligible if eligible else float("nan")
    return {
        "method": "metric_selective_coverage",
        "calibration_source": calibration_source,
        "target_dataset": target,
        "target_coverage": round(target_coverage, 4),
        "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
        "alpha": alpha,
        "accept_threshold": round(accept_threshold, 8),
        "margin_cutoff": round(margin_cutoff, 8) if math.isfinite(margin_cutoff) else margin_cutoff,
        "observed_FMR": round(fmr, 8) if not math.isnan(fmr) else "",
        "observed_FNMR": round(fnmr, 8) if not math.isnan(fnmr) else "",
        "observed_TAR": round(tar, 8) if not math.isnan(tar) else "",
        "coverage": round(coverage, 8) if not math.isnan(coverage) else "",
        "inconclusive_rate": round(1.0 - coverage, 8) if not math.isnan(coverage) else "",
        "false_matches": fm,
        "false_non_matches": fnm,
        "true_accepts": ta,
        "genuine_trials": len(gen_used),
        "impostor_trials": len(imp_ok),
        "decided_genuine_trials": len(decided_gen),
        "decided_impostor_trials": len(decided_imp),
        "meets_alpha_on_decided": (not math.isnan(fmr)) and fmr <= alpha,
        "note": (
            "coverage-controlled selective evaluation; inconclusive rows are "
            "non-decisions and must be interpreted with coverage"
        ),
    }


def evaluate_coverage_sweep(adapter: MetricAdapter, calibration: dict[str, Any],
                            dev_rows: Sequence[MetricRow],
                            targets: dict[str, Sequence[MetricRow]], *,
                            calibration_source: str, alpha: float,
                            coverage_levels: Sequence[float],
                            end_to_end: bool = True) -> list[dict[str, Any]]:
    dev_probs = adapter.predict_proba(dev_rows)
    accept_threshold = float(calibration["accept_threshold"])
    cutoffs = _coverage_margin_cutoffs(dev_rows, dev_probs, accept_threshold, coverage_levels)
    rows: list[dict[str, Any]] = []
    for label, target_rows in targets.items():
        probs = adapter.predict_proba(target_rows)
        for target_coverage, cutoff in cutoffs.items():
            rows.append(_coverage_sweep_metric(
                target_rows, probs, calibration_source=calibration_source,
                target=label, target_coverage=target_coverage, alpha=alpha,
                accept_threshold=accept_threshold, margin_cutoff=cutoff,
                end_to_end=end_to_end,
            ))
    return rows


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _baseline_rows(outputs: Path, target_dirs: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d in target_dirs:
        f = outputs / d / "test_metrics.csv"
        if not f.is_file():
            continue
        with f.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r["dataset"] = d
                r["target_dataset"] = d
                rows.append(r)
    return rows


def _render_html(out: Path, metrics: Sequence[dict[str, Any]],
                 baseline: Sequence[dict[str, Any]],
                 sweep: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        if v == "" or v is None:
            return ""
        return f"{float(v) * 100:.2f}%"

    pooled = [m for m in metrics if m["condition"] == "POOLED"
              and m["evaluation_mode"] == "end_to_end"]
    base = [b for b in baseline if b.get("condition") == "POOLED"
            and b.get("evaluation_mode") == "end_to_end"]
    rows: list[dict[str, Any]] = []
    for b in base:
        rows.append({
            "target_dataset": b["dataset"],
            "method": b["strategy"],
            "observed_FMR": b["observed_FMR"],
            "observed_FNMR": b["observed_FNMR"],
            "coverage": 1.0,
            "inconclusive_rate": 0.0,
            "meets_alpha_on_decided": b["meets_alpha_on_test"],
            "note": "locked baseline",
        })
    rows.extend(pooled)

    html = [
        "<!doctype html><meta charset='utf-8'><title>Metric Adapter Report</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>Method 4: Quality-Aware Metric Adapter</h1>",
        "<p>ผลนี้เป็น add-on experiment จาก embedding คู่ภาพ + คุณภาพภาพ probe "
        "อ่าน artefacts เดิมแบบ read-only และเขียนผลแยกจาก baseline</p>",
        "<table><thead><tr><th>Dataset</th><th>Method</th><th>FMR</th>"
        "<th>FNMR</th><th>Coverage</th><th>Inconclusive</th><th>คุม FMR≤1%</th>"
        "<th>หมายเหตุ</th></tr></thead><tbody>",
    ]
    for r in rows:
        ok = str(r["meets_alpha_on_decided"]).lower() == "true"
        html.append(
            f"<tr><td>{r['target_dataset']}</td><td>{r['method']}</td>"
            f"<td>{pct(r['observed_FMR'])}</td><td>{pct(r['observed_FNMR'])}</td>"
            f"<td>{pct(r.get('coverage', 1.0))}</td>"
            f"<td>{pct(r.get('inconclusive_rate', 0.0))}</td>"
            f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td>"
            f"<td class=note>{r.get('note', '')}</td></tr>"
        )
    html.append("</tbody></table>")
    html.append("<p class=note>metric_selective ต้องอ่านคู่กับ coverage เพราะบางคู่ถูกส่งเป็น inconclusive</p>")
    if sweep:
        html.append("<h2>Coverage-Controlled Sweep</h2>")
        html.append(
            "<p>ตารางนี้ใช้ threshold เดียวกัน แต่เปลี่ยนระดับ coverage "
            "เพื่อวัด trade-off ระหว่าง error กับจำนวนคู่ที่ระบบยอมตัดสินใจ</p>"
        )
        html.append(
            "<table><thead><tr><th>Dataset</th><th>Target coverage</th>"
            "<th>Actual coverage</th><th>FMR</th><th>FNMR</th><th>Inconclusive</th>"
            "<th>คุม FMR≤1%</th></tr></thead><tbody>"
        )
        for r in sweep:
            ok = str(r["meets_alpha_on_decided"]).lower() == "true"
            html.append(
                f"<tr><td>{r['target_dataset']}</td>"
                f"<td>{pct(r['target_coverage'])}</td>"
                f"<td>{pct(r['coverage'])}</td>"
                f"<td>{pct(r['observed_FMR'])}</td>"
                f"<td>{pct(r['observed_FNMR'])}</td>"
                f"<td>{pct(r['inconclusive_rate'])}</td>"
                f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td></tr>"
            )
        html.append("</tbody></table>")
    out.write_text("\n".join(html), encoding="utf-8")


def run(train_dir: Path, target_dirs: Sequence[str], out_dir: Path, *,
        outputs: Path = OUTPUTS, alpha: float = 0.01, beta: float = 0.05,
        lr: float = 0.05, l2: float = 1e-3, max_iter: int = 1600,
        seed: int = 20260727,
        feature_profile: str = "survface_supported_12",
        calibration_dir: Path | None = None,
        calibration_split: str | None = None,
        coverage_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0)) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if feature_profile not in FEATURE_PROFILES:
        raise MetricAdapterError(f"unknown feature profile: {feature_profile}")
    feature_specs = FEATURE_PROFILES[feature_profile]
    fit_rows = load_metric_rows(train_dir, "dev")
    if calibration_dir is None and calibration_split is None:
        # Backward-compatible path for existing callers. New reported runs
        # should pass an explicitly identity-disjoint calibration partition.
        calibration_dir = train_dir
        calibration_split = "dev"
        calibration_rows = fit_rows
        calibration_partition_mode = "same-partition legacy mode"
    elif calibration_dir is None or calibration_split is None:
        raise MetricAdapterError(
            "--calibration-dir and --calibration-split must be supplied together"
        )
    else:
        calibration_rows = load_metric_rows(
            calibration_dir, calibration_split, split_override="dev")
        fit_ids = _row_identities(fit_rows)
        calibration_ids = _row_identities(calibration_rows)
        overlap = fit_ids & calibration_ids
        if overlap:
            raise MetricAdapterError(
                "fit and threshold-calibration identities must be disjoint; "
                f"found {len(overlap)} overlapping identities"
            )
        calibration_partition_mode = "identity-disjoint"

    fit_ids = _row_identities(fit_rows)
    calibration_ids = _row_identities(calibration_rows)
    adapter = fit_metric_adapter(fit_rows, lr=lr, l2=l2, max_iter=max_iter, seed=seed,
                                 feature_specs=feature_specs)
    calibration = calibrate_metric_adapter(
        calibration_rows, adapter, alpha=alpha, beta=beta)

    targets = {d: load_metric_rows(outputs / d, "test") for d in target_dirs}
    metrics, decisions = evaluate_targets(
        adapter, calibration, targets, calibration_source=train_dir.name,
        alpha=alpha, beta=beta,
    )
    sweep = evaluate_coverage_sweep(
        adapter, calibration, calibration_rows, targets,
        calibration_source=train_dir.name,
        alpha=alpha, coverage_levels=coverage_levels,
    )

    _write_csv(out_dir / "metric_adapter_metrics.csv", metrics, METRIC_FIELDS)
    _write_csv(out_dir / "metric_adapter_decisions.csv", decisions, DECISION_FIELDS)
    _write_csv(out_dir / "coverage_sweep_metrics.csv", sweep, SWEEP_FIELDS)
    (out_dir / "metric_adapter_model.json").write_text(
        json.dumps(adapter.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "metric_adapter_thresholds.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    baseline = _baseline_rows(outputs, target_dirs)
    _render_html(out_dir / "metric_adapter_report.html", metrics, baseline, sweep)

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive method-4 experiment; no main artefact overwritten",
        "train_dir": str(train_dir),
        "fit_split": "dev",
        "fit_pair_rows": len(fit_rows),
        "fit_identity_count": len(fit_ids),
        "fit_identity_sha256": _identity_digest(fit_ids),
        "calibration_dir": str(calibration_dir),
        "calibration_split": calibration_split,
        "calibration_pair_rows": len(calibration_rows),
        "calibration_identity_count": len(calibration_ids),
        "calibration_identity_sha256": _identity_digest(calibration_ids),
        "fit_calibration_identity_overlap": len(fit_ids & calibration_ids),
        "calibration_partition_mode": calibration_partition_mode,
        "target_dirs": list(target_dirs),
        "alpha": alpha,
        "beta": beta,
        "model": "logistic regression over compact pair-embedding statistics and observable quality features",
        "feature_profile": feature_profile,
        "feature_names": [name for name, _ in feature_specs],
        "excluded_features": sorted(
            set(name for name, _ in PAIR_FEATURE_SPECS)
            - set(name for name, _ in feature_specs)
        ),
        "uses_condition_label": False,
        "outputs": [
            "metric_adapter_model.json",
            "metric_adapter_thresholds.json",
            "metric_adapter_metrics.csv",
            "metric_adapter_decisions.csv",
            "coverage_sweep_metrics.csv",
            "metric_adapter_report.html",
            "metric_adapter_manifest.json",
        ],
    }
    (out_dir / "metric_adapter_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--train-dir", type=Path, default=OUTPUTS / "main_experiment")
    parser.add_argument("--calibration-dir", type=Path, default=None,
                        help="directory containing the identity-disjoint threshold-calibration split")
    parser.add_argument("--calibration-split", choices=("dev", "test"), default=None,
                        help="split in --calibration-dir used only to select adapter thresholds")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS / "metric_adapter_lfw")
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS),
                        help="comma-separated output directories to evaluate")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.05,
                        help="selective reject-side FNMR budget on development genuine scores")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--feature-profile", choices=sorted(FEATURE_PROFILES),
                        default="survface_supported_12",
                        help=("feature schema to fit and use consistently at inference; "
                              "the default omits features unavailable in SurvFace no-detect "
                              "calibration, while legacy_full_18 retains all candidates"))
    parser.add_argument("--coverage-levels", default="0.2,0.4,0.6,0.8,1.0",
                        help="comma-separated target coverage levels for selective sweep")
    args = parser.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    coverage_levels = [float(x.strip()) for x in args.coverage_levels.split(",") if x.strip()]
    manifest = run(args.train_dir, targets, args.out_dir, outputs=args.outputs,
                   alpha=args.alpha, beta=args.beta, lr=args.lr, l2=args.l2,
                   max_iter=args.max_iter, seed=args.seed,
                   feature_profile=args.feature_profile,
                   calibration_dir=args.calibration_dir,
                   calibration_split=args.calibration_split,
                   coverage_levels=coverage_levels)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
