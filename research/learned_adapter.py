"""Learned quality-aware calibration as an additive fourth method.

This module deliberately sits outside the locked main experiment pipeline.  It
reads frozen score artefacts, trains a small calibration model on a development
score file, and writes its own outputs under a separate directory.  It never
rewrites ``test_metrics.csv`` or any threshold artefact created by the main
workflow.

The deployable variant is ``learned_calibration``: a logistic adapter learns a
calibrated score from cosine similarity plus observable probe-quality features,
then a threshold is selected on development data to satisfy ``FMR <= alpha``.

The optional ``learned_selective`` diagnostic adds a reject/inconclusive zone.
It should be read with coverage, not as a free improvement over forced-decision
methods.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import Trial, assert_no_test_data, select_threshold  # noqa: E402

CODE_VERSION = "learned_adapter.py/1.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_TARGETS = (
    "main_experiment",
    "xqlfw_experiment",
    "survface_experiment",
)

FEATURE_SPECS = [
    ("similarity_score", "raw"),
    ("probe_blur_score", "log1p"),
    ("probe_brightness", "raw"),
    ("probe_contrast", "raw"),
    ("probe_face_area", "log1p"),
    ("probe_det_score", "raw"),
]

METRIC_FIELDS = [
    "method", "calibration_source", "target_dataset", "condition",
    "evaluation_mode", "alpha", "beta", "observed_FMR", "observed_FNMR",
    "observed_TAR", "true_accepts", "coverage", "inconclusive_rate", "false_matches",
    "false_non_matches", "genuine_trials", "impostor_trials",
    "decided_genuine_trials", "decided_impostor_trials",
    "processing_failures_genuine", "processing_failures_impostor",
    "meets_alpha_on_decided", "threshold_source", "note",
]

DECISION_FIELDS = [
    "target_dataset", "method", "pair_id", "condition", "label",
    "probability_same", "decision", "calibration_threshold",
    "accept_threshold", "reject_threshold", "processing_success",
    "score", *[name for name, _ in FEATURE_SPECS if name != "similarity_score"],
]


class LearnedAdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScoreRow:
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
class Preprocessor:
    feature_names: list[str]
    transforms: dict[str, str]
    medians: dict[str, float]
    means: list[float]
    scales: list[float]

    def to_matrix(self, rows: Sequence[ScoreRow]) -> np.ndarray:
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
class LogisticAdapter:
    weights: list[float]
    intercept: float
    preprocessor: Preprocessor
    train_loss: float
    iterations: int
    class_weight_positive: float
    class_weight_negative: float

    def predict_proba(self, rows: Sequence[ScoreRow]) -> np.ndarray:
        x = self.preprocessor.to_matrix(rows)
        z = x @ np.asarray(self.weights, dtype=np.float64) + self.intercept
        z = np.clip(z, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model_type"] = "logistic_regression"
        d["output"] = "probability_same_person"
        d["uses_condition_label"] = False
        return d


def _float(v: str | None) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def load_score_rows(scores_csv: Path, split: str) -> list[ScoreRow]:
    if not scores_csv.is_file():
        raise LearnedAdapterError(f"{scores_csv} not found")
    rows: list[ScoreRow] = []
    with scores_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ok = r.get("processing_success") == "1"
            features = {name: _float(r.get(name)) for name, _ in FEATURE_SPECS}
            # Keep an explicit copy of the score as the first learned feature.
            features["similarity_score"] = _float(r.get("similarity_score")) if ok else float("nan")
            rows.append(ScoreRow(
                pair_id=r["pair_id"],
                split=r.get("split", split),
                condition=r.get("condition", "unknown"),
                label=int(r["label"]),
                score=features["similarity_score"],
                processed=ok,
                ref_identity=r.get("reference_identity", ""),
                probe_identity=r.get("probe_identity", ""),
                features=features,
            ))
    return rows


def _fit_preprocessor(rows: Sequence[ScoreRow]) -> Preprocessor:
    usable = [r for r in rows if r.processed and not math.isnan(r.score)]
    if not usable:
        raise LearnedAdapterError("no usable processed development rows")

    feature_names = [name for name, _ in FEATURE_SPECS]
    transforms = {name: kind for name, kind in FEATURE_SPECS}
    medians: dict[str, float] = {}
    raw_cols: list[list[float]] = []
    for name in feature_names:
        vals = [r.features.get(name, float("nan")) for r in usable]
        finite = np.asarray([v for v in vals if not math.isnan(v)], dtype=np.float64)
        if finite.size == 0:
            med = 0.0
        else:
            med = float(np.median(finite))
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
    return Preprocessor(feature_names, transforms, medians,
                        [float(v) for v in means], [float(v) for v in scales])


def fit_adapter(dev_rows: Sequence[ScoreRow], *, lr: float = 0.05,
                l2: float = 1e-3, max_iter: int = 1200,
                seed: int = 20260727) -> LogisticAdapter:
    """Fit a deterministic logistic adapter on development rows only."""
    trials = [Trial(r.pair_id, r.label, r.score, r.condition,
                    r.features.get("probe_blur_score", float("nan")),
                    r.ref_identity, r.probe_identity, r.processed, r.split)
              for r in dev_rows]
    assert_no_test_data(trials, "learned_adapter.fit_adapter")

    usable = [r for r in dev_rows if r.processed and not math.isnan(r.score)]
    if not usable:
        raise LearnedAdapterError("no usable processed development rows")
    y = np.asarray([r.label for r in usable], dtype=np.float64)
    if len(set(y.tolist())) != 2:
        raise LearnedAdapterError("development rows must contain both classes")

    pre = _fit_preprocessor(usable)
    x = pre.to_matrix(usable)
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01, size=x.shape[1])
    b = float(math.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))

    n_pos = float(y.sum())
    n_neg = float(y.size - y.sum())
    pos_w = y.size / (2.0 * max(n_pos, 1.0))
    neg_w = y.size / (2.0 * max(n_neg, 1.0))
    weights = np.where(y == 1.0, pos_w, neg_w)

    loss = float("nan")
    for _ in range(max_iter):
        z = np.clip(x @ w + b, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * weights
        grad_w = (x.T @ err) / y.size + l2 * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b

    z = np.clip(x @ w + b, -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(-z))
    eps = 1e-12
    loss = float(np.mean(weights * (-(y * np.log(p + eps) +
                                      (1.0 - y) * np.log(1.0 - p + eps)))))
    loss += float(0.5 * l2 * np.dot(w, w))
    return LogisticAdapter([float(v) for v in w], float(b), pre, loss,
                           max_iter, float(pos_w), float(neg_w))


def _prob_trials(rows: Sequence[ScoreRow], probs: np.ndarray, split: str) -> list[Trial]:
    out: list[Trial] = []
    for r, p in zip(rows, probs):
        out.append(Trial(
            pair_id=r.pair_id, label=r.label,
            score=float(p) if r.processed else float("nan"),
            condition=r.condition,
            quality=r.features.get("probe_blur_score", float("nan")),
            ref_identity=r.ref_identity, probe_identity=r.probe_identity,
            processed=r.processed, split=split,
        ))
    return out


def calibrate_adapter(dev_rows: Sequence[ScoreRow], adapter: LogisticAdapter,
                      *, alpha: float = 0.01, beta: float = 0.05,
                      end_to_end: bool = True) -> dict[str, Any]:
    probs = adapter.predict_proba(dev_rows)
    trials = _prob_trials(dev_rows, probs, "dev")
    selected = select_threshold(trials, alpha, end_to_end=end_to_end)

    genuine = np.asarray([p for r, p in zip(dev_rows, probs)
                          if r.label == 1 and r.processed and not math.isnan(p)],
                         dtype=np.float64)
    if genuine.size == 0:
        reject_threshold = 0.0
    else:
        reject_threshold = float(np.quantile(genuine, beta, method="linear"))
    accept_threshold = float(selected["selected_threshold"])
    if reject_threshold > accept_threshold:
        reject_threshold = accept_threshold

    return {
        "strategy": "learned_quality_aware_calibration",
        "alpha": alpha,
        "beta": beta,
        "accept_threshold": accept_threshold,
        "reject_threshold": reject_threshold,
        "development_FMR": selected["development_FMR"],
        "development_FNMR": selected["development_FNMR"],
        "development_TAR": selected["development_TAR"],
        "selective_policy": (
            "learned_calibration uses accept_threshold as a forced-decision "
            "threshold. learned_selective accepts above accept_threshold, "
            "rejects below reject_threshold, and marks the middle as "
            "inconclusive; read it together with coverage."
        ),
        "features": adapter.preprocessor.feature_names,
    }


def _metric_for(rows: Sequence[ScoreRow], probs: np.ndarray, *, method: str,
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

    decisions: list[dict[str, Any]] = []

    def decide(r: ScoreRow) -> str:
        if not r.processed:
            return "reject" if method == "learned_calibration" else "inconclusive"
        p = prob_by_id[id(r)]
        if method == "learned_selective":
            assert reject_threshold is not None
            if p >= threshold:
                return "accept"
            if p < reject_threshold:
                return "reject"
            return "inconclusive"
        return "accept" if p >= threshold else "reject"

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
            **{name: ("" if math.isnan(r.features.get(name, float("nan")))
                      else round(r.features[name], 6))
               for name, _ in FEATURE_SPECS if name != "similarity_score"},
        })

    decided_imp = [r for r in imp_ok if decide(r) != "inconclusive"]
    decided_gen = [r for r in gen_used if decide(r) != "inconclusive"]
    fm = sum(1 for r in imp_ok if decide(r) == "accept")
    fnm = sum(1 for r in gen_used if decide(r) == "reject")
    ta = sum(1 for r in gen_used if decide(r) == "accept")

    # Selective decisions introduce a third outcome.  The error rates below are
    # therefore operational error rates over eligible comparisons: an
    # inconclusive row is neither a false match nor a false non-match, and its
    # cost is disclosed separately through coverage/inconclusive_rate.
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
        "beta": beta if method == "learned_selective" else "",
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
        "threshold_source": "learned_adapter_thresholds.json",
        "note": ("forced decision on every processed pair"
                 if method == "learned_calibration"
                 else "selective diagnostic; inconclusive is a non-decision and must be read with coverage"),
    }
    return metric, decisions


def evaluate_targets(adapter: LogisticAdapter, calibration: dict[str, Any],
                     targets: dict[str, Sequence[ScoreRow]], *,
                     calibration_source: str, alpha: float, beta: float,
                     end_to_end: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for label, rows in targets.items():
        probs = adapter.predict_proba(rows)
        conditions = sorted({r.condition for r in rows})
        for method in ("learned_calibration", "learned_selective"):
            for cond in [*conditions, "POOLED"]:
                m, d = _metric_for(
                    rows, probs, method=method,
                    calibration_source=calibration_source, target=label,
                    condition=cond, alpha=alpha, beta=beta,
                    threshold=float(calibration["accept_threshold"]),
                    reject_threshold=(float(calibration["reject_threshold"])
                                      if method == "learned_selective" else None),
                    end_to_end=end_to_end,
                )
                metrics.append(m)
                if cond == "POOLED":
                    decisions.extend(d)
    return metrics, decisions


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _render_html(out: Path, metrics: Sequence[dict[str, Any]], baseline: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        if v == "" or v is None:
            return ""
        return f"{float(v) * 100:.2f}%"

    pooled = [m for m in metrics if m["condition"] == "POOLED"
              and m["evaluation_mode"] == "end_to_end"]
    base = [b for b in baseline if b.get("condition") == "POOLED"
            and b.get("evaluation_mode") == "end_to_end"]
    rows = []
    for b in base:
        rows.append({
            "target_dataset": b["dataset"], "method": b["strategy"],
            "observed_FMR": b["observed_FMR"], "observed_FNMR": b["observed_FNMR"],
            "coverage": 1.0, "inconclusive_rate": 0.0,
            "meets_alpha_on_decided": b["meets_alpha_on_test"],
            "note": "existing locked baseline",
        })
    rows.extend(pooled)

    html = [
        "<!doctype html><meta charset='utf-8'><title>Learned Adapter Report</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>Method 4: Learned Quality-Aware Calibration</h1>",
        "<p>ผลนี้เป็น add-on experiment อ่าน score artefacts เดิมแบบ read-only "
        "และเขียนผลแยก ไม่แก้ไฟล์ผลหลักเดิม</p>",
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
    html.append("<p class=note>หมายเหตุ: learned_selective เป็น diagnostic แบบมี "
                "inconclusive จึงต้องอ่านพร้อม coverage เสมอ</p>")
    out.write_text("\n".join(html), encoding="utf-8")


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


def run(train_dir: Path, target_dirs: Sequence[str], out_dir: Path, *,
        outputs: Path = OUTPUTS, alpha: float = 0.01, beta: float = 0.05,
        lr: float = 0.05, l2: float = 1e-3, max_iter: int = 1200,
        seed: int = 20260727) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = load_score_rows(train_dir / "dev_scores.csv", "dev")
    adapter = fit_adapter(dev, lr=lr, l2=l2, max_iter=max_iter, seed=seed)
    calibration = calibrate_adapter(dev, adapter, alpha=alpha, beta=beta)

    targets = {
        d: load_score_rows(outputs / d / "test_scores.csv", "test")
        for d in target_dirs
    }
    metrics, decisions = evaluate_targets(
        adapter, calibration, targets, calibration_source=train_dir.name,
        alpha=alpha, beta=beta,
    )

    _write_csv(out_dir / "adapter_metrics.csv", metrics, METRIC_FIELDS)
    _write_csv(out_dir / "adapter_decisions.csv", decisions, DECISION_FIELDS)
    (out_dir / "adapter_model.json").write_text(
        json.dumps(adapter.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "learned_adapter_thresholds.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    baseline = _baseline_rows(outputs, target_dirs)
    _render_html(out_dir / "adapter_report.html", metrics, baseline)

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive method-4 experiment; no main artefact overwritten",
        "train_dir": str(train_dir),
        "target_dirs": list(target_dirs),
        "alpha": alpha,
        "beta": beta,
        "model": "logistic regression over cosine similarity and observable quality features",
        "uses_condition_label": False,
        "outputs": [
            "adapter_model.json", "learned_adapter_thresholds.json",
            "adapter_metrics.csv", "adapter_decisions.csv", "adapter_report.html",
            "adapter_manifest.json",
        ],
    }
    (out_dir / "adapter_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--train-dir", type=Path, default=OUTPUTS / "main_experiment")
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS / "learned_adapter_lfw")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS),
                    help="comma-separated output directories to evaluate")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.05,
                    help="selective reject-side FNMR budget on development genuine scores")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20260727)
    args = ap.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    manifest = run(args.train_dir, targets, args.out_dir, outputs=args.outputs,
                   alpha=args.alpha, beta=args.beta, lr=args.lr, l2=args.l2,
                   max_iter=args.max_iter, seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
