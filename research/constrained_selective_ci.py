"""Identity-aware confidence intervals for constrained selective thresholds.

The proposed selective method has a third outcome, ``inconclusive``.  The
standard bootstrap in ``research.statistics`` treats every non-accept as a
rejection, which is not the metric definition used by
``constrained_selective.py``.  This module therefore bootstraps the frozen
selective decisions directly:

* FMR = accepted impostor weight / processed impostor weight
* FNMR = rejected genuine weight / eligible genuine weight
* TAR  = accepted genuine weight / eligible genuine weight (not 1 - FNMR)
* coverage = decided weight / eligible weight

Thresholds and decisions are read from existing artefacts.  No calibration or
test-time retuning is performed here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.statistics import percentile_ci  # noqa: E402

CODE_VERSION = "constrained_selective_ci.py/2.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"

FIELDS = [
    "method", "calibration_source", "target_dataset", "target_coverage",
    "condition", "evaluation_mode", "metric_scope", "metric", "point",
    "ci_low", "ci_high", "ci_level", "n_replicates", "n_valid",
    "seed", "note",
]


class SelectiveCIError(RuntimeError):
    pass


@dataclass(frozen=True)
class SelectiveDecision:
    pair_id: str
    target_dataset: str
    target_coverage: float
    condition: str
    label: int
    decision: str
    processed: bool
    ref_identity: str
    probe_identity: str


def _float(v: str | None) -> float:
    if v is None or v == "":
        return float("nan")
    return float(v)


def _score_identity_index(outputs: Path, target_dataset: str) -> dict[str, tuple[str, str]]:
    path = outputs / target_dataset / "test_scores.csv"
    if not path.is_file():
        raise SelectiveCIError(f"{path} not found")
    index: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            index[row["pair_id"]] = (row["reference_identity"], row["probe_identity"])
    return index


def load_decisions(decisions_csv: Path, outputs: Path = OUTPUTS) -> list[SelectiveDecision]:
    if not decisions_csv.is_file():
        raise SelectiveCIError(f"{decisions_csv} not found")
    identity_cache: dict[str, dict[str, tuple[str, str]]] = {}
    rows: list[SelectiveDecision] = []
    with decisions_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            target = row["target_dataset"]
            if target not in identity_cache:
                identity_cache[target] = _score_identity_index(outputs, target)
            identities = identity_cache[target].get(row["pair_id"])
            if identities is None:
                raise SelectiveCIError(
                    f"pair_id {row['pair_id']!r} not found in {target}/test_scores.csv"
                )
            rows.append(SelectiveDecision(
                pair_id=row["pair_id"],
                target_dataset=target,
                target_coverage=_float(row["target_coverage"]),
                condition=row.get("condition", "unknown"),
                label=int(row["label"]),
                decision=row["decision"],
                processed=row.get("processing_success") == "1",
                ref_identity=identities[0],
                probe_identity=identities[1],
            ))
    return rows


def _rates(rows: Sequence[SelectiveDecision], weights: np.ndarray,
           index: dict[str, int]) -> dict[str, float]:
    gen_w = imp_w = fm_w = fnm_w = ta_w = decided_w = eligible_w = 0.0
    for row in rows:
        wi = weights[index[row.ref_identity]]
        wj = weights[index[row.probe_identity]]
        if row.label == 1:
            w = wi
            if w == 0:
                continue
            gen_w += w
            eligible_w += w
            if row.decision != "inconclusive":
                decided_w += w
            if row.decision == "reject":
                fnm_w += w
            elif row.decision == "accept":
                ta_w += w
        else:
            if not row.processed:
                continue
            w = wi * wj
            if w == 0:
                continue
            imp_w += w
            eligible_w += w
            if row.decision != "inconclusive":
                decided_w += w
            if row.decision == "accept":
                fm_w += w
    return {
        "FMR": fm_w / imp_w if imp_w else float("nan"),
        "FNMR": fnm_w / gen_w if gen_w else float("nan"),
        "TAR": ta_w / gen_w if gen_w else float("nan"),
        "coverage": decided_w / eligible_w if eligible_w else float("nan"),
        "inconclusive_rate": 1.0 - (decided_w / eligible_w) if eligible_w else float("nan"),
    }


def bootstrap_selective(rows: Sequence[SelectiveDecision], *,
                        n_replicates: int = 1000,
                        seed: int = 20260727) -> dict[str, Any]:
    if not rows:
        raise SelectiveCIError("cannot bootstrap empty decision rows")
    identities = sorted({r.ref_identity for r in rows} | {r.probe_identity for r in rows})
    if len(identities) < 2:
        raise SelectiveCIError("identity bootstrap needs at least 2 identities")
    index = {identity: i for i, identity in enumerate(identities)}
    point_weights = np.ones(len(identities), dtype=np.float64)
    point = _rates(rows, point_weights, index)

    rng = np.random.default_rng(seed)
    series: dict[str, list[float]] = {k: [] for k in point}
    degenerate = 0
    for _ in range(n_replicates):
        drawn = rng.choice(len(identities), size=len(identities), replace=True)
        weights = np.bincount(drawn, minlength=len(identities)).astype(np.float64)
        rates = _rates(rows, weights, index)
        if any(math.isnan(rates[k]) for k in ("FMR", "FNMR", "coverage")):
            degenerate += 1
            continue
        for k, v in rates.items():
            series[k].append(v)
    return {
        "point": point,
        "series": series,
        "n_requested": n_replicates,
        "n_valid": len(series["FMR"]),
        "degenerate": degenerate,
        "seed": seed,
    }


def collect_ci(decisions: Sequence[SelectiveDecision], *,
               calibration_source: str,
               n_replicates: int = 1000,
               seed: int = 20260727,
               ci_level: float = 0.95) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups = sorted({
        (r.target_dataset, r.target_coverage, "POOLED")
        for r in decisions
    }, key=lambda x: (x[0], x[1]))
    for target, coverage, condition in groups:
        subset = [
            r for r in decisions
            if r.target_dataset == target and r.target_coverage == coverage
        ]
        result = bootstrap_selective(subset, n_replicates=n_replicates, seed=seed)
        for metric in ("FMR", "FNMR", "TAR", "coverage", "inconclusive_rate"):
            ci = percentile_ci(np.asarray(result["series"][metric]), level=ci_level)
            rows.append({
                "method": "constrained_quality_aware_selective_thresholding",
                "calibration_source": calibration_source,
                "target_dataset": target,
                "target_coverage": coverage,
                "condition": condition,
                "evaluation_mode": "end_to_end",
                "metric_scope": "operational_all",
                "metric": metric,
                "point": round(result["point"][metric], 8),
                "ci_low": round(ci["lo"], 8),
                "ci_high": round(ci["hi"], 8),
                "ci_level": ci_level,
                "n_replicates": n_replicates,
                "n_valid": result["n_valid"],
                "seed": seed,
                "note": (
                    "identity-aware bootstrap over frozen selective decisions; "
                    "inconclusive is measured separately and is not counted as reject. "
                    "TAR = accepted genuine / all eligible genuine (not 1-FNMR)"
                ),
            })
    return rows


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%"

    html = [
        "<!doctype html><meta charset='utf-8'><title>Proposed Selective CI</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.note{color:#52606d}</style>",
        "<h1>95% Confidence Intervals for Proposed Selective Method</h1>",
        "<p>Bootstrap is identity-aware and uses frozen test decisions only.</p>",
    ]
    for target in sorted({r["target_dataset"] for r in rows}):
        html.append(f"<h2>{target}</h2>")
        html.append("<table><thead><tr><th>Coverage target</th><th>Metric</th>"
                    "<th>Point</th><th>95% CI</th><th>Valid reps</th></tr></thead><tbody>")
        for r in [x for x in rows if x["target_dataset"] == target]:
            html.append(
                f"<tr><td>{pct(r['target_coverage'])}</td>"
                f"<td>{r['metric']}</td><td>{pct(r['point'])}</td>"
                f"<td>{pct(r['ci_low'])} - {pct(r['ci_high'])}</td>"
                f"<td>{r['n_valid']}</td></tr>"
            )
        html.append("</tbody></table>")
    html.append("<p class=note>CI rows are supplementary evidence for the proposed method; no thresholds are refit here.</p>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(decisions_csv: Path, out_dir: Path, *, outputs: Path = OUTPUTS,
        calibration_source: str = "survface_calib",
        n_replicates: int = 1000, seed: int = 20260727,
        ci_level: float = 0.95) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions = load_decisions(decisions_csv, outputs=outputs)
    rows = collect_ci(decisions, calibration_source=calibration_source,
                      n_replicates=n_replicates, seed=seed, ci_level=ci_level)
    _write_csv(out_dir / "constrained_selective_ci.csv", rows)
    _render_html(out_dir / "constrained_selective_ci.html", rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive confidence intervals; no thresholds refit",
        "decisions_csv": str(decisions_csv),
        "calibration_source": calibration_source,
        "n_replicates": n_replicates,
        "seed": seed,
        "outputs": [
            "constrained_selective_ci.csv",
            "constrained_selective_ci.html",
            "constrained_selective_ci_manifest.json",
        ],
    }
    (out_dir / "constrained_selective_ci_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--decisions-csv", type=Path,
                        default=OUTPUTS / "constrained_selective_survcalib" /
                        "constrained_selective_decisions.csv")
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUTS / "constrained_selective_ci")
    parser.add_argument("--calibration-source", default="survface_calib")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)
    manifest = run(args.decisions_csv, args.out_dir, outputs=args.outputs,
                   calibration_source=args.calibration_source,
                   n_replicates=args.replicates, seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
