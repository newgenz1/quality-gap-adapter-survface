"""Paired identity-level bootstrap for TAR/FMR differences between methods.

The cross-calibration tables report each method's TAR separately, so a reader
cannot tell whether ``proposed - global = +1.06 pp`` is larger than sampling
noise.  This module answers that directly: it reads the *frozen* per-pair
decisions of two methods on the same test pairs, resamples identities with
replacement, and recomputes both methods' rates on every replicate.  Because
the two methods are evaluated on identical resampled pairs, the difference is
paired and its confidence interval is much tighter than differencing two
independent intervals.

Definitions, matching ``research/discriminability.py`` and
``research/constrained_selective_ci.py``:

* TAR   = accepted genuine weight / eligible genuine weight
* FMR   = accepted impostor weight / processed impostor weight
* delta = method_b - method_a  (positive TAR delta means b accepts more
  genuine pairs; positive FMR delta means b is less safe)

Nothing is refit here.  No thresholds are chosen, no labels are used except to
score decisions that were already frozen on disk.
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

CODE_VERSION = "paired_delta.py/1.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"

FIELDS = [
    "target_dataset", "calibration_source", "method_a", "method_b", "metric",
    "point_a", "point_b", "delta", "ci_low", "ci_high", "ci_level",
    "p_two_sided_sign", "n_replicates", "n_valid", "n_identities",
    "genuine_trials", "impostor_trials", "seed", "significant", "note",
]

# target dir -> (baseline decisions dir, adapter decisions csv)
DEFAULT_PAIRINGS = {
    "survface_experiment": "survface_survcalib",
    "xqlfw_experiment": "xqlfw_survcalib",
    "main_experiment": "lfw_survcalib",
}


class PairedDeltaError(RuntimeError):
    pass


@dataclass(frozen=True)
class PairDecision:
    pair_id: str
    condition: str
    label: int
    processed: bool
    accepted_a: bool
    accepted_b: bool
    ref_identity: str
    probe_identity: str


def _identity_index(outputs: Path, target: str) -> dict[str, tuple[str, str]]:
    path = outputs / target / "test_scores.csv"
    if not path.is_file():
        raise PairedDeltaError(f"{path} not found")
    with path.open(encoding="utf-8") as fh:
        return {r["pair_id"]: (r["reference_identity"], r["probe_identity"])
                for r in csv.DictReader(fh)}


# A benchmark with more than one degradation condition repeats each pair_id
# once per condition, so the join key must include the condition.  Keying on
# pair_id alone silently keeps one arbitrary condition per method and can pair
# a clean row of one method with a degraded row of the other.
Key = tuple[str, str]


def load_baseline_accepts(baseline_dir: Path, strategy: str) -> dict[Key, tuple[int, bool, bool]]:
    """Return (pair_id, condition) -> (label, processed, accepted)."""
    path = baseline_dir / "test_decisions.csv"
    if not path.is_file():
        raise PairedDeltaError(f"{path} not found")
    column = {
        "global": "global_decision",
        "quality_conditioned": "quality_decision",
        "oracle": "oracle_decision",
    }[strategy]
    out: dict[Key, tuple[int, bool, bool]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["pair_id"], r.get("condition", ""))
            if key in out:
                raise PairedDeltaError(
                    f"duplicate (pair_id, condition) {key!r} in {path}")
            out[key] = (int(r["label"]),
                        r.get("processing_success") == "1",
                        r.get(column) == "1")
    if not out:
        raise PairedDeltaError(f"no rows in {path}")
    return out


def load_adapter_accepts(decisions_csv: Path, target: str,
                         method: str = "metric_adapter") -> dict[Key, tuple[int, bool, bool]]:
    if not decisions_csv.is_file():
        raise PairedDeltaError(f"{decisions_csv} not found")
    out: dict[Key, tuple[int, bool, bool]] = {}
    with decisions_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("target_dataset") != target or r.get("method") != method:
                continue
            key = (r["pair_id"], r.get("condition", ""))
            if key in out:
                raise PairedDeltaError(
                    f"duplicate (pair_id, condition) {key!r} in {decisions_csv}")
            out[key] = (int(r["label"]),
                        r.get("processing_success") == "1",
                        r.get("decision") == "accept")
    if not out:
        raise PairedDeltaError(
            f"no {method!r} rows for {target!r} in {decisions_csv}")
    return out


def join(a: dict[Key, tuple[int, bool, bool]],
         b: dict[Key, tuple[int, bool, bool]],
         identities: dict[str, tuple[str, str]]) -> list[PairDecision]:
    shared = sorted(set(a) & set(b))
    if not shared:
        raise PairedDeltaError("the two methods share no (pair_id, condition)")
    missing_a, missing_b = set(b) - set(a), set(a) - set(b)
    if missing_a or missing_b:
        raise PairedDeltaError(
            "the two methods do not cover the same comparisons: "
            f"{len(missing_b)} only in method_a, {len(missing_a)} only in method_b"
        )
    rows: list[PairDecision] = []
    for pid, cond in shared:
        la, pa, acc_a = a[(pid, cond)]
        lb, pb, acc_b = b[(pid, cond)]
        if la != lb:
            raise PairedDeltaError(
                f"label mismatch for {(pid, cond)!r}: {la} vs {lb}")
        ids = identities.get(pid)
        if ids is None:
            raise PairedDeltaError(f"pair {pid!r} missing from test_scores.csv")
        rows.append(PairDecision(pid, cond, la, pa and pb, acc_a, acc_b,
                                 ids[0], ids[1]))
    return rows


def _rates(rows: Sequence[PairDecision], weights: np.ndarray,
           index: dict[str, int]) -> dict[str, float]:
    """End-to-end rates: an unprocessed genuine pair counts as a non-accept."""
    gen_w = imp_w = 0.0
    ta_a = ta_b = fm_a = fm_b = 0.0
    for r in rows:
        wi = weights[index[r.ref_identity]]
        if r.label == 1:
            if wi == 0:
                continue
            gen_w += wi
            if r.processed:
                if r.accepted_a:
                    ta_a += wi
                if r.accepted_b:
                    ta_b += wi
        else:
            if not r.processed:
                continue
            w = wi * weights[index[r.probe_identity]]
            if w == 0:
                continue
            imp_w += w
            if r.accepted_a:
                fm_a += w
            if r.accepted_b:
                fm_b += w
    return {
        "TAR_a": ta_a / gen_w if gen_w else float("nan"),
        "TAR_b": ta_b / gen_w if gen_w else float("nan"),
        "FMR_a": fm_a / imp_w if imp_w else float("nan"),
        "FMR_b": fm_b / imp_w if imp_w else float("nan"),
    }


def bootstrap_paired(rows: Sequence[PairDecision], *, n_replicates: int = 2000,
                     seed: int = 20260829) -> dict[str, Any]:
    identities = sorted({r.ref_identity for r in rows} | {r.probe_identity for r in rows})
    if len(identities) < 2:
        raise PairedDeltaError("identity bootstrap needs at least 2 identities")
    index = {x: i for i, x in enumerate(identities)}
    point = _rates(rows, np.ones(len(identities), dtype=np.float64), index)

    rng = np.random.default_rng(seed)
    series = {"TAR": [], "FMR": []}
    degenerate = 0
    for _ in range(n_replicates):
        drawn = rng.choice(len(identities), size=len(identities), replace=True)
        w = np.bincount(drawn, minlength=len(identities)).astype(np.float64)
        r = _rates(rows, w, index)
        if any(math.isnan(v) for v in r.values()):
            degenerate += 1
            continue
        series["TAR"].append(r["TAR_b"] - r["TAR_a"])
        series["FMR"].append(r["FMR_b"] - r["FMR_a"])
    return {
        "point": point,
        "series": {k: np.asarray(v, dtype=np.float64) for k, v in series.items()},
        "n_identities": len(identities),
        "n_valid": len(series["TAR"]),
        "degenerate": degenerate,
        "seed": seed,
    }


def _sign_p(series: np.ndarray) -> float:
    """Two-sided bootstrap p-value: 2 x the smaller tail mass at zero."""
    if series.size == 0:
        return float("nan")
    below = float((series <= 0).mean())
    above = float((series >= 0).mean())
    return min(1.0, 2.0 * min(below, above))


def collect(outputs: Path, *, pairings: dict[str, str], strategies: Sequence[str],
            adapter_csv: Path, calibration_source: str,
            n_replicates: int, seed: int, ci_level: float) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for target, baseline_dir in pairings.items():
        identities = _identity_index(outputs, target)
        b = load_adapter_accepts(adapter_csv, target)
        for strategy in strategies:
            a = load_baseline_accepts(outputs / baseline_dir, strategy)
            joined = join(a, b, identities)
            res = bootstrap_paired(joined, n_replicates=n_replicates, seed=seed)
            n_gen = sum(1 for r in joined if r.label == 1)
            n_imp = sum(1 for r in joined if r.label == 0 and r.processed)
            for metric in ("TAR", "FMR"):
                s = res["series"][metric]
                ci = percentile_ci(s, level=ci_level)
                pa = res["point"][f"{metric}_a"]
                pb = res["point"][f"{metric}_b"]
                significant = bool(ci["lo"] > 0 or ci["hi"] < 0)
                rows_out.append({
                    "target_dataset": target,
                    "calibration_source": calibration_source,
                    "method_a": strategy,
                    "method_b": "proposed_metric_adapter",
                    "metric": metric,
                    "point_a": round(pa, 8),
                    "point_b": round(pb, 8),
                    "delta": round(pb - pa, 8),
                    "ci_low": round(ci["lo"], 8),
                    "ci_high": round(ci["hi"], 8),
                    "ci_level": ci_level,
                    "p_two_sided_sign": round(_sign_p(s), 6),
                    "n_replicates": n_replicates,
                    "n_valid": res["n_valid"],
                    "n_identities": res["n_identities"],
                    "genuine_trials": n_gen,
                    "impostor_trials": n_imp,
                    "seed": seed,
                    "significant": significant,
                    "note": (
                        "paired identity-level bootstrap over frozen decisions; "
                        "both methods scored on the same resampled pairs; "
                        "TAR = accepted genuine / eligible genuine (end-to-end)"
                    ),
                })
    return rows_out


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%"

    def pp(v: Any) -> str:
        return f"{float(v) * 100:+.2f} pp"

    html = [
        "<!doctype html><html lang='th'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Paired Delta Bootstrap</title>",
        "<style>body{font-family:Arial,'Leelawadee UI',sans-serif;margin:28px;"
        "line-height:1.5;color:#13202e;background:#f3f6f8}"
        "table{border-collapse:collapse;width:100%;font-size:14px;background:#fff;margin:10px 0 22px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8;font-size:12px;text-transform:uppercase;color:#53616a}"
        ".n{text-align:right;font-variant-numeric:tabular-nums}"
        ".yes{background:#e2f2e8;color:#23744a;font-weight:700}"
        ".no{background:#f7ecd4;color:#8c6414;font-weight:700}"
        ".note{color:#6b7780;font-size:13px}</style></head><body>",
        "<h1>Paired Identity-Level Bootstrap: proposed &minus; baseline</h1>",
        "<p>ทั้งสองวิธีถูกวัดบนคู่เดียวกันใน replicate เดียวกัน ผลต่างจึงเป็นแบบ paired "
        "และ CI แคบกว่าการเอา CI ของสองวิธีมาลบกัน · TAR = คู่ genuine ที่ถูก accept จริง "
        "หารด้วย genuine ทั้งหมด</p>",
    ]
    for target in sorted({r["target_dataset"] for r in rows}):
        html.append(f"<h2>{target}</h2>")
        html.append("<table><thead><tr><th>Baseline</th><th>Metric</th>"
                    "<th class='n'>baseline</th><th class='n'>proposed</th>"
                    "<th class='n'>delta</th><th class='n'>95% CI ของ delta</th>"
                    "<th class='n'>p</th><th>CI ไม่คร่อมศูนย์</th></tr></thead><tbody>")
        for r in [x for x in rows if x["target_dataset"] == target]:
            sig = str(r["significant"]).lower() == "true"
            html.append(
                f"<tr><td>{r['method_a']}</td><td>{r['metric']}</td>"
                f"<td class='n'>{pct(r['point_a'])}</td>"
                f"<td class='n'>{pct(r['point_b'])}</td>"
                f"<td class='n'>{pp(r['delta'])}</td>"
                f"<td class='n'>[{pp(r['ci_low'])}, {pp(r['ci_high'])}]</td>"
                f"<td class='n'>{float(r['p_two_sided_sign']):.4f}</td>"
                f"<td class='{'yes' if sig else 'no'}'>{'ใช่' if sig else 'ไม่'}</td></tr>"
            )
        html.append("</tbody></table>")
    html.append("<p class=note>p เป็น bootstrap two-sided sign p-value (2 x หางที่เล็กกว่าที่ศูนย์) "
                "ไม่ใช่ p จาก parametric test · delta ของ FMR ที่เป็นบวกแปลว่าวิธีที่เสนอปลอดภัยน้อยลง "
                "จึงต้องอ่านคู่กับ delta ของ TAR เสมอ</p>")
    html.append("</body></html>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(out_dir: Path, *, outputs: Path = OUTPUTS,
        adapter_csv: Path | None = None,
        pairings: dict[str, str] | None = None,
        strategies: Sequence[str] = ("global", "quality_conditioned", "oracle"),
        calibration_source: str = "survface_calib",
        n_replicates: int = 2000, seed: int = 20260829,
        ci_level: float = 0.95) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if adapter_csv is None:
        adapter_csv = outputs / "metric_adapter_survcalib" / "metric_adapter_decisions.csv"
    pairings = dict(pairings or DEFAULT_PAIRINGS)

    rows = collect(outputs, pairings=pairings, strategies=strategies,
                   adapter_csv=adapter_csv, calibration_source=calibration_source,
                   n_replicates=n_replicates, seed=seed, ci_level=ci_level)
    _write_csv(out_dir / "paired_delta.csv", rows)
    _render_html(out_dir / "paired_delta.html", rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive paired significance test; no thresholds refit",
        "adapter_decisions": str(adapter_csv),
        "pairings": pairings,
        "strategies": list(strategies),
        "n_replicates": n_replicates,
        "seed": seed,
        "ci_level": ci_level,
        "outputs": ["paired_delta.csv", "paired_delta.html",
                    "paired_delta_manifest.json"],
    }
    (out_dir / "paired_delta_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", type=Path, default=OUTPUTS)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS / "paired_delta")
    p.add_argument("--adapter-decisions", type=Path, default=None)
    p.add_argument("--strategies", default="global,quality_conditioned,oracle")
    p.add_argument("--replicates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260829)
    p.add_argument("--ci-level", type=float, default=0.95)
    a = p.parse_args(argv)
    manifest = run(a.out_dir, outputs=a.outputs,
                   adapter_csv=a.adapter_decisions,
                   strategies=[s.strip() for s in a.strategies.split(",") if s.strip()],
                   n_replicates=a.replicates, seed=a.seed, ci_level=a.ci_level)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
