"""Alignment ablation: separate image quality from face alignment.

QMUL-SurvFace is processed with ``--no-detect`` (the whole image is resized to
112x112) because its crops are too small for the detector to work reliably,
while LFW and XQLFW are processed with detection plus ArcFace 5-point
alignment.  Any cross-dataset comparison therefore mixes two causes:

  (a) the images really are lower quality, and
  (b) the SurvFace pipeline has no alignment step.

This module closes that confound by re-running LFW and XQLFW through the same
``--no-detect`` pipeline and reporting a factorial table.  Reading down a
column isolates the effect of the data; reading across a row isolates the
effect of alignment.

It only *reads* score files, so it never refits a threshold and never touches
a locked artefact.  Generate the inputs first::

    python -m research.features features --split test --no-detect --clean-only \\
        --out-dir research/outputs/lfw_nodetect_ablation
    python -m research.features scores  --split test --no-detect --clean-only \\
        --out-dir research/outputs/lfw_nodetect_ablation

(and likewise for ``xqlfw_nodetect_ablation``), after copying the matching
``test_pairs.csv`` into each directory so the pair protocol is identical.

Caveat that must travel with these numbers: LFW and XQLFW images are full
portraits, so ``--no-detect`` resizes a whole 250x250 frame including
background, whereas SurvFace images are already tight face crops.  The
alignment effect measured here is therefore an **upper bound** on the effect
present in the SurvFace comparison, not a point estimate of it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.discriminability import (  # noqa: E402
    d_prime,
    equal_error_rate,
    operating_point_at_fmr,
    roc_auc,
)

CODE_VERSION = "alignment_ablation.py/2.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"
CLEAN = "clean"
LOWRES = "low_resolution_32px_area-linear"

FIELDS = [
    "cell", "data", "pipeline", "condition", "source_dir", "genuine_trials",
    "impostor_trials", "processing_failures", "auc", "eer", "d_prime",
    "tar_at_fmr_target", "fmr_target", "genuine_mean", "genuine_sd",
    "impostor_mean", "impostor_sd", "evaluation_mode", "diagnostic_only", "note",
]

CONTRAST_FIELDS = [
    "contrast", "holds_fixed", "varies", "metric", "value_from", "value_to",
    "delta", "pair_matched", "note",
]

COMMON_FIELDS = [
    "contrast", "cell", "data", "pipeline", "source_dir", "genuine_trials",
    "impostor_trials", "dropped_genuine", "dropped_impostor", "auc", "eer",
    "d_prime", "tar_at_fmr_target", "fmr_target", "evaluation_mode",
    "diagnostic_only", "note",
]

# Cell pairs that differ ONLY in the preprocessing pipeline, so the same
# pair_id exists on both sides and the comparison can be restricted to the
# intersection of successfully processed pairs.  Cross-dataset contrasts are
# deliberately absent: LFW and SurvFace do not share pair identifiers, so no
# pair-matched version of that comparison exists.
PAIRED_CONTRASTS = (
    ("alignment_effect_on_clean_lfw", "lfw_clean_aligned", "lfw_clean_nodetect"),
    ("alignment_effect_on_xqlfw", "xqlfw_aligned", "xqlfw_nodetect"),
)


@dataclass(frozen=True)
class Cell:
    cell: str
    data: str
    pipeline: str
    source_dir: str
    condition: str


DEFAULT_CELLS = (
    Cell("lfw_clean_aligned", "LFW clean", "detect+align", "main_experiment", CLEAN),
    Cell("lfw_clean_nodetect", "LFW clean", "no-detect", "lfw_nodetect_ablation", CLEAN),
    Cell("lfw_32px_aligned", "LFW 32px", "detect+align", "main_experiment", LOWRES),
    Cell("xqlfw_aligned", "XQLFW", "detect+align", "xqlfw_experiment", CLEAN),
    Cell("xqlfw_nodetect", "XQLFW", "no-detect", "xqlfw_nodetect_ablation", CLEAN),
    Cell("survface_nodetect", "QMUL-SurvFace", "no-detect", "survface_experiment", CLEAN),
)


class AlignmentAblationError(RuntimeError):
    pass


def load_scores(outputs: Path, cell: Cell) -> tuple[np.ndarray, np.ndarray, int]:
    path = outputs / cell.source_dir / "test_scores.csv"
    if not path.is_file():
        raise AlignmentAblationError(
            f"{path} not found - generate the {cell.pipeline} scores for "
            f"{cell.data} first (see this module's docstring)"
        )
    genuine: list[float] = []
    impostor: list[float] = []
    failures = 0
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["condition"] != cell.condition:
                continue
            if row.get("processing_success") != "1":
                failures += 1
                continue
            (genuine if row["label"] == "1" else impostor).append(
                float(row["similarity_score"]))
    if not genuine or not impostor:
        raise AlignmentAblationError(
            f"{path} has no usable rows for condition {cell.condition!r}")
    return (np.asarray(genuine, dtype=np.float64),
            np.asarray(impostor, dtype=np.float64), failures)


def load_scores_by_pair(outputs: Path, cell: Cell) -> dict[str, tuple[int, float]]:
    """pair_id -> (label, score) for rows this pipeline processed successfully."""
    path = outputs / cell.source_dir / "test_scores.csv"
    if not path.is_file():
        raise AlignmentAblationError(f"{path} not found")
    out: dict[str, tuple[int, float]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["condition"] != cell.condition:
                continue
            if row.get("processing_success") != "1":
                continue
            out[row["pair_id"]] = (int(row["label"]), float(row["similarity_score"]))
    if not out:
        raise AlignmentAblationError(
            f"{path} has no usable rows for condition {cell.condition!r}")
    return out


def _stats(genuine: np.ndarray, impostor: np.ndarray,
           fmr_target: float) -> dict[str, float]:
    eer = equal_error_rate(genuine, impostor)
    op = operating_point_at_fmr(genuine, impostor, fmr_target)
    return {
        "auc": round(float(roc_auc(genuine, impostor)), 6),
        "eer": round(float(eer["eer"]), 6),
        "d_prime": round(float(d_prime(genuine, impostor)), 6),
        "tar_at_fmr_target": round(float(op["tar"]), 6),
    }


def measure_common_pairs(outputs: Path, cells: Sequence[Cell] = DEFAULT_CELLS,
                         contrasts_spec: Sequence[tuple[str, str, str]] = PAIRED_CONTRASTS,
                         fmr_target: float = 0.01
                         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompute both pipelines on exactly the pairs both of them processed.

    The full-sample table compares 1,491 against 1,500 genuine LFW pairs because
    the detector fails on a few images that the no-detect pipeline still embeds.
    That is a sample-set difference stacked on top of the pipeline difference.
    Restricting to the intersection leaves preprocessing as the only thing that
    varies between the two rows.
    """
    by_cell = {c.cell: c for c in cells}
    rows: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []
    for name, a_key, b_key in contrasts_spec:
        if a_key not in by_cell or b_key not in by_cell:
            continue
        a, b = by_cell[a_key], by_cell[b_key]
        sa = load_scores_by_pair(outputs, a)
        sb = load_scores_by_pair(outputs, b)
        common = sorted(set(sa) & set(sb))
        if not common:
            raise AlignmentAblationError(
                f"{a.cell} and {b.cell} share no successfully processed pair_id")
        for pid in common:
            if sa[pid][0] != sb[pid][0]:
                raise AlignmentAblationError(f"label mismatch for pair {pid!r}")
        measured: dict[str, dict[str, float]] = {}
        for cell, scores in ((a, sa), (b, sb)):
            g = np.asarray([scores[x][1] for x in common if scores[x][0] == 1])
            i = np.asarray([scores[x][1] for x in common if scores[x][0] == 0])
            if g.size == 0 or i.size == 0:
                raise AlignmentAblationError(
                    f"{cell.cell} has no genuine or impostor pairs in the intersection")
            st = _stats(g, i, fmr_target)
            measured[cell.cell] = st
            all_g = sum(1 for v in scores.values() if v[0] == 1)
            all_i = sum(1 for v in scores.values() if v[0] == 0)
            rows.append({
                "contrast": name,
                "cell": cell.cell,
                "data": cell.data,
                "pipeline": cell.pipeline,
                "source_dir": cell.source_dir,
                "genuine_trials": int(g.size),
                "impostor_trials": int(i.size),
                "dropped_genuine": all_g - int(g.size),
                "dropped_impostor": all_i - int(i.size),
                "fmr_target": fmr_target,
                "evaluation_mode": "recognition_only",
                "diagnostic_only": True,
                "note": (
                    "restricted to pair_ids processed successfully by BOTH "
                    "pipelines, so the sample set is identical on both rows"
                ),
                **st,
            })
        for metric in ("d_prime", "tar_at_fmr_target", "auc", "eer"):
            va, vb = measured[a.cell][metric], measured[b.cell][metric]
            deltas.append({
                "contrast": name,
                "holds_fixed": f"{a.data} images, identical pair set",
                "varies": "alignment/preprocessing only",
                "metric": metric,
                "value_from": round(va, 6),
                "value_to": round(vb, 6),
                "delta": round(vb - va, 6),
                "pair_matched": True,
                "note": f"{a.cell} -> {b.cell} on the common pair intersection",
            })
    return rows, deltas


def measure(outputs: Path, cells: Sequence[Cell] = DEFAULT_CELLS,
            fmr_target: float = 0.01) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in cells:
        g, i, failures = load_scores(outputs, cell)
        eer = equal_error_rate(g, i)
        op = operating_point_at_fmr(g, i, fmr_target)
        rows.append({
            "cell": cell.cell,
            "data": cell.data,
            "pipeline": cell.pipeline,
            "condition": cell.condition,
            "source_dir": cell.source_dir,
            "genuine_trials": int(g.size),
            "impostor_trials": int(i.size),
            "processing_failures": failures,
            "auc": round(float(roc_auc(g, i)), 6),
            "eer": round(float(eer["eer"]), 6),
            "d_prime": round(float(d_prime(g, i)), 6),
            "tar_at_fmr_target": round(float(op["tar"]), 6),
            "fmr_target": fmr_target,
            "genuine_mean": round(float(g.mean()), 6),
            "genuine_sd": round(float(g.std()), 6),
            "impostor_mean": round(float(i.mean()), 6),
            "impostor_sd": round(float(i.std()), 6),
            "evaluation_mode": "recognition_only",
            "diagnostic_only": True,
            "note": (
                "threshold-independent scores plus a test-fitted operating "
                "point; diagnostic only, not a deployable calibration"
            ),
        })
    return rows


def contrasts(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Single-factor differences that the factorial table makes available."""
    by = {r["cell"]: r for r in rows}

    def diff(name: str, holds: str, varies: str, a: str, b: str) -> list[dict[str, Any]]:
        if a not in by or b not in by:
            return []
        out = []
        for metric in ("d_prime", "tar_at_fmr_target", "auc"):
            va, vb = float(by[a][metric]), float(by[b][metric])
            out.append({
                "contrast": name,
                "holds_fixed": holds,
                "varies": varies,
                "metric": metric,
                "value_from": round(va, 6),
                "value_to": round(vb, 6),
                "delta": round(vb - va, 6),
                "pair_matched": False,
                "note": (
                    f"{by[a]['cell']} -> {by[b]['cell']}; full-sample comparison, "
                    "the two sides do not use an identical pair set"
                ),
            })
        return out

    out: list[dict[str, Any]] = []
    # Effect of removing alignment, data held fixed.
    out += diff("alignment_effect_on_clean_lfw", "LFW clean images",
                "alignment", "lfw_clean_aligned", "lfw_clean_nodetect")
    out += diff("alignment_effect_on_xqlfw", "XQLFW images",
                "alignment", "xqlfw_aligned", "xqlfw_nodetect")
    # Effect of the data, pipeline held fixed at no-detect.
    out += diff("data_effect_nodetect_lfw_to_survface", "no-detect pipeline",
                "dataset", "lfw_clean_nodetect", "survface_nodetect")
    out += diff("data_effect_nodetect_lfw_to_xqlfw", "no-detect pipeline",
                "dataset", "lfw_clean_nodetect", "xqlfw_nodetect")
    # The confounded comparison the thesis used to make, for reference.
    out += diff("confounded_original_comparison", "nothing (both factors vary)",
                "dataset AND alignment", "lfw_clean_aligned", "survface_nodetect")
    return out


def _write_csv(path: Path, rows: Sequence[dict[str, Any]],
               fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]],
                 contrast_rows: Sequence[dict[str, Any]],
                 common_rows: Sequence[dict[str, Any]] = ()) -> None:
    def pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%"

    html = [
        "<!doctype html><html lang='th'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Alignment Ablation</title>",
        "<style>body{font-family:Arial,'Leelawadee UI',sans-serif;margin:28px;"
        "line-height:1.5;color:#13202e;background:#f3f6f8}"
        "table{border-collapse:collapse;width:100%;font-size:14px;background:#fff;margin:10px 0 22px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8;font-size:12px;text-transform:uppercase;color:#53616a}"
        ".n{text-align:right;font-variant-numeric:tabular-nums}"
        ".warn{border-left:4px solid #a13b2b;background:#f8e2de;padding:10px 12px;"
        "border-radius:0 6px 6px 0;margin:12px 0}"
        ".note{color:#6b7780;font-size:13px}</style></head><body>",
        "<h1>Alignment Ablation: แยกผลของคุณภาพภาพออกจากผลของการ align</h1>",
        "<p>อ่านลงคอลัมน์ = ผลของ <b>ชุดข้อมูล</b> · อ่านข้ามแถว = ผลของ <b>การ align</b> "
        "ทุกเซลล์ใช้ pair protocol และโมเดลเดียวกัน</p>",
        "<table><thead><tr><th>ชุดข้อมูล</th><th>Pipeline</th><th class='n'>nG</th>"
        "<th class='n'>nI</th><th class='n'>AUC</th><th class='n'>EER</th>"
        "<th class='n'>d-prime</th><th class='n'>TAR ceiling @FMR 1%</th></tr></thead><tbody>",
    ]
    for r in rows:
        html.append(
            f"<tr><td>{r['data']}</td><td>{r['pipeline']}</td>"
            f"<td class='n'>{r['genuine_trials']}</td>"
            f"<td class='n'>{r['impostor_trials']}</td>"
            f"<td class='n'>{float(r['auc']):.4f}</td>"
            f"<td class='n'>{pct(r['eer'])}</td>"
            f"<td class='n'>{float(r['d_prime']):.3f}</td>"
            f"<td class='n'>{pct(r['tar_at_fmr_target'])}</td></tr>"
        )
    html.append("</tbody></table>")

    if common_rows:
        html.append("<h2>เทียบบนคู่เดียวกันเป๊ะ (common pair intersection)</h2>")
        html.append("<p>ตารางบนใช้จำนวนคู่ไม่เท่ากัน เพราะ detector ล้มเหลวบางภาพที่ pipeline no-detect "
                    "ยังฝังได้ ตารางนี้จึงจำกัดเฉพาะ pair_id ที่ <b>ทั้งสอง pipeline ประมวลผลสำเร็จ</b> "
                    "สิ่งเดียวที่ต่างกันระหว่างสองแถวคือกระบวนการเตรียมภาพ</p>")
        html.append("<table><thead><tr><th>Contrast</th><th>ชุดข้อมูล</th><th>Pipeline</th>"
                    "<th class='n'>nG</th><th class='n'>nI</th><th class='n'>ตัดออก (G/I)</th>"
                    "<th class='n'>AUC</th><th class='n'>EER</th><th class='n'>d-prime</th>"
                    "<th class='n'>TAR ceiling</th></tr></thead><tbody>")
        for r in common_rows:
            html.append(
                f"<tr><td>{r['contrast']}</td><td>{r['data']}</td><td>{r['pipeline']}</td>"
                f"<td class='n'>{r['genuine_trials']}</td>"
                f"<td class='n'>{r['impostor_trials']}</td>"
                f"<td class='n'>{r['dropped_genuine']} / {r['dropped_impostor']}</td>"
                f"<td class='n'>{float(r['auc']):.4f}</td>"
                f"<td class='n'>{pct(r['eer'])}</td>"
                f"<td class='n'>{float(r['d_prime']):.3f}</td>"
                f"<td class='n'>{pct(r['tar_at_fmr_target'])}</td></tr>"
            )
        html.append("</tbody></table>")
    html.append("<h2>ผลของปัจจัยเดียว</h2>")
    html.append("<table><thead><tr><th>Contrast</th><th>คุมอะไรไว้</th>"
                "<th>เปลี่ยนอะไร</th><th>Metric</th><th class='n'>จาก</th>"
                "<th class='n'>เป็น</th><th class='n'>delta</th>"
                "<th>pair matched</th></tr></thead><tbody>")
    for r in contrast_rows:
        if r["metric"] not in ("d_prime", "tar_at_fmr_target"):
            continue
        if r["metric"] == "d_prime":
            fmt = lambda v: f"{float(v):.3f}"          # noqa: E731
            delta = f"{float(r['delta']):+.3f}"
        else:
            fmt = pct
            delta = f"{float(r['delta']) * 100:+.2f} pp"
        html.append(
            f"<tr><td>{r['contrast']}</td><td>{r['holds_fixed']}</td>"
            f"<td>{r['varies']}</td><td>{r['metric']}</td>"
            f"<td class='n'>{fmt(r['value_from'])}</td>"
            f"<td class='n'>{fmt(r['value_to'])}</td>"
            f"<td class='n'>{delta}</td>"
            f"<td>{'คู่เดียวกันเป๊ะ' if str(r.get('pair_matched')).lower() == 'true' else 'คนละชุดคู่'}</td></tr>"
        )
    html.append("</tbody></table>")

    html.append(
        "<div class='warn'><b>ข้อจำกัดที่ต้องรายงานคู่กันเสมอ:</b> ภาพ LFW และ XQLFW "
        "เป็นภาพเต็มเฟรม การรัน no-detect จึงย่อทั้งภาพรวมพื้นหลัง ในขณะที่ภาพ SurvFace "
        "เป็นครอปใบหน้าอยู่แล้ว ผลของการ align ที่วัดได้ในตารางนี้จึงเป็น "
        "<b>ขอบเขตบน</b> ของผลที่มีจริงในการเทียบกับ SurvFace ไม่ใช่ค่าประมาณแบบจุด</div>"
    )
    html.append("<p class=note>ทุกแถวเป็น diagnostic: TAR ceiling วาง operating point "
                "โดยใช้ impostor score ของ test set จึงห้ามรายงานเป็นผลของวิธีที่ deploy ได้</p>")
    html.append("</body></html>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(out_dir: Path, *, outputs: Path = OUTPUTS,
        cells: Sequence[Cell] = DEFAULT_CELLS,
        fmr_target: float = 0.01) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = measure(outputs, cells, fmr_target=fmr_target)
    common_rows, common_deltas = measure_common_pairs(
        outputs, cells, fmr_target=fmr_target)
    contrast_rows = common_deltas + contrasts(rows)
    _write_csv(out_dir / "alignment_ablation.csv", rows, FIELDS)
    _write_csv(out_dir / "alignment_ablation_common_pairs.csv", common_rows,
               COMMON_FIELDS)
    _write_csv(out_dir / "alignment_ablation_contrasts.csv", contrast_rows,
               CONTRAST_FIELDS)
    _render_html(out_dir / "alignment_ablation.html", rows, contrast_rows,
                 common_rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive diagnostic; reads score files only, refits nothing",
        "cells": [c.__dict__ for c in cells],
        "fmr_target": fmr_target,
        "caveat": (
            "LFW/XQLFW images are full frames, so --no-detect resizes background "
            "as well; SurvFace images are already face crops. The measured "
            "alignment effect is an upper bound, not a point estimate."
        ),
        "pair_matched_contrasts": [c[0] for c in PAIRED_CONTRASTS],
        "outputs": ["alignment_ablation.csv", "alignment_ablation_common_pairs.csv",
                    "alignment_ablation_contrasts.csv",
                    "alignment_ablation.html", "alignment_ablation_manifest.json"],
    }
    (out_dir / "alignment_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", type=Path, default=OUTPUTS)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS / "alignment_ablation")
    p.add_argument("--fmr-target", type=float, default=0.01)
    a = p.parse_args(argv)
    manifest = run(a.out_dir, outputs=a.outputs, fmr_target=a.fmr_target)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
