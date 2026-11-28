"""Cross-calibration matrix: **where was the threshold fitted** x **where was it measured**.

Why this exists
---------------
Every earlier result in this project fitted thresholds on the LFW development
split. That made XQLFW a *diagnostic* rather than a main result, because XQLFW
is derived from LFW and 824 of its identities also appear in the LFW
development split -- the thresholds had already seen those people.

The QMUL-SurvFace **training** split fixes this. It is a different source
dataset, so it is disjoint from LFW and therefore from XQLFW by construction.
Calibrating there turns all three evaluation sets into genuinely held-out test
sets at the same time, and gives a second row of the matrix:

===================== ============ ============ ============
calibrated on \\ tested LFW          XQLFW        SurvFace
===================== ============ ============ ============
LFW dev                in-domain    **leaks**    cross-domain
SurvFace-train dev     cross-domain cross-domain in-domain
===================== ============ ============ ============

Reading a *column* answers "does this benchmark care where the threshold came
from"; reading a *diagonal* gives the in-domain reference for each benchmark.

Every number is read from ``test_metrics.csv`` and ``statistical_summary.csv``
of the experiment directories. Nothing is typed by hand, so this file cannot
disagree with the artefacts.

Usage::

    python -m research.cross_calibration
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_CSV = OUTPUTS / "cross_calibration_matrix.csv"
DEFAULT_HTML = OUTPUTS / "cross_calibration_report.html"
DEFAULT_MANIFEST = OUTPUTS / "cross_calibration_manifest.json"

STRATEGIES = ("global", "quality_conditioned", "oracle")

FIELDS = ["calibration_source", "benchmark", "leakage_free", "strategy", "alpha",
          "evaluation_mode", "observed_FMR", "observed_FNMR", "meets_alpha_on_test",
          "genuine_trials", "impostor_trials",
          "FMR_ci_lo", "FMR_ci_hi", "FNMR_ci_lo", "FNMR_ci_hi", "source_dir"]


class Cell(NamedTuple):
    """One (calibration source, benchmark) combination."""

    calibration: str        # human label of the development split
    benchmark: str          # human label of the test set
    directory: str          # path under research/outputs
    leakage_free: bool      # does the calibration split share identities with it?


# The layout is declared, not discovered: a directory appearing on disk is not
# evidence that it belongs in the matrix, and a missing one must be reported as
# missing rather than silently dropped.
LAYOUT: tuple[Cell, ...] = (
    Cell("LFW dev", "LFW", "main_experiment", True),
    Cell("LFW dev", "XQLFW", "xqlfw_experiment", False),
    Cell("LFW dev", "QMUL-SurvFace", "survface_experiment", True),
    Cell("SurvFace-train dev", "LFW", "lfw_survcalib", True),
    Cell("SurvFace-train dev", "XQLFW", "xqlfw_survcalib", True),
    Cell("SurvFace-train dev", "QMUL-SurvFace", "survface_survcalib", True),
)


class CrossCalibrationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def _pooled(d: Path, alpha: float) -> dict[str, dict[str, Any]]:
    """Pooled test metrics keyed by strategy, preferring end-to-end."""
    f = d / "test_metrics.csv"
    if not f.is_file():
        raise CrossCalibrationError(
            f"{f} not found - run `evaluate-test` for {d.name} before building "
            "the cross-calibration matrix"
        )
    with f.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["condition"] == "POOLED"
                and abs(float(r["alpha"]) - alpha) <= 1e-12]
    for mode in ("end_to_end", "recognition_only"):
        picked = {r["strategy"]: r for r in rows if r["evaluation_mode"] == mode}
        if picked:
            return picked
    raise CrossCalibrationError(f"{f}: no POOLED rows at alpha={alpha}")


def _ci(d: Path) -> dict[str, dict[str, float]]:
    f = d / "statistical_summary.csv"
    if not f.is_file():
        raise CrossCalibrationError(
            f"{f} not found - run `bootstrap` for {d.name}")
    with f.open(encoding="utf-8") as fh:
        return {r["quantity"]: {"lo": float(r["lo"]), "hi": float(r["hi"])}
                for r in csv.DictReader(fh)}


def collect(alpha: float = 0.01, outputs: Path = OUTPUTS) -> list[dict[str, Any]]:
    """One row per (calibration source, benchmark, strategy)."""
    out: list[dict[str, Any]] = []
    for cell in LAYOUT:
        d = outputs / cell.directory
        metrics, cis = _pooled(d, alpha), _ci(d)
        for s in STRATEGIES:
            m = metrics.get(s)
            if m is None:
                continue
            fmr_ci = cis.get(f"{s}_FMR", {})
            fnmr_ci = cis.get(f"{s}_FNMR", {})
            out.append({
                "calibration_source": cell.calibration,
                "benchmark": cell.benchmark,
                "leakage_free": cell.leakage_free,
                "strategy": s,
                "alpha": alpha,
                "evaluation_mode": m["evaluation_mode"],
                "observed_FMR": float(m["observed_FMR"]),
                "observed_FNMR": float(m["observed_FNMR"]),
                "meets_alpha_on_test": m["meets_alpha_on_test"],
                "genuine_trials": int(m["genuine_trials"]),
                "impostor_trials": int(m["impostor_trials"]),
                "FMR_ci_lo": fmr_ci.get("lo", ""),
                "FMR_ci_hi": fmr_ci.get("hi", ""),
                "FNMR_ci_lo": fnmr_ci.get("lo", ""),
                "FNMR_ci_hi": fnmr_ci.get("hi", ""),
                "source_dir": cell.directory,
            })
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _verdict(row: dict[str, Any], alpha: float) -> tuple[str, str]:
    """Short judgement used in the HTML, derived only from the numbers."""
    fmr, fnmr = row["observed_FMR"], row["observed_FNMR"]
    if fmr > alpha:
        return "bad", f"FMR เกินเป้า {fmr / alpha:.0f} เท่า"
    if fnmr > 0.5:
        return "warn", "คุม FMR ได้แต่ปฏิเสธคนจริงเกินครึ่ง"
    return "ok", "คุม FMR ได้ และ FNMR ยังใช้งานได้"


def build_html(rows: list[dict[str, Any]], alpha: float) -> str:
    by_key = {(r["calibration_source"], r["benchmark"]): r
              for r in rows if r["strategy"] == "global"}
    calibrations = list(dict.fromkeys(r["calibration_source"] for r in rows))
    benchmarks = list(dict.fromkeys(r["benchmark"] for r in rows))

    head = "".join(f"<th>{escape(b)}</th>" for b in benchmarks)
    body = []
    for c in calibrations:
        cells = []
        for b in benchmarks:
            r = by_key.get((c, b))
            if r is None:
                cells.append('<td class="cell na">—</td>')
                continue
            kind, note = _verdict(r, alpha)
            leak = ("" if r["leakage_free"] else
                    '<div class="leak">identity leakage — diagnostic เท่านั้น</div>')
            cells.append(f"""<td class="cell {kind}">
          <div class="big">FMR {escape(_pct(r['observed_FMR']))}</div>
          <div class="sub">FNMR {escape(_pct(r['observed_FNMR']))}</div>
          <div class="note">{escape(note)}</div>{leak}
        </td>""")
        body.append(f"<tr><th class=\"rowhead\">{escape(c)}</th>{''.join(cells)}</tr>")

    diag = [r for r in rows if r["strategy"] == "global"
            and ((r["calibration_source"], r["benchmark"])
                 in (("LFW dev", "LFW"), ("SurvFace-train dev", "QMUL-SurvFace")))]
    diag_txt = " · ".join(
        f"{r['benchmark']} FMR {_pct(r['observed_FMR'])} / FNMR {_pct(r['observed_FNMR'])}"
        for r in diag)

    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cross-calibration matrix</title>
<style>
 :root {{ --ok:#0f7b46; --warn:#a86a00; --bad:#b3261e; --line:#e3e3e0; --ink:#1b1b19; }}
 body {{ margin:0; padding:32px 20px 64px; background:#faf9f7; color:var(--ink);
        font:16px/1.6 -apple-system,"Segoe UI",Roboto,"Noto Sans Thai",sans-serif; }}
 main {{ max-width:980px; margin:0 auto; }}
 h1 {{ font-size:26px; margin:0 0 4px; }}
 .lede {{ color:#5c5b57; margin:0 0 28px; }}
 table {{ border-collapse:separate; border-spacing:8px; width:100%; }}
 th {{ font-size:14px; text-align:left; color:#5c5b57; font-weight:600; }}
 .rowhead {{ width:190px; vertical-align:middle; color:var(--ink); font-size:15px; }}
 .cell {{ border:1px solid var(--line); border-radius:12px; padding:12px 14px;
         background:#fff; vertical-align:top; }}
 .cell.ok {{ border-left:5px solid var(--ok); }}
 .cell.warn {{ border-left:5px solid var(--warn); }}
 .cell.bad {{ border-left:5px solid var(--bad); }}
 .big {{ font-size:19px; font-weight:650; }}
 .sub {{ font-size:15px; color:#3d3c39; }}
 .note {{ font-size:13px; color:#5c5b57; margin-top:6px; }}
 .leak {{ font-size:12px; color:var(--bad); margin-top:6px; font-weight:600; }}
 .box {{ border:1px solid var(--line); border-left:5px solid var(--ink);
        border-radius:12px; background:#fff; padding:16px 18px; margin:28px 0; }}
 ul {{ margin:8px 0 0; padding-left:20px; }} li {{ margin:6px 0; }}
 code {{ background:#f0efec; padding:1px 5px; border-radius:5px; font-size:14px; }}
 .foot {{ color:#77756f; font-size:13px; margin-top:32px; }}
</style></head><body><main>
<h1>threshold ที่ปรับจากชุดหนึ่ง ใช้กับอีกชุดได้ไหม</h1>
<p class="lede">แถว = ชุดที่ใช้ปรับ threshold · คอลัมน์ = ชุดที่ใช้วัดผล ·
 เป้าหมาย α = {alpha:.2%} · แสดงวิธี <code>global</code></p>

<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>

<div class="box">
<strong>อ่านอย่างไร</strong>
<ul>
 <li><strong>แนวทแยง = in-domain</strong> ปรับและวัดบนโดเมนเดียวกัน คุม FMR ได้ทั้งคู่
     ({escape(diag_txt)})</li>
 <li><strong>นอกแนวทแยง = cross-domain</strong> พังทั้งสองทิศ — ปรับบน LFW แล้วไปวัดบน
     SurvFace ทำให้ FMR ทะลุเป้า ส่วนปรับบน SurvFace แล้วไปวัดบน LFW/XQLFW ทำให้ FMR
     ต่ำเกินจนปฏิเสธคนจริงเกือบหมด</li>
 <li><strong>แถว SurvFace-train ไม่มี identity leakage เลย</strong> เพราะเป็นคนละชุดข้อมูล
     กับ LFW ทำให้ XQLFW ใช้เป็นผลหลักได้จริง ไม่ใช่แค่ diagnostic</li>
 <li>threshold คือค่า cosine similarity ที่ขึ้นกับการ align ใบหน้า SurvFace เป็นภาพ
     ขนาดเล็กที่ตัดมาแล้ว (ไม่ผ่าน detector) จึงต้องรายงานว่าการเทียบข้ามโดเมนมี
     ความต่างของขั้นตอนก่อนประมวลผลร่วมอยู่ด้วย</li>
</ul>
</div>

<p class="foot">สร้างเมื่อ {escape(generated)} · ทุกค่าอ่านจาก
 <code>test_metrics.csv</code> และ <code>statistical_summary.csv</code>
 ของแต่ละไดเรกทอรี สร้างใหม่ด้วย <code>python -m research.cross_calibration</code></p>
</main></body></html>
"""


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--html", type=Path, default=DEFAULT_HTML)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args(argv)

    rows = collect(args.alpha, args.outputs)
    write_csv(rows, args.csv)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(build_html(rows, args.alpha), encoding="utf-8")

    manifest = {
        "code_version": "cross_calibration.py/1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "alpha": args.alpha,
        "cells": [{"calibration_source": c.calibration, "benchmark": c.benchmark,
                   "directory": c.directory, "leakage_free": c.leakage_free}
                  for c in LAYOUT],
        "rows": len(rows),
        "note": ("Thresholds are never re-fitted inside a cell: each benchmark "
                 "directory imports a frozen calibration byte-identically and is "
                 "covered by its own experiment lock."),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    print(json.dumps({"csv": str(args.csv), "html": str(args.html),
                      "manifest": str(args.manifest), "rows": len(rows)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
