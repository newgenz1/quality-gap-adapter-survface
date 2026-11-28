"""Audit whether XQLFW can be reported as a publish-valid benchmark.

XQLFW is derived from LFW.  A result is only independent when the identities
used for threshold calibration are disjoint from the identities in the XQLFW
test protocol.  This module writes a small audit report so the protocol status
is visible in HTML/CSV instead of being buried in a manifest warning.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.xqlfw_prepare import read_identities  # noqa: E402

CODE_VERSION = "xqlfw_protocol_audit.py/1.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_XQLFW = OUTPUTS / "xqlfw_experiment"
DEFAULT_OUT = OUTPUTS / "xqlfw_protocol_audit"

SUMMARY_FIELDS = [
    "calibration_source", "calibration_identities", "xqlfw_identities",
    "overlap_count", "status", "role_in_report", "recommended_action",
]


@dataclass(frozen=True)
class CalibrationSource:
    name: str
    identities_csv: Path


def _read_name(path: Path) -> str:
    return path.parent.name


def audit_source(source: CalibrationSource, xqlfw_identities: set[str]) -> dict[str, Any]:
    calibration_identities = read_identities(source.identities_csv)
    overlap = sorted(calibration_identities & xqlfw_identities)
    safe = len(overlap) == 0
    return {
        "calibration_source": source.name,
        "calibration_identities": len(calibration_identities),
        "xqlfw_identities": len(xqlfw_identities),
        "overlap_count": len(overlap),
        "overlap_examples": overlap[:30],
        "status": "PASS_DISJOINT" if safe else "FAIL_DIAGNOSTIC_ONLY",
        "role_in_report": (
            "publish-valid calibration source for XQLFW"
            if safe else
            "diagnostic only; do not report as independent XQLFW benchmark"
        ),
        "recommended_action": (
            "May evaluate XQLFW without identity-overlap leakage from this calibration source."
            if safe else
            "Rebuild the LFW calibration split excluding every XQLFW identity, or calibrate on a non-LFW dataset such as SurvFace."
        ),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_overlap_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["calibration_source", "identity"])
        writer.writeheader()
        for row in rows:
            for identity in row["overlap_examples"]:
                writer.writerow({
                    "calibration_source": row["calibration_source"],
                    "identity": identity,
                })


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    html = [
        "<!doctype html><meta charset='utf-8'><title>XQLFW Protocol Audit</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left;vertical-align:top}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>XQLFW Identity-Overlap Protocol Audit</h1>",
        "<p>XQLFW derive จาก LFW ดังนั้น calibration identities ต้องไม่ซ้ำกับ XQLFW identities "
        "ถ้าจะรายงานเป็น benchmark อิสระสำหรับตีพิมพ์</p>",
        "<table><thead><tr><th>Calibration source</th><th>Calibration identities</th>"
        "<th>XQLFW identities</th><th>Overlap</th><th>Status</th><th>ใช้ในรายงาน</th>"
        "<th>Action</th></tr></thead><tbody>",
    ]
    for row in rows:
        ok = row["status"] == "PASS_DISJOINT"
        html.append(
            f"<tr><td>{row['calibration_source']}</td>"
            f"<td>{row['calibration_identities']}</td>"
            f"<td>{row['xqlfw_identities']}</td>"
            f"<td>{row['overlap_count']}</td>"
            f"<td class={'pass' if ok else 'fail'}>{row['status']}</td>"
            f"<td>{row['role_in_report']}</td>"
            f"<td class=note>{row['recommended_action']}</td></tr>"
        )
    html.append("</tbody></table>")
    html.append(
        "<p class=note>Protocol ที่ปลอดภัยที่สุด: ใช้ SurvFace หรือชุดข้อมูลที่ไม่ derive จาก LFW "
        "เป็น calibration source เมื่อรายงาน XQLFW หรือ rebuild LFW dev โดย exclude identities ทั้งหมดของ XQLFW ก่อน calibrate threshold.</p>"
    )
    path.write_text("\n".join(html), encoding="utf-8")


def run(xqlfw_dir: Path = DEFAULT_XQLFW, out_dir: Path = DEFAULT_OUT,
        sources: Sequence[CalibrationSource] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    xqlfw_identities = read_identities(xqlfw_dir / "test_identities.csv")
    if sources is None:
        sources = [
            CalibrationSource("LFW dev / main_experiment",
                              OUTPUTS / "main_experiment" / "dev_identities.csv"),
            CalibrationSource("SurvFace dev / survface_calib",
                              OUTPUTS / "survface_calib" / "dev_identities.csv"),
        ]

    rows = [audit_source(source, xqlfw_identities) for source in sources]
    _write_csv(out_dir / "xqlfw_protocol_summary.csv", rows, SUMMARY_FIELDS)
    _write_overlap_csv(out_dir / "xqlfw_overlap_examples.csv", rows)
    _render_html(out_dir / "xqlfw_protocol_audit.html", rows)

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "xqlfw_dir": str(xqlfw_dir),
        "summary": rows,
        "outputs": [
            "xqlfw_protocol_summary.csv",
            "xqlfw_overlap_examples.csv",
            "xqlfw_protocol_audit.html",
            "xqlfw_protocol_audit.json",
        ],
    }
    (out_dir / "xqlfw_protocol_audit.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xqlfw-dir", type=Path, default=DEFAULT_XQLFW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--calibration-identities", type=Path, action="append",
                        default=None,
                        help="optional identity CSV; may be supplied multiple times")
    args = parser.parse_args(argv)
    sources = None
    if args.calibration_identities:
        sources = [
            CalibrationSource(_read_name(p), p)
            for p in args.calibration_identities
        ]
    manifest = run(args.xqlfw_dir, args.out_dir, sources=sources)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
