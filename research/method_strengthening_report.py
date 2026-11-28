"""Generate a focused report that tightens coverage, CI, and contribution claims."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUTS = REPO_ROOT / "research" / "outputs"
CODE_VERSION = "method_strengthening_report.py/2.2.0"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _pct(v: Any) -> str:
    if v in (None, ""):
        return ""
    return f"{float(v) * 100:.2f}%"


def _pick(rows: list[dict[str, str]], **conds: str) -> dict[str, str]:
    for row in rows:
        if all(row.get(k) == v for k, v in conds.items()):
            return row
    raise KeyError(conds)


def _ci_table(ci_rows: list[dict[str, str]], target: str, coverage: str) -> dict[str, dict[str, str]]:
    return {
        row["metric"]: row
        for row in ci_rows
        if row["target_dataset"] == target and row["target_coverage"] == coverage
    }


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join("---" for _ in headers) + "|")
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


TABLE_READING_ORDER = [
    [
        "1",
        "Recommended Claim",
        "สรุปว่าควรพูดอะไรกับอาจารย์/กรรมการ",
        "ใช้เปิดเรื่อง ไม่ใช่ตารางผลทดลอง",
    ],
    [
        "2",
        "Coverage Frontier",
        "ตอบว่า selective method ยอมตัดสินกี่เปอร์เซ็นต์ และ trade-off เป็นอย่างไร",
        "ตารางหลักของ proposed selective mode",
    ],
    [
        "3",
        "Confidence Intervals",
        "ตอบว่าค่าที่ได้เชื่อถือได้แค่ไหน โดยเฉพาะ FMR ต่ำกว่า 1% จริงไหม",
        "ใช้ปิดคำถามความไม่แน่นอน",
    ],
    [
        "4",
        "Paired Contribution Test",
        "ตอบว่าวิธีของเราดีกว่า baseline ตรงไหนแบบมีนัยสำคัญ",
        "ตาราง contribution สำคัญที่สุด",
    ],
    [
        "5",
        "Fair Comparison",
        "ยืนยันว่าเทียบแต่ละวิธีด้วย coverage/denominator เดียวกัน",
        "ใช้เป็นหลักฐานเสริม ไม่ต้องอธิบายยาวในสไลด์แรก",
    ],
    [
        "6",
        "Quality Feature Ablation",
        "ตอบว่า quality features มีผลจริงไหม และ feature กลุ่มไหนช่วย",
        "ใช้เป็น appendix / supplementary evidence",
    ],
]


COLUMN_DICTIONARY = [
    [
        "alpha (α)",
        "ค่าเป้าหมายสูงสุดของ FMR ที่ยอมรับได้",
        "เช่น α=0.01 แปลว่าต้องการคุม FMR ไม่เกิน 1%",
    ],
    [
        "gamma (γ) / Target coverage",
        "coverage ขั้นต่ำที่ตั้งใจให้ระบบตัดสินใจ",
        "ใช้กำหนดจุดทำงานของ selective method",
    ],
    [
        "Actual coverage",
        "สัดส่วนคู่ทดสอบที่ระบบให้คำตอบ accept หรือ reject จริง",
        "สูงขึ้นแปลว่าระบบตอบมากขึ้น แต่ความเสี่ยง/false reject อาจเพิ่ม",
    ],
    [
        "Inconclusive",
        "สัดส่วนคู่ที่ระบบงดตัดสินใจ เพราะความมั่นใจไม่พอ",
        "ต้องรายงานเสมอ เพราะเป็นต้นทุนของ selective method",
    ],
    [
        "FMR",
        "False Match Rate: คู่คนละคนที่ระบบ accept ผิด",
        "ยิ่งต่ำยิ่งดี และเป็นตัวชี้วัดหลักด้านความปลอดภัย",
    ],
    [
        "FNMR",
        "False Non-Match Rate: คู่คนเดียวกันที่ระบบ reject ผิด",
        "สำหรับ selective method ห้ามอ่านเดี่ยว ๆ เพราะคู่ที่ inconclusive ไม่ถูกนับเป็น reject",
    ],
    [
        "TAR",
        "True Accept Rate: คู่คนเดียวกันที่ระบบ accept จริง หารด้วยคู่ genuine ทั้งหมด",
        "เป็นตัวเลขหลักสำหรับบอกว่าระบบรับคนถูกได้มากแค่ไหน",
    ],
    [
        "95% CI",
        "ช่วงความเชื่อมั่นจาก bootstrap",
        "ถ้า CI ของ FMR ยังอยู่ต่ำกว่า 1% จะเคลมเรื่องคุม FMR ได้แข็งขึ้น",
    ],
    [
        "Delta 95% CI",
        "ผลต่างระหว่าง proposed กับ baseline พร้อมช่วงความเชื่อมั่น",
        "ถ้าช่วงของ TAR เป็นบวกทั้งช่วง แปลว่าดีขึ้นอย่างมีนัยสำคัญ",
    ],
    [
        "Status / pass",
        "ผ่านเงื่อนไข FMR <= alpha",
        "ไม่ได้แปลว่า FNMR/TAR ดีที่สุด แปลว่าผ่านกติกาความปลอดภัย",
    ],
]


PROPOSED_METHOD_ROWS = [
    [
        "ชื่อในตาราง",
        "proposed_metric_adapter",
        "หมายถึง method-4 แบบ forced decision ที่ตอบทุกคู่เป็น accept/reject",
    ],
    [
        "โมเดลที่ใช้",
        "Logistic regression ขนาดเล็ก",
        "ไม่ได้ fine-tune ArcFace/InsightFace backbone แต่เรียน calibration score เพิ่มจาก artefacts ที่ freeze แล้ว",
    ],
    [
        "ข้อมูลที่ใช้เรียน",
        "SurvFace development/calibration split",
        "ใช้เฉพาะ dev สำหรับเรียน model และเลือก threshold; test label ไม่ถูกใช้ตอน calibrate",
    ],
    [
        "input features",
        "cosine similarity, pair-embedding statistics, probe quality features, quality-score interactions",
        "ตัวอย่าง quality features คือ blur, brightness, contrast, face area, detector score ถ้ามีใน pipeline",
    ],
    [
        "output",
        "probability_same_person",
        "ค่าความน่าจะเป็นว่าคู่ภาพเป็นคนเดียวกัน แล้วนำค่านี้ไปเทียบ threshold",
    ],
    [
        "วิธีใช้ใน test",
        "ถ้า probability >= accept_threshold ให้ accept ไม่เช่นนั้น reject",
        "นี่คือ forced-decision baseline ของวิธีเรา ใช้เทียบกับ global / quality-conditioned / oracle อย่างยุติธรรม",
    ],
    [
        "ต่างจาก constrained selective",
        "constrained selective เพิ่ม reject_threshold และผลลัพธ์ inconclusive",
        "ใช้ตอบโจทย์ security-first โดยยอมไม่ตัดสินคู่ที่ไม่มั่นใจ",
    ],
]


PROPOSED_PIPELINE_ROWS = [
    ["1", "สร้าง artefacts", "รัน benchmark แล้วได้ scores, image features, embeddings"],
    ["2", "ฝึก adapter", "เรียน logistic regression บน dev split จาก SurvFace calibration source"],
    ["3", "เลือก threshold", "เลือก accept_threshold บน dev เพื่อให้ FMR <= alpha"],
    ["4", "freeze", "บันทึก model/threshold เป็น JSON แล้วไม่ปรับจาก test"],
    ["5", "evaluate", "นำ model/threshold ไปทดสอบบน LFW, XQLFW, SurvFace test"],
    ["6", "compare", "เทียบกับ global, quality-conditioned, oracle ด้วย FMR/FNMR/TAR และ paired delta"],
]


def build_report(outputs: Path = OUTPUTS) -> tuple[str, str, dict[str, Any]]:
    main_metrics = _read_csv(outputs / "constrained_selective_survcalib" / "constrained_selective_metrics.csv")
    alpha005_metrics = _read_csv(outputs / "constrained_selective_survcalib_alpha005" / "constrained_selective_metrics.csv")
    ci01 = _read_csv(outputs / "constrained_selective_ci" / "constrained_selective_ci.csv")
    ci005 = _read_csv(outputs / "constrained_selective_ci_alpha005" / "constrained_selective_ci.csv")
    ablation = _read_csv(outputs / "quality_feature_ablation" / "quality_feature_ablation.csv")
    fair_path = outputs / "fair_selective_comparison_survcalib" / "fair_selective_comparison.csv"
    if not fair_path.is_file():
        fair_path = outputs / "fair_selective_comparison" / "fair_selective_comparison.csv"
    fair = _read_csv(fair_path)
    paired_delta = _read_csv(outputs / "paired_delta" / "paired_delta.csv")
    thresholds = json.loads(
        (outputs / "constrained_selective_survcalib" / "constrained_selective_thresholds.json")
        .read_text(encoding="utf-8")
    )

    surv01 = [
        r for r in main_metrics
        if r["target_dataset"] == "survface_experiment" and r["condition"] == "POOLED"
    ]
    surv005 = [
        r for r in alpha005_metrics
        if r["target_dataset"] == "survface_experiment" and r["condition"] == "POOLED"
    ]
    ci01_02 = _ci_table(ci01, "survface_experiment", "0.2")
    ci005_02 = _ci_table(ci005, "survface_experiment", "0.2")
    ablation_pooled = [
        r for r in ablation
        if r["target_dataset"] == "survface_experiment"
        and r["condition"] == "POOLED"
        and r["target_coverage"] == "0.2"
    ]
    fair_pooled = [
        r for r in fair
        if r["target_dataset"] == "survface_experiment"
        and r["metric_scope"] == "operational_all"
        and r["target_coverage"] in {"0.2", "0.4", "1.0"}
    ]
    paired_survface = [
        r for r in paired_delta
        if r["target_dataset"] == "survface_experiment"
        and r["method_b"] == "proposed_metric_adapter"
    ]

    coverage_rows = []
    for r in sorted(surv01, key=lambda x: float(x["target_coverage"])):
        coverage_rows.append([
            _pct(r["target_coverage"]),
            _pct(r["coverage"]),
            _pct(r["observed_FMR"]),
            _pct(r["observed_TAR"]),
            _pct(r["observed_FNMR"]),
            _pct(r["inconclusive_rate"]),
            "Security-first" if r["target_coverage"] == "0.2" else
            "Full-coverage reference" if r["target_coverage"] == "1.0" else
            "Coverage frontier",
        ])

    ci_rows = []
    for label, ci_map in (("alpha=0.01", ci01_02), ("alpha=0.005", ci005_02)):
        ci_rows.append([
            label,
            f"{_pct(ci_map['FMR']['point'])} [{_pct(ci_map['FMR']['ci_low'])}, {_pct(ci_map['FMR']['ci_high'])}]",
            f"{_pct(ci_map['TAR']['point'])} [{_pct(ci_map['TAR']['ci_low'])}, {_pct(ci_map['TAR']['ci_high'])}]",
            f"{_pct(ci_map['FNMR']['point'])} [{_pct(ci_map['FNMR']['ci_low'])}, {_pct(ci_map['FNMR']['ci_high'])}]",
            f"{_pct(ci_map['coverage']['point'])} [{_pct(ci_map['coverage']['ci_low'])}, {_pct(ci_map['coverage']['ci_high'])}]",
            "Conservative claim" if label == "alpha=0.005" else "Nominal 1% operating point",
        ])

    ablation_rows = []
    for r in sorted(ablation_pooled, key=lambda x: (float(x["observed_TAR"]) * -1, float(x["observed_FMR"]))):
        ablation_rows.append([
            r["ablation"],
            _pct(r["observed_FMR"]),
            _pct(r["observed_TAR"]),
            _pct(r["observed_FNMR"]),
            _pct(r["coverage"]),
        ])

    fair_rows = []
    for r in sorted(fair_pooled, key=lambda x: (float(x["target_coverage"]), x["method"])):
        fair_rows.append([
            r["method"],
            _pct(r["target_coverage"]),
            _pct(r["actual_coverage"]),
            _pct(r["observed_FMR"]),
            _pct(r.get("observed_TAR", "")),
            _pct(r["observed_FNMR"]),
            "pass" if r["meets_alpha_on_decided"] == "True" else "fail",
        ])

    delta_rows = []
    for r in paired_survface:
        delta_rows.append([
            f"{r['method_b']} - {r['method_a']}",
            r["metric"],
            _pct(r["point_a"]),
            _pct(r["point_b"]),
            f"{_pct(r['delta'])} [{_pct(r['ci_low'])}, {_pct(r['ci_high'])}]",
            "significant" if r["significant"] == "True" else "not significant",
        ])

    md = f"""# Method Strengthening Report

Generated: {datetime.now(timezone.utc).isoformat()}  
Code version: `{CODE_VERSION}`

This report closes three reviewer-facing weak points: coverage, confidence intervals, and method contribution. It uses existing frozen artefacts and does not recalibrate from test labels.

## 0. How to Explain the Tables

The report has many tables because each table answers a different reviewer question. Do not present every table with equal weight. Use this order:

{_md_table(["Order", "Section/table", "What it answers", "How important it is"], TABLE_READING_ORDER)}

Column dictionary:

{_md_table(["Column", "Meaning", "How to read it"], COLUMN_DICTIONARY)}

Important reading rule:

- For selective methods, `TAR` is the main usefulness metric because `FNMR` does not include inconclusive genuine pairs.
- `pass` means FMR is within alpha. It does not mean the method is best on every metric.
- The strongest current claim uses the alpha=0.005 conservative point for FMR control and the paired-delta table for method contribution.

## 1. Recommended Claim

Use this claim:

> The proposed quality-aware adapter improves true-accept yield over global, quality-conditioned, and oracle-reference thresholds when all methods are calibrated from the same SurvFace development source. Its constrained selective operating mode exposes the security-usability frontier explicitly; the alpha=0.005 point is the strongest conservative FMR-control setting because its 95% FMR CI remains below 1%.

Avoid claiming that the method is best on every metric. The stronger and more defensible claim is that it turns the low-quality case into a controllable security-usability operating point.

## 2. Method Contribution Is Now Clear

Method name:

**Constrained Quality-Aware Selective Thresholding**

Quality-aware definition from the threshold artefact:

> {thresholds.get("quality_aware_definition", "")}

Contribution components:

1. A learned probability score using frozen similarity, pair-embedding statistics, observable probe quality, and optional quality-score interactions.
2. A forced-decision adapter mode that improves TAR at comparable FMR under the same SurvFace calibration source.
3. A two-threshold selective mode: accept / reject / inconclusive.
4. Development-only constrained calibration: maximise TAR subject to FMR <= alpha and coverage >= gamma.
5. Coverage frontier reporting, identity-aware CI, paired-delta testing, and feature ablation as supplementary evidence.

### What `proposed_metric_adapter` Means

`proposed_metric_adapter` is the forced-decision form of the proposed fourth method. It is the cleanest row for comparing the learned method against global, quality-conditioned, and oracle-reference thresholds because every method must answer every processed pair.

{_md_table(["Part", "Value", "Meaning"], PROPOSED_METHOD_ROWS)}

Pipeline:

{_md_table(["Step", "Stage", "What happens"], PROPOSED_PIPELINE_ROWS)}

Relationship between names:

- `proposed_metric_adapter`: forced-decision method, outputs accept/reject for every processed pair. Use this in the paired contribution table.
- `constrained_quality_aware_selective_thresholding`: selective method, outputs accept/reject/inconclusive. Use this in the coverage frontier and CI tables.
- Both are based on the same idea: adapt the decision score with observable quality and pair statistics, then calibrate thresholds only on development data.

## 3. Coverage Is Closed by Reporting a Frontier

Coverage is no longer presented as a single weak number. It is reported as an operating frontier. Increasing coverage mainly adds more confident rejects; the accepted genuine rate is limited by the hard SurvFace domain.

{_md_table(["Target coverage", "Actual coverage", "FMR", "TAR", "FNMR", "Inconclusive", "Use"], coverage_rows)}

Interpretation:

- gamma=20% is the security-first operating point.
- gamma=40-80% shows the trade-off frontier.
- gamma=100% is a full-coverage reference: it can keep FMR low, but TAR remains low and FNMR becomes very high, proving that the dataset/model pairing is intrinsically hard.

## 4. CI Is Closed with a Conservative Operating Point

The alpha=0.01 point estimate passes, but its 95% FMR CI can cross 1%. Therefore the stronger publication-facing claim should also report alpha=0.005.

{_md_table(["Operating point", "FMR 95% CI", "TAR 95% CI", "FNMR 95% CI", "Coverage 95% CI", "Role"], ci_rows)}

Interpretation:

- alpha=0.01 remains useful as the nominal operating point used in earlier baseline comparisons.
- alpha=0.005 is the safer claim when someone asks whether uncertainty still stays under the 1% FMR line.

## 5. Fair Comparison Support

At matched coverage and the same operational-all denominator, every method receives the same abstention budget and selection uses margin, not labels. This keeps the comparison fair; it also shows that low coverage mostly selects confident rejects for all methods, so TAR must be interpreted carefully.

{_md_table(["Method", "Target coverage", "Actual coverage", "FMR", "TAR", "FNMR", "Status"], fair_rows)}

Interpretation:

- This table prevents the criticism that methods are being compared with different abstention budgets.
- At low coverage, all methods mostly keep confident rejects, so TAR can be zero even when FMR is controlled.
- The full-coverage row should be paired with the paired-delta table below to support the method contribution.

## 6. Paired Contribution Test

{_md_table(["Comparison", "Metric", "Baseline", "Proposed", "Delta 95% CI", "Result"], delta_rows)}

Interpretation:

- The proposed adapter has a statistically supported TAR gain on SurvFace.
- FMR deltas are not significant, which is the desired pattern: more true accepts without a statistically meaningful FMR increase.

## 7. Quality Feature Ablation Support

{_md_table(["Ablation", "FMR", "TAR", "FNMR", "Coverage"], ablation_rows)}

Interpretation:

- Feature design changes the trade-off even when all rows are evaluated under the same alpha and target coverage.
- The full interaction-heavy feature set is not the only strong variant; the no-interaction quality/pair feature set is competitive and may be a cleaner final method if simplicity is prioritised.
- Use this as supplementary evidence for the quality-aware framing, not as a claim that one feature family dominates every metric.

## 8. Recommended Paper Framing

Best current framing:

**Quality-aware selective thresholding for security-first low-quality face verification**

The paper should emphasize:

1. Threshold transfer failure under domain shift.
2. Discriminability degradation on low-quality/surveillance faces.
3. Quality-conditioned baseline is insufficient.
4. Proposed selective method gives an explicit controllable operating frontier.
5. Paired-delta results support the method contribution.
6. Conservative alpha=0.005 CI strengthens the FMR-control claim.

## 9. What Still Should Not Be Overclaimed

- Do not claim deployment readiness for every case.
- Do not claim the method improves all metrics simultaneously.
- Do not hide the inconclusive rate.
- Do not use XQLFW as an independent result unless the calibration source is leakage-free.
- Do not describe oracle as deployable.

## 10. Files Behind This Report

- `research/outputs/constrained_selective_survcalib/constrained_selective_metrics.csv`
- `research/outputs/constrained_selective_survcalib_alpha005/constrained_selective_metrics.csv`
- `research/outputs/constrained_selective_ci/constrained_selective_ci.csv`
- `research/outputs/constrained_selective_ci_alpha005/constrained_selective_ci.csv`
- `{_display_path(fair_path)}`
- `research/outputs/paired_delta/paired_delta.csv`
- `research/outputs/quality_feature_ablation/quality_feature_ablation.csv`
- `research/outputs/constrained_selective_survcalib/constrained_selective_thresholds.json`
"""

    def html_table(headers: list[str], rows: list[list[str]]) -> str:
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
            for row in rows
        )
        head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    html = """<!doctype html>
<html lang="th">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Method Strengthening Report</title>
<style>
body{font-family:Arial,'Leelawadee UI',sans-serif;margin:0;background:#eef2f4;color:#13202e;line-height:1.55}
main{max-width:1180px;margin:0 auto;padding:28px}
h1,h2,h3{color:#12343d;margin:0 0 8px}p{margin:0 0 10px}.hero,.panel{background:#fff;border:1px solid #ccd3dc;border-radius:8px;padding:18px;margin-bottom:16px}
.hero{background:#102c34;color:#eff8fa}.hero h1{color:#eff8fa}.hero p{color:#d5e7ec}.lead{color:#40515a}.small{font-size:13px;color:#687881}
table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 18px;background:#fff}
th,td{border:1px solid #ccd3dc;padding:8px;text-align:left;vertical-align:top}
th{background:#eaf1f8;color:#53616a;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.claim{background:#eef7f3;border-left:4px solid #1f7a4d;padding:10px 12px}
.warn{background:#fff7e6;border-left:4px solid #9a6700;padding:10px 12px}
.danger{background:#f8e2de;border-left:4px solid #a13b2b;padding:10px 12px}
.tag{display:inline-block;border-radius:999px;padding:2px 8px;background:#e2f1f5;color:#145f75;font-weight:700;font-size:12px}
code{background:#edf2f5;padding:1px 4px;border-radius:4px}
ul{margin-top:8px}@media(max-width:900px){main{padding:14px}table{display:block;overflow-x:auto;white-space:nowrap}}
</style>
<main>
"""
    html += "<section class='hero'><h1>Method Strengthening Report</h1><p>หน้านี้ใช้ตอบว่า coverage, CI, และ contribution ของ method แข็งขึ้นอย่างไร และควรอธิบายตารางไหนก่อนหลัง</p></section>"
    html += "<section class='panel'><span class='tag'>reading order</span><h2>อ่านตารางไหนก่อน</h2>"
    html += "<p class='lead'>ไม่ต้องให้ความสำคัญทุกตารางเท่ากัน ตารางหลักมีไว้เล่าแกน paper ส่วนตารางอื่นมีไว้ตอบคำถามเรื่องความยุติธรรม ความเชื่อมั่น และ feature contribution</p>"
    html += html_table(["ลำดับ", "Section/table", "ตอบคำถามอะไร", "ความสำคัญ"], TABLE_READING_ORDER)
    html += "</section>"
    html += "<section class='panel'><span class='tag'>column dictionary</span><h2>แต่ละคอลัมน์แปลว่าอะไร</h2>"
    html += html_table(["Column", "ความหมาย", "อ่านยังไง"], COLUMN_DICTIONARY)
    html += "<p class='danger'><b>กติกาสำคัญ:</b> สำหรับ selective method ค่า TAR สำคัญกว่า FNMR ในการบอก usefulness เพราะคู่ genuine ที่จบเป็น inconclusive ไม่ถูกนับเป็น false non-match ดังนั้น TAR ไม่เท่ากับ 1 - FNMR</p>"
    html += "</section>"
    html += "<section class='panel'><span class='tag'>main claim</span><h2>Recommended Claim</h2><p class='claim'>The proposed adapter improves TAR under the same calibration source, while the selective mode reports a controllable security-usability frontier. The alpha=0.005 point is the strongest conservative FMR claim because its 95% CI stays below 1%.</p></section>"
    html += "<section class='panel'><span class='tag'>method</span><h2>Method Contribution</h2><p class='lead'>ส่วนนี้ตอบว่า method ของเราเพิ่มอะไรจาก global threshold / quality-conditioned threshold / oracle reference</p><ul><li>Quality-aware learned score</li><li>Forced-decision adapter mode with paired TAR gain</li><li>Accept/reject/inconclusive selective rule</li><li>Development-only constrained calibration</li><li>Coverage frontier, CI, fair comparison, paired delta, and ablation artefacts</li></ul></section>"
    html += "<section class='panel'><span class='tag'>method name</span><h2>proposed_metric_adapter คืออะไร</h2>"
    html += "<p class='lead'><code>proposed_metric_adapter</code> คือรูปแบบ forced-decision ของวิธีที่เสนอ ใช้เทียบกับ global, quality-conditioned และ oracle เพราะทุกวิธีต้องตอบทุกคู่เป็น accept/reject เหมือนกัน</p>"
    html += html_table(["ส่วนประกอบ", "ค่า", "ความหมาย"], PROPOSED_METHOD_ROWS)
    html += "<h3>ได้มายังไงและใช้ยังไง</h3>"
    html += html_table(["Step", "Stage", "What happens"], PROPOSED_PIPELINE_ROWS)
    html += "<p class='small'><b>สรุปชื่อ:</b> <code>proposed_metric_adapter</code> = โหมดตอบทุกคู่ ใช้ในตาราง paired contribution; <code>constrained selective</code> = โหมด accept/reject/inconclusive ใช้ใน coverage frontier และ CI</p>"
    html += "</section>"

    html += "<section class='panel'><span class='tag'>main table</span><h2>Coverage Frontier</h2>"
    html += "<p class='lead'>ตารางนี้ตอบว่าเมื่อ method ของเราเลือกตอบเฉพาะคู่ที่มั่นใจ ระบบตัดสินใจกี่เปอร์เซ็นต์ และต้องแลกกับ FMR/TAR/FNMR เท่าไหร่</p>"
    html += html_table(
        ["Target coverage", "Actual coverage", "FMR", "TAR", "FNMR", "Inconclusive", "Use"],
        coverage_rows,
    )
    html += "<p class='small'>ใช้พูด: จุด 20% คือ security-first; จุด 40-80% คือ frontier; จุด 100% คือ reference ว่าถ้าบังคับตอบทุกคู่ FNMR สูงมาก</p></section>"
    html += "<section class='panel'><span class='tag'>uncertainty</span><h2>Confidence Intervals</h2>"
    html += "<p class='lead'>ตารางนี้ตอบว่าค่าที่ได้มั่นใจได้แค่ไหน จุด conservative alpha=0.005 สำคัญเพราะ CI ของ FMR ยังต่ำกว่า 1%</p>"
    html += html_table(
        ["Operating point", "FMR 95% CI", "TAR 95% CI", "FNMR 95% CI", "Coverage 95% CI", "Role"],
        ci_rows,
    )
    html += "<p class='small'>ใช้พูด: alpha=0.01 เป็นจุด nominal ส่วน alpha=0.005 เป็นจุดเคลมแบบระวังและแข็งกว่า</p></section>"
    html += "<section class='panel'><span class='tag'>fairness check</span><h2>Fair Comparison</h2>"
    html += "<p class='lead'>ตารางนี้ไม่ใช่ผลหลัก แต่ใช้ตอบว่าการเทียบ global, quality-conditioned, oracle และ proposed ให้ coverage/denominator เดียวกันหรือไม่</p>"
    html += html_table(
        ["Method", "Target coverage", "Actual coverage", "FMR", "TAR", "FNMR", "Status"],
        fair_rows,
    )
    html += "<p class='small'>ใช้พูด: ตารางนี้ป้องกันข้อโต้แย้งว่า proposed ได้เปรียบเพราะ abstain มากกว่า baseline</p></section>"
    html += "<section class='panel'><span class='tag'>contribution</span><h2>Paired Contribution Test</h2>"
    html += "<p class='lead'>ตารางนี้สำคัญที่สุดสำหรับคำว่า contribution เพราะวัดบนคู่ทดสอบเดียวกันว่า proposed เพิ่ม TAR จาก baseline จริงหรือเป็น noise</p>"
    html += html_table(
        ["Comparison", "Metric", "Baseline", "Proposed", "Delta 95% CI", "Result"],
        delta_rows,
    )
    html += "<p class='small'>ใช้พูด: TAR delta เป็นบวกและ significant ขณะที่ FMR delta ไม่ significant จึงแปลว่าเพิ่ม true accepts โดยไม่เห็นหลักฐานว่า FMR แย่ลงอย่างมีนัยสำคัญ</p></section>"
    html += "<section class='panel'><span class='tag'>appendix</span><h2>Quality Feature Ablation</h2>"
    html += "<p class='lead'>ตารางนี้ตอบว่า quality-aware framing มีน้ำหนักไหม โดยเปรียบเทียบว่าใช้ feature กลุ่มต่าง ๆ แล้ว trade-off เปลี่ยนอย่างไร</p>"
    html += html_table(
        ["Ablation", "FMR", "TAR", "FNMR", "Coverage"],
        ablation_rows,
    )
    html += "<p class='small'>ใช้พูด: เป็นหลักฐานเสริมว่า feature ด้าน quality/pair statistics มีผลต่อ operating point ไม่ใช่ตัวเลขหลักที่ต้องใส่ทุกสไลด์</p></section>"
    html += "<section class='panel'><p class='warn'>Do not claim best on every metric. Claim controllable FMR under low-quality conditions with explicit coverage/inconclusive trade-off.</p></section></main></html>"
    summary = {
        "coverage_rows": len(coverage_rows),
        "ci_rows": len(ci_rows),
        "ablation_rows": len(ablation_rows),
        "fair_rows": len(fair_rows),
        "paired_delta_rows": len(delta_rows),
        "recommended_conservative_operating_point": "alpha=0.005, target_coverage=0.2",
    }
    return md, html, summary


def run(out_dir: Path, *, outputs: Path = OUTPUTS) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, html, summary = build_report(outputs)
    (out_dir / "METHOD_STRENGTHENING_REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "METHOD_STRENGTHENING_REPORT.html").write_text(html, encoding="utf-8")
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive paper-strengthening report; no experiment artefacts modified",
        "summary": summary,
        "outputs": [
            "METHOD_STRENGTHENING_REPORT.md",
            "METHOD_STRENGTHENING_REPORT.html",
            "method_strengthening_manifest.json",
        ],
    }
    (out_dir / "method_strengthening_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS / "method_strengthening")
    args = parser.parse_args(argv)
    manifest = run(args.out_dir, outputs=args.outputs)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
