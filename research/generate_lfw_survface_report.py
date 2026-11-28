"""Generate a readable browser report and proposal insert for LFW + SurvFace."""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "research" / "outputs"
LFW_DIR = OUT_ROOT / "main_experiment"
SURV_DIR = OUT_ROOT / "survface_experiment"
XQLFW_DIR = OUT_ROOT / "xqlfw_experiment"
REPORT_HTML = OUT_ROOT / "lfw_survface_benchmark_report.html"
PROPOSAL_MD = OUT_ROOT / "proposal_lfw_survface_insert.md"
REFERENCES_MD = OUT_ROOT / "references_ieee.md"
RELATED_STUDIES_MD = OUT_ROOT / "related_studies.md"

REFERENCE_ENTRIES = [
    'G. B. Huang, M. Ramesh, T. Berg, and E. Learned-Miller, “Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments,” University of Massachusetts Amherst, Technical Report 07-49, 2007.',
    'J. Deng, J. Guo, N. Xue, and S. Zafeiriou, “ArcFace: Additive Angular Margin Loss for Deep Face Recognition,” in 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 4690-4699.',
    'H.-R. Chou, J.-H. Lee, Y.-M. Chan, and C.-S. Chen, “Data-specific Adaptive Threshold for Face Recognition and Authentication,” in 2019 IEEE Conference on Multimedia Information Processing and Retrieval (MIPR), 2019, pp. 153-156.',
    'P. Terhörst, J. N. Kolf, N. Damer, F. Kirchbuchner, and A. Kuijper, “SER-FIQ: Unsupervised Estimation of Face Image Quality Based on Stochastic Embedding Robustness,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020, pp. 5651-5660.',
    'T. Schlett, C. Rathgeb, O. Henniger, J. Galbally, J. Fierrez, and C. Busch, “Face Image Quality Assessment: A Literature Survey,” ACM Computing Surveys, vol. 54, no. 10s, Article 210, pp. 1-49, 2022.',
    'M. Kim, A. K. Jain, and X. Liu, “AdaFace: Quality Adaptive Margin for Face Recognition,” in 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022, pp. 18729-18738.',
    'P. Terhörst, M. Ihlefeld, M. Huber, N. Damer, F. Kirchbuchner, K. Raja, and A. Kuijper, “QMagFace: Simple and Accurate Quality-Aware Face Recognition,” in 2023 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2023, pp. 3484-3494.',
    'Z. Cheng, X. Zhu, and S. Gong, “Surveillance Face Recognition Challenge,” arXiv:1804.09691, 2018.',
    'Z. Cheng, X. Zhu, and S. Gong, “Low-Resolution Face Recognition,” in Computer Vision – ACCV 2018 Workshops, 2019, pp. 605-621.',
    'M. Knoche, S. Hörmann, and G. Rigoll, “Cross-Quality LFW: A Database for Analyzing Cross-Resolution Image Face Recognition in Unconstrained Environments,” in 2021 16th IEEE International Conference on Automatic Face and Gesture Recognition (FG 2021), 2021, pp. 1-5.',
    'J. Deng, J. Guo, Y. Zhou, J. Yu, I. Kotsia, and S. Zafeiriou, “RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020.',
]

RELATED_STUDY_PARAGRAPHS = [
    "งานวิจัยด้านการยืนยันใบหน้าแบบ 1:1 มักใช้ชุดข้อมูล Labeled Faces in the Wild (LFW) เป็น benchmark พื้นฐานสำหรับประเมินระบบรู้จำใบหน้าในสภาวะที่ไม่ถูกควบคุมอย่างสมบูรณ์ [1] ขณะที่โมเดลรู้จำใบหน้าสมัยใหม่ เช่น ArcFace ใช้แนวคิด additive angular margin loss เพื่อให้ embedding ของบุคคลเดียวกันอยู่ใกล้กันและบุคคลต่างกันแยกออกจากกันได้ดีขึ้น [2] งานวิจัยนี้จึงใช้แนวคิด face embedding และ cosine similarity เป็นฐานในการเปรียบเทียบคู่ใบหน้า",
    "ในด้านการกำหนด threshold มีงานที่ศึกษาการใช้ค่า threshold แบบปรับตามข้อมูลเฉพาะของระบบ แทนการใช้ค่าเดียวตายตัวกับทุกสถานการณ์ [3] อย่างไรก็ตาม งานดังกล่าวไม่ได้เน้นเฉพาะผลของคุณภาพภาพต่อ threshold ในบริบทภาพความละเอียดต่ำ ดังนั้นงานวิจัยนี้จึงมุ่งศึกษา quality-conditioned threshold calibration เพื่อดูว่าการแบ่ง threshold ตามคุณภาพภาพช่วยควบคุม FMR และ FNMR ได้อย่างไร",
    "งานด้าน face image quality assessment เช่น SER-FIQ และงานสำรวจ FIQA ชี้ให้เห็นว่าคุณภาพของภาพใบหน้ามีผลต่อความน่าเชื่อถือของการรู้จำใบหน้า [4], [5] แนวคิดนี้สอดคล้องกับงานวิจัยนี้ที่นำค่าคุณภาพภาพ เช่น blur, brightness และ contrast มาใช้ประกอบการกำหนด threshold แทนการใช้คุณภาพภาพเพื่อวิเคราะห์หรือคัดภาพเพียงอย่างเดียว",
    "นอกจากนี้ยังมีงาน quality-aware face recognition เช่น AdaFace และ QMagFace ที่นำคุณภาพภาพเข้าไปเกี่ยวข้องกับขั้นตอนการเรียนรู้ของโมเดลหรือการคำนวณคะแนนความคล้ายคลึง [6], [7] ความแตกต่างสำคัญของงานวิจัยนี้คือไม่ได้เสนอโมเดลรู้จำใบหน้าใหม่หรือ train model ใหม่ แต่ศึกษา threshold calibration layer ที่สามารถนำไปวางบนระบบ face verification เดิมได้ง่ายกว่า",
    "สำหรับภาพความละเอียดต่ำและภาพจากกล้องวงจรปิด งาน SurvFace และ low-resolution face recognition แสดงให้เห็นว่าการรู้จำใบหน้าจาก surveillance image มีความยากสูงกว่าภาพใบหน้าทั่วไปมาก [8], [9] งานวิจัยนี้จึงใช้ QMUL-SurvFace เป็น benchmark ภาพความละเอียดต่ำจริง เพื่อประเมินว่า threshold ที่ calibrate จาก LFW สามารถ generalize ไปยังภาพ surveillance จริงได้มากน้อยเพียงใด",
    "ชุดข้อมูล XQLFW ถูกเสนอเพื่อวิเคราะห์การรู้จำใบหน้าแบบ cross-resolution บน LFW [10] ซึ่งเกี่ยวข้องกับโจทย์ภาพคุณภาพต่างกันหรือความละเอียดต่างกันโดยตรง อย่างไรก็ตาม ในการทดลองเบื้องต้นของงานนี้พบ identity overlap ระหว่าง XQLFW กับ LFW split ที่ใช้ calibrate threshold จึงยังไม่ใช้ XQLFW เป็นผลหลักจนกว่าจะออกแบบ protocol ที่ป้องกันข้อมูลรั่วไหลได้",
    "ในด้านการตรวจจับและจัดแนวใบหน้า งาน RetinaFace เป็นหนึ่งในแนวทางตรวจจับใบหน้าที่ใช้กันอย่างแพร่หลายสำหรับ pipeline แบบ end-to-end [11] งานวิจัยนี้จึงแยกการประเมินเป็นสองลักษณะ ได้แก่ LFW แบบ end-to-end ที่รวม detection และ alignment กับ QMUL-SurvFace แบบ recognition-only/no-detect เนื่องจาก SurvFace ให้ภาพใบหน้า crop ความละเอียดต่ำมาแล้ว",
]

DATASET_LABELS = {
    "lfw": "LFW แบบลดความละเอียดสังเคราะห์",
    "xqlfw": "XQLFW cross-quality (diagnostic)",
    "survface": "QMUL-SurvFace ภาพความละเอียดต่ำจริง",
}

MODE_LABELS = {
    "lfw": "end-to-end: ตรวจจับใบหน้า + จัดแนว + ยืนยัน",
    "xqlfw": "end-to-end / clean-only: ใช้ degradation ของ XQLFW",
    "survface": "recognition-only / no-detect: ใช้ภาพใบหน้า crop",
}

STRATEGY_LABELS = {
    "global": "global",
    "quality_conditioned": "quality-conditioned",
    "oracle": "oracle",
}

STRATEGY_NOTES = {
    "global": "ใช้ threshold ค่าเดียวกับทุกภาพ",
    "quality_conditioned": "เลือก threshold ตามระดับคุณภาพของภาพ",
    "oracle": "ค่าอ้างอิงเชิงวิเคราะห์ ยังไม่ใช่วิธี deploy จริง",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_rows(path: Path, mode: str) -> list[dict[str, str]]:
    rows = read_csv(path / "test_metrics.csv")
    return [
        row for row in rows
        if row["condition"] == "POOLED" and row["evaluation_mode"] == mode
    ]


def ci_rows(path: Path) -> dict[str, dict[str, str]]:
    return {row["quantity"]: row for row in read_csv(path / "statistical_summary.csv")}


def pct(x: str | float) -> str:
    return f"{float(x) * 100:.2f}%"


def esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def strategy_label(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy)


def strategy_note(strategy: str) -> str:
    return STRATEGY_NOTES.get(strategy, "")


def status_badge(passed: bool) -> str:
    label = "ผ่าน" if passed else "ไม่ผ่าน"
    klass = "pass" if passed else "fail"
    return f'<span class="badge {klass}">{label}</span>'


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{esc(header)}</th>" for header in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


def metric_table_rows(dataset_key: str, rows: list[dict[str, str]], *, html_cells: bool) -> list[list[str]]:
    rendered: list[list[str]] = []
    for row in rows:
        passed = row["meets_alpha_on_test"] == "True"
        status = status_badge(passed) if html_cells else ("ผ่าน" if passed else "ไม่ผ่าน")
        strategy = row["strategy"]
        strategy_text = strategy_label(strategy)
        note_text = strategy_note(strategy)
        if html_cells:
            rendered.append([
                esc(DATASET_LABELS[dataset_key]),
                esc(MODE_LABELS[dataset_key]),
                f"<strong>{esc(strategy_text)}</strong><br><span class=\"muted\">{esc(note_text)}</span>",
                esc(pct(row["observed_FMR"])),
                esc(pct(row["observed_FNMR"])),
                esc(pct(row["observed_TAR"])),
                status,
            ])
        else:
            rendered.append([
                DATASET_LABELS[dataset_key],
                MODE_LABELS[dataset_key],
                f"{strategy_text} ({note_text})",
                pct(row["observed_FMR"]),
                pct(row["observed_FNMR"]),
                pct(row["observed_TAR"]),
                status,
            ])
    return rendered


def delta_ci_rows(lfw_ci: dict[str, dict[str, str]],
                  surv_ci: dict[str, dict[str, str]],
                  xqlfw_ci: dict[str, dict[str, str]] | None = None) -> list[list[str]]:
    rows = [
        [
            "LFW",
            "delta FMR",
            "quality-conditioned − global",
            f"{pct(lfw_ci['delta_FMR_quality_minus_global']['lo'])} ถึง "
            f"{pct(lfw_ci['delta_FMR_quality_minus_global']['hi'])}",
            "ลด FMR เล็กน้อย และช่วง CI ไม่คร่อม 0",
        ],
        [
            "LFW",
            "delta FNMR",
            "quality-conditioned − global",
            f"{pct(lfw_ci['delta_FNMR_quality_minus_global']['lo'])} ถึง "
            f"{pct(lfw_ci['delta_FNMR_quality_minus_global']['hi'])}",
            "ลด FNMR เล็กน้อย และช่วง CI ไม่คร่อม 0",
        ],
        [
            "QMUL-SurvFace",
            "delta FMR",
            "quality-conditioned − global",
            f"{pct(surv_ci['delta_FMR_quality_minus_global']['lo'])} ถึง "
            f"{pct(surv_ci['delta_FMR_quality_minus_global']['hi'])}",
            "ลด false accept ได้ชัดเจน",
        ],
        [
            "QMUL-SurvFace",
            "delta FNMR",
            "quality-conditioned − global",
            f"{pct(surv_ci['delta_FNMR_quality_minus_global']['lo'])} ถึง "
            f"{pct(surv_ci['delta_FNMR_quality_minus_global']['hi'])}",
            "เพิ่ม false reject จึงเป็น trade-off สำคัญ",
        ],
    ]
    if xqlfw_ci is not None:
        rows.extend([
            [
                "XQLFW diagnostic",
                "delta FMR",
                "quality-conditioned − global",
                f"{pct(xqlfw_ci['delta_FMR_quality_minus_global']['lo'])} ถึง "
                f"{pct(xqlfw_ci['delta_FMR_quality_minus_global']['hi'])}",
                "ช่วง CI คร่อม 0 จึงยังไม่ชัดว่าลด FMR จริงใน run นี้",
            ],
            [
                "XQLFW diagnostic",
                "delta FNMR",
                "quality-conditioned − global",
                f"{pct(xqlfw_ci['delta_FNMR_quality_minus_global']['lo'])} ถึง "
                f"{pct(xqlfw_ci['delta_FNMR_quality_minus_global']['hi'])}",
                "เพิ่ม false reject ชัดเจน แต่ผลนี้เป็น diagnostic only",
            ],
        ])
    return rows


def escaped_rows(rows: list[list[str]]) -> list[list[str]]:
    return [[esc(cell) for cell in row] for row in rows]


def reference_html() -> str:
    items = "\n".join(
        f'<p class="reference">[{idx}] {esc(entry)}</p>'
        for idx, entry in enumerate(REFERENCE_ENTRIES, start=1)
    )
    return items


def reference_markdown() -> str:
    lines = ["# เอกสารที่อ้างอิง", ""]
    lines.extend(
        f"[{idx}] {entry}" for idx, entry in enumerate(REFERENCE_ENTRIES, start=1)
    )
    lines.append("")
    return "\n\n".join(lines)


def related_studies_html() -> str:
    return "\n".join(f"<p>{esc(paragraph)}</p>" for paragraph in RELATED_STUDY_PARAGRAPHS)


def related_studies_markdown() -> str:
    lines = ["# การศึกษาที่เกี่ยวข้อง", ""]
    lines.extend(RELATED_STUDY_PARAGRAPHS)
    lines.append("")
    lines.append("## เอกสารที่อ้างอิง")
    lines.append("")
    lines.extend(
        f"[{idx}] {entry}" for idx, entry in enumerate(REFERENCE_ENTRIES, start=1)
    )
    lines.append("")
    return "\n\n".join(lines)


def main() -> None:
    lfw_metrics = metric_rows(LFW_DIR, "end_to_end")
    surv_metrics = metric_rows(SURV_DIR, "recognition_only")
    xqlfw_available = (XQLFW_DIR / "test_metrics.csv").is_file()
    xqlfw_metrics = metric_rows(XQLFW_DIR, "end_to_end") if xqlfw_available else []
    lfw_ci = ci_rows(LFW_DIR)
    surv_ci = ci_rows(SURV_DIR)
    xqlfw_ci = ci_rows(XQLFW_DIR) if xqlfw_available else None
    xqlfw_manifest = read_json(XQLFW_DIR / "xqlfw_manifest.json") if xqlfw_available else {}
    xqlfw_feature_manifest = (
        read_json(XQLFW_DIR / "test_features_manifest.json")
        if xqlfw_available else {}
    )
    surv_manifest = read_json(SURV_DIR / "survface_manifest.json")
    surv_feature_manifest = read_json(SURV_DIR / "test_features_manifest.json")
    surv_lock = read_json(SURV_DIR / "experiment_lock.json")
    lfw_lock = read_json(LFW_DIR / "experiment_lock.json")

    html_metric_rows = (
        metric_table_rows("lfw", lfw_metrics, html_cells=True)
        + (metric_table_rows("xqlfw", xqlfw_metrics, html_cells=True)
           if xqlfw_available else [])
        + metric_table_rows("survface", surv_metrics, html_cells=True)
    )
    md_metric_rows = (
        metric_table_rows("lfw", lfw_metrics, html_cells=False)
        + (metric_table_rows("xqlfw", xqlfw_metrics, html_cells=False)
           if xqlfw_available else [])
        + metric_table_rows("survface", surv_metrics, html_cells=False)
    )

    ci_rows_display = delta_ci_rows(lfw_ci, surv_ci, xqlfw_ci)
    html_ci_rows = escaped_rows(ci_rows_display)
    md_ci_rows = [[str(cell) for cell in row] for row in ci_rows_display]

    artefact_rows = [
        ["LFW", "ผลหลัก", "research/outputs/main_experiment/test_metrics.csv"],
        ["LFW", "ช่วงความเชื่อมั่น", "research/outputs/main_experiment/statistical_summary.csv"],
        ["LFW", "experiment lock", "research/outputs/main_experiment/experiment_lock.json"],
        ["XQLFW", "ผล diagnostic", "research/outputs/xqlfw_experiment/test_metrics.csv"],
        ["XQLFW", "ช่วงความเชื่อมั่น diagnostic", "research/outputs/xqlfw_experiment/statistical_summary.csv"],
        ["XQLFW", "manifest พร้อม leakage warning", "research/outputs/xqlfw_experiment/xqlfw_manifest.json"],
        ["XQLFW", "experiment lock", "research/outputs/xqlfw_experiment/experiment_lock.json"],
        ["QMUL-SurvFace", "ผลหลัก", "research/outputs/survface_experiment/test_metrics.csv"],
        ["QMUL-SurvFace", "ช่วงความเชื่อมั่น", "research/outputs/survface_experiment/statistical_summary.csv"],
        ["QMUL-SurvFace", "protocol manifest", "research/outputs/survface_experiment/survface_manifest.json"],
        ["QMUL-SurvFace", "feature manifest", "research/outputs/survface_experiment/test_features_manifest.json"],
        ["QMUL-SurvFace", "experiment lock", "research/outputs/survface_experiment/experiment_lock.json"],
    ]

    related_work_rows = [
        [
            "Adaptive threshold",
            "ปรับ threshold ตามข้อมูลหรือสถานการณ์ของระบบ",
            "งานนี้เจาะเฉพาะคุณภาพภาพในงาน 1:1 low-resolution face verification",
            "แนวคิด adaptive threshold ไม่ใช่ของใหม่ จึงต้องขายที่ขอบเขตและ protocol",
        ],
        [
            "QMagFace / AdaFace",
            "นำคุณภาพภาพเข้าไปเกี่ยวกับ score, loss หรือ model training",
            "งานนี้ไม่ train model ใหม่ ใช้เป็น threshold calibration layer บนระบบเดิมได้",
            "อาจให้ performance ไม่สูงเท่าวิธีที่ออกแบบระดับโมเดลโดยตรง",
        ],
        [
            "FIQA / SER-FIQ",
            "ประเมินคุณภาพภาพใบหน้าเพื่อ reject หรือวิเคราะห์ความเหมาะสมของภาพ",
            "งานนี้นำคุณภาพภาพไปใช้ตัดสิน threshold โดยตรง ไม่ใช่แค่คัดภาพทิ้ง",
            "quality score ตอนนี้ยังเป็นตัวชี้วัดพื้นฐาน เช่น blur, brightness, contrast",
        ],
        [
            "Low-resolution FR / super-resolution",
            "ปรับปรุงภาพหรือ train model ให้ทนต่อภาพความละเอียดต่ำ",
            "งานนี้เบากว่าและอธิบายได้ง่าย เพราะศึกษา decision threshold หลัง embedding",
            "ไม่ได้แก้ embedding ที่เสียจากภาพความละเอียดต่ำโดยตรง",
        ],
        [
            "QMUL-SurvFace benchmark",
            "ชี้ว่าภาพ surveillance จริงยากกว่า synthetic low-resolution มาก",
            "งานนี้ใช้ SurvFace เพื่อวัดว่า threshold จาก LFW generalize ไปภาพจริงได้แค่ไหน",
            "รายงานเป็น recognition-only/no-detect ไม่ใช่ end-to-end detection benchmark",
        ],
    ]

    related_study_table_rows = [
        [
            "1",
            "Huang et al. (2007) [1]",
            "LFW face verification benchmark",
            "LFW",
            "Accuracy / verification protocol",
            "เป็น benchmark พื้นฐานสำหรับประเมิน face verification ในสภาวะ unconstrained",
            "ไม่ได้เน้น low-resolution หรือ threshold ตามคุณภาพภาพ",
        ],
        [
            "2",
            "Deng et al. (2019) [2]",
            "ArcFace / additive angular margin loss",
            "LFW และ face recognition benchmarks",
            "Verification accuracy",
            "สร้าง face embedding ที่แยกบุคคลได้ดี ใช้เป็นฐานของระบบเปรียบเทียบใบหน้า",
            "เน้น embedding/model training ไม่ได้ศึกษา threshold calibration ตามคุณภาพภาพ",
        ],
        [
            "3",
            "Chou et al. (2019) [3]",
            "Data-specific adaptive threshold",
            "Face recognition/authentication data",
            "Authentication performance",
            "เสนอแนวคิด threshold ที่ปรับตามข้อมูลแทนค่าเดียวตายตัว",
            "ไม่ได้เจาะบริบทภาพความละเอียดต่ำและคุณภาพภาพของ probe โดยตรง",
        ],
        [
            "4",
            "Terhörst et al. (2020) [4]",
            "SER-FIQ / face image quality estimation",
            "FIQA / face recognition benchmarks",
            "Quality score / recognition utility",
            "ชี้ว่าคุณภาพภาพสัมพันธ์กับความน่าเชื่อถือของ face recognition",
            "ใช้ประเมินคุณภาพภาพ ไม่ได้กำหนด threshold แยกตามคุณภาพภาพ",
        ],
        [
            "5",
            "Schlett et al. (2022) [5]",
            "Face Image Quality Assessment survey",
            "FIQA literature",
            "Quality factors / utility",
            "สรุปปัจจัยคุณภาพภาพที่มีผลต่อ face recognition",
            "เป็น survey ไม่ได้เสนอ protocol สำหรับ low-resolution 1:1 verification",
        ],
        [
            "6",
            "Kim et al. (2022), Terhörst et al. (2023) [6], [7]",
            "AdaFace / QMagFace quality-aware recognition",
            "Face recognition benchmarks",
            "Verification accuracy / quality-aware score",
            "นำคุณภาพภาพไปช่วยการ train หรือการคำนวณคะแนนความคล้าย",
            "ต้องยุ่งกับ model/score มากกว่า threshold layer หลัง inference",
        ],
        [
            "7",
            "Cheng et al. (2018, 2019) [8], [9]",
            "Surveillance / low-resolution face recognition",
            "QMUL-SurvFace",
            "Recognition / verification performance",
            "แสดงว่าภาพ surveillance จริงมีความยากสูงและเหมาะเป็น low-resolution benchmark",
            "ภาพ crop มีคุณภาพต่ำมาก จึงต้องรายงานเป็น recognition-only/no-detect",
        ],
        [
            "8",
            "Knoche et al. (2021) [10]",
            "Cross-quality face verification",
            "XQLFW",
            "Verification performance",
            "ใช้ประเมิน cross-resolution/cross-quality บน LFW",
            "สร้างจาก LFW จึงต้องระวัง identity overlap กับ LFW calibration split",
        ],
        [
            "9",
            "Deng et al. (2020) [11]",
            "RetinaFace face detection",
            "Face detection benchmarks",
            "Detection accuracy",
            "ใช้เป็นพื้นฐานของ pipeline ตรวจจับและจัดแนวใบหน้าแบบ end-to-end",
            "เป็นงาน detector ไม่ได้ตอบเรื่อง threshold ตามคุณภาพภาพ",
        ],
    ]

    surv_global = surv_metrics[0]
    surv_quality = surv_metrics[1]
    xqlfw_card_html = ""
    xqlfw_warning_html = ""
    xqlfw_summary_html = ""
    xqlfw_commands_html = ""
    xqlfw_proposal_paragraph = ""
    xqlfw_file_bullets = ""
    if xqlfw_available:
        xqlfw_global = xqlfw_metrics[0]
        xqlfw_quality = xqlfw_metrics[1]
        leakage = xqlfw_manifest.get("leakage_check", {})
        build = xqlfw_manifest.get("build_report", {})
        xqlfw_card_html = f"""
    <div class="card">
      <span class="k">XQLFW diagnostic</span>
      <span class="v">{int(build.get('pairs_built', 0)):,} pairs</span>
      <p class="note">overlap {int(leakage.get('overlap', 0)):,} identities; ใช้ตรวจ protocol เท่านั้น</p>
    </div>"""
        xqlfw_warning_html = f"""
  <div class="takeaway diagnostic">
    <strong>XQLFW diagnostic only:</strong>
    มีการรัน XQLFW แล้ว แต่พบ identity overlap กับ LFW development split จำนวน
    {int(leakage.get('overlap', 0)):,} identities ดังนั้นผล XQLFW ในหน้านี้ใช้สำหรับให้อาจารย์ตรวจสอบแนวทางและ protocol เท่านั้น
    ยังไม่ควรใช้เป็นผล benchmark หลักหรือผลสำหรับตีพิมพ์
  </div>"""
        xqlfw_summary_html = f"""
    <li>XQLFW diagnostic แบบ end-to-end/clean-only ได้ผล global FMR {pct(xqlfw_global['observed_FMR'])}, FNMR {pct(xqlfw_global['observed_FNMR'])}; quality-conditioned ได้ FMR {pct(xqlfw_quality['observed_FMR'])}, FNMR {pct(xqlfw_quality['observed_FNMR'])}</li>
    <li>ผล XQLFW นี้ช่วยให้อาจารย์เห็นภาพ benchmark ที่ 3 แต่ต้องเขียนกำกับว่า diagnostic only เพราะมี identity overlap กับ LFW calibration split</li>"""
        xqlfw_commands_html = """

  <h2>คำสั่งหลักของ XQLFW diagnostic ที่รันสำเร็จ</h2>
  <pre><code>python -m research.experiment --out-dir research/outputs/xqlfw_experiment --allow-xqlfw-leakage-for-diagnostic --overwrite-pairs xqlfw-pairs
python -m research.experiment --out-dir research/outputs/xqlfw_experiment import-calibration
python -m research.experiment --out-dir research/outputs/xqlfw_experiment features-test --clean-only --providers CUDAExecutionProvider CPUExecutionProvider
python -m research.experiment --out-dir research/outputs/xqlfw_experiment scores-test --clean-only
python -m research.experiment --out-dir research/outputs/xqlfw_experiment --experiment-id xqlfw_diagnostic_v1 lock
python -m research.experiment --out-dir research/outputs/xqlfw_experiment --experiment-id xqlfw_diagnostic_v1 evaluate-test
python -m research.experiment --out-dir research/outputs/xqlfw_experiment --experiment-id xqlfw_diagnostic_v1 --replicates 1000 bootstrap</code></pre>"""
        xqlfw_proposal_paragraph = (
            f"\n\nนอกจากนี้มีการรัน XQLFW แบบ diagnostic เพื่อให้อาจารย์ตรวจสอบแนวทาง benchmark ที่ 3 "
            f"โดยใช้ pipeline end-to-end และ `--clean-only` เนื่องจาก XQLFW มี cross-quality degradation อยู่ในตัวข้อมูลแล้ว "
            f"ผล diagnostic พบว่า global threshold ได้ FMR {pct(xqlfw_global['observed_FMR'])}, FNMR {pct(xqlfw_global['observed_FNMR'])} "
            f"ขณะที่ quality-conditioned ได้ FMR {pct(xqlfw_quality['observed_FMR'])}, FNMR {pct(xqlfw_quality['observed_FNMR'])} "
            f"อย่างไรก็ตาม XQLFW run นี้พบ identity overlap กับ LFW development split จำนวน {int(leakage.get('overlap', 0)):,} identities "
            f"จึงใช้เป็นผลสำหรับตรวจ protocol เท่านั้น ยังไม่ควรใช้เป็นผล benchmark หลักหรือผลสำหรับตีพิมพ์"
        )
        xqlfw_file_bullets = """
- XQLFW diagnostic metrics: `research/outputs/xqlfw_experiment/test_metrics.csv`
- XQLFW diagnostic CI: `research/outputs/xqlfw_experiment/statistical_summary.csv`
- XQLFW manifest: `research/outputs/xqlfw_experiment/xqlfw_manifest.json`
- XQLFW lock: `research/outputs/xqlfw_experiment/experiment_lock.json`"""

    html_doc = f"""<!doctype html>
<html lang="th">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LFW + QMUL-SurvFace benchmark report</title>
  <style>
    :root {{
      color-scheme: light;
      --fg: #172033;
      --muted: #667085;
      --line: #d8dee8;
      --soft: #eef3f8;
      --soft-2: #f8fafc;
      --accent: #0f766e;
      --accent-soft: #e7f6f2;
      --danger: #b42318;
      --danger-soft: #fff1f0;
      --bg: #f7f9fb;
      --card: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: Tahoma, Arial, sans-serif;
      line-height: 1.6;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 18px 48px;
    }}
    h1, h2 {{ line-height: 1.3; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    h2 {{ margin: 30px 0 10px; font-size: 20px; }}
    p {{ margin: 8px 0; }}
    .meta, .muted, .note {{ color: var(--muted); }}
    .lead {{
      max-width: 980px;
      font-size: 15px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px;
      margin: 18px 0 8px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }}
    .k {{ color: var(--muted); font-size: 13px; }}
    .v {{ display: block; margin-top: 4px; font-size: 20px; font-weight: 700; }}
    .takeaway {{
      background: #ffffff;
      border-left: 4px solid var(--accent);
      padding: 12px 14px;
      margin-top: 14px;
    }}
    .takeaway.diagnostic {{
      border-left-color: var(--danger);
      background: var(--danger-soft);
    }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 8px;
      margin-top: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 900px;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: var(--soft);
      font-weight: 700;
      white-space: nowrap;
    }}
    td:nth-child(4), td:nth-child(5), td:nth-child(6) {{
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    tr:nth-child(3) td, tr:nth-child(6) td {{ border-bottom-color: #b8c2d0; }}
    tr:last-child td {{ border-bottom: 0; }}
    .study-table table {{ min-width: 1160px; }}
    .study-table td:nth-child(4),
    .study-table td:nth-child(5),
    .study-table td:nth-child(6) {{
      font-variant-numeric: normal;
      white-space: normal;
    }}
    .study-table td:first-child,
    .study-table th:first-child {{
      text-align: center;
      width: 54px;
      white-space: nowrap;
    }}
    .badge {{
      display: inline-block;
      min-width: 58px;
      padding: 2px 8px;
      border-radius: 999px;
      text-align: center;
      font-weight: 700;
      font-size: 13px;
    }}
    .badge.pass {{ color: var(--accent); background: var(--accent-soft); }}
    .badge.fail {{ color: var(--danger); background: var(--danger-soft); }}
    code {{
      background: var(--soft);
      padding: 1px 4px;
      border-radius: 4px;
    }}
    pre {{
      overflow-x: auto;
      background: #111827;
      color: #f9fafb;
      padding: 14px;
      border-radius: 8px;
      font-size: 13px;
    }}
    .reference {{
      margin: 12px 0;
      padding-left: 38px;
      text-indent: -38px;
    }}
    ul {{ padding-left: 22px; }}
    @media (max-width: 700px) {{
      main {{ padding: 20px 10px 36px; }}
      h1 {{ font-size: 23px; }}
      .v {{ font-size: 17px; }}
    }}
  </style>
</head>
<body>
<main>
  <h1>ผลรวม LFW + XQLFW + QMUL-SurvFace สำหรับ proposal</h1>
  <p class="meta">Generated {datetime.now(timezone.utc).isoformat()} · alpha = 0.01</p>
  <p class="lead">
    รายงานนี้สรุปผลการเปรียบเทียบ threshold 3 วิธี ได้แก่ global,
    quality-conditioned และ oracle บนชุดข้อมูล LFW, XQLFW และ QMUL-SurvFace
    โดยแยกให้ชัดว่า LFW/XQLFW เป็นการทดสอบแบบ end-to-end ส่วน SurvFace เป็นการทดสอบ
    recognition-only/no-detect เพราะชุดข้อมูลเป็นภาพใบหน้าที่ crop มาแล้ว
  </p>

  <div class="grid">
    <div class="card">
      <span class="k">LFW</span>
      <span class="v">ผ่าน alpha ทุกวิธี</span>
      <p class="note">quality-conditioned ลด FMR/FNMR ได้เล็กน้อยจาก global</p>
    </div>
    <div class="card">
      <span class="k">QMUL-SurvFace</span>
      <span class="v">ไม่ผ่าน alpha ทุกวิธี</span>
      <p class="note">quality-conditioned ลด FMR แต่เพิ่ม FNMR ชัดเจน</p>
    </div>
    {xqlfw_card_html}
    <div class="card">
      <span class="k">SurvFace protocol</span>
      <span class="v">{surv_manifest['validation']['pairs']:,} pairs</span>
      <p class="note">genuine {surv_manifest['validation']['genuine']:,} / impostor {surv_manifest['validation']['impostor']:,}</p>
    </div>
    <div class="card">
      <span class="k">SurvFace lock</span>
      <span class="v">{esc(surv_lock['experiment_id'])}</span>
      <p class="note">detector={esc(surv_lock['artefacts']['detector'])}</p>
    </div>
  </div>

  <div class="takeaway">
    <strong>อ่านเร็ว:</strong>
    ผล LFW สนับสนุนแนวคิด threshold ตามคุณภาพภาพในสภาวะที่ควบคุมได้
    แต่ผล SurvFace ชี้ว่าเมื่อเจอภาพ surveillance จริง จะเกิด trade-off:
    ลดการยอมรับผิดได้ แต่แลกกับการปฏิเสธผิดมากขึ้น
  </div>
  {xqlfw_warning_html}

  <h2>ตารางที่ 1 ผลการเปรียบเทียบวิธีกำหนด threshold บน LFW, XQLFW และ QMUL-SurvFace</h2>
  <div class="table-wrap">
    {html_table(["ชุดข้อมูล", "รูปแบบการประเมิน", "วิธี threshold", "FMR", "FNMR", "TAR", "สถานะ alpha=0.01"], html_metric_rows)}
  </div>
  <p class="note">
    หมายเหตุ: FMR คืออัตราการยอมรับผิด, FNMR คืออัตราการปฏิเสธผิด และ TAR = 1 − FNMR.
    LFW และ XQLFW ใช้ pipeline end-to-end; XQLFW ใช้ clean-only เพราะมี cross-quality degradation อยู่ใน benchmark แล้ว.
    QMUL-SurvFace ใช้ recognition-only/no-detect เพราะ benchmark เตรียมภาพใบหน้า crop ความละเอียดต่ำไว้แล้ว
  </p>

  <h2>ตารางที่ 2 ช่วงความเชื่อมั่น 95% ของผลต่าง quality-conditioned − global</h2>
  <div class="table-wrap">
    {html_table(["ชุดข้อมูล", "ตัวชี้วัด", "นิยามผลต่าง", "95% CI", "ความหมาย"], html_ci_rows)}
  </div>
  <p class="note">
    ถ้าช่วง CI ไม่คร่อม 0 แปลว่าผลต่างมีทิศทางชัดเจนในการทดลองนี้.
    ค่าติดลบของ delta FMR/FNMR แปลว่า quality-conditioned ต่ำกว่า global
  </p>

  <h2>สรุปสำหรับเขียนใน proposal</h2>
  <ul>
    <li>บน LFW แบบลดความละเอียดสังเคราะห์ วิธี quality-conditioned ลดทั้ง FMR และ FNMR เมื่อเทียบกับ global threshold</li>
    <li>บน QMUL-SurvFace ภาพความละเอียดต่ำจริง วิธี quality-conditioned ลด FMR จาก {pct(surv_global['observed_FMR'])} เป็น {pct(surv_quality['observed_FMR'])}</li>
    <li>อย่างไรก็ตาม SurvFace มี FNMR เพิ่มจาก {pct(surv_global['observed_FNMR'])} เป็น {pct(surv_quality['observed_FNMR'])} จึงควรเขียนเป็นข้อค้นพบเรื่อง trade-off</li>
    <li>ผล SurvFace ต้องระบุว่าเป็น recognition-only/no-detect ไม่ใช่ end-to-end detection benchmark</li>
    {xqlfw_summary_html}
  </ul>

  <h2>ภาพรวมเชิงวิจัย: งานเราต่างจากงานอื่นอย่างไร</h2>
  <div class="takeaway">
    <strong>ตำแหน่งของงาน:</strong>
    งานนี้ไม่ใช่การเสนอโมเดลรู้จำใบหน้าใหม่ แต่เป็นการศึกษา threshold calibration
    ตามคุณภาพภาพสำหรับการยืนยันใบหน้าแบบ 1:1 ภายใต้ภาพความละเอียดต่ำ
    จุดขายคือใช้กับระบบเดิมได้ง่าย อธิบายผลได้ และเห็น trade-off ระหว่าง FMR กับ FNMR ชัดเจน
  </div>
  <div class="table-wrap">
    {html_table(["กลุ่มงานที่เกี่ยวข้อง", "เขาเน้นอะไร", "งานเราเติมอะไร", "ข้อจำกัดของงานเรา"], escaped_rows(related_work_rows))}
  </div>
  <p class="note">
    สรุปสำหรับตอบอาจารย์: งานนี้ไม่ควรอ้างว่าเหนือกว่างาน quality-aware face recognition ทุกด้าน
    แต่ควรวางเป็นงานที่เรียบง่าย ตรวจสอบย้อนกลับได้ และเน้นการวิเคราะห์ threshold strategy
    บนภาพความละเอียดต่ำทั้งแบบสังเคราะห์และภาพจริงจาก surveillance
  </p>

  <h2>การศึกษาที่เกี่ยวข้อง</h2>
  {related_studies_html()}

  <h2>ตารางที่ 3 สรุปการศึกษาที่เกี่ยวข้อง</h2>
  <div class="table-wrap study-table">
    {html_table(["ลำดับ", "งานวิจัย", "เทคนิคที่ใช้", "ชุดข้อมูล/Benchmark", "ตัวชี้วัด", "ผลลัพธ์สำคัญ/ความเกี่ยวข้อง", "ข้อจำกัด/ช่องว่าง"], escaped_rows(related_study_table_rows))}
  </div>
  <p class="note">
    สรุปช่องว่างงานวิจัย: งานที่เกี่ยวข้องจำนวนมากเน้น embedding, model training, FIQA หรือ benchmark
    ขณะที่งานนี้เน้น threshold calibration ตามคุณภาพภาพในขั้นตอน decision ของระบบยืนยันใบหน้าแบบ 1:1
    โดยไม่ฝึกโมเดลใหม่
  </p>

  <h2>ตารางที่ 4 ไฟล์ artefacts ที่ใช้ตรวจสอบย้อนกลับ</h2>
  <div class="table-wrap">
    {html_table(["ชุดข้อมูล", "หน้าที่ของไฟล์", "ไฟล์"], escaped_rows(artefact_rows))}
  </div>

  <h2>คำสั่งหลักของ SurvFace ที่รันสำเร็จ</h2>
  <pre><code>python -m research.experiment --out-dir research/outputs/survface_experiment features-test --clean-only --no-detect --providers CUDAExecutionProvider CPUExecutionProvider
python -m research.experiment --out-dir research/outputs/survface_experiment scores-test --clean-only --no-detect
python -m research.experiment --out-dir research/outputs/survface_experiment --experiment-id survface_v3 --recognition-only lock
python -m research.experiment --out-dir research/outputs/survface_experiment --experiment-id survface_v3 --recognition-only evaluate-test
python -m research.experiment --out-dir research/outputs/survface_experiment --experiment-id survface_v3 --recognition-only --replicates 1000 bootstrap</code></pre>
  {xqlfw_commands_html}

  <h2>เอกสารที่อ้างอิง</h2>
  {reference_html()}
</main>
</body>
</html>
"""

    REPORT_HTML.write_text(html_doc, encoding="utf-8")
    REFERENCES_MD.write_text(reference_markdown(), encoding="utf-8")
    RELATED_STUDIES_MD.write_text(related_studies_markdown(), encoding="utf-8")

    proposal = f"""# ข้อความปรับ proposal: ผล LFW + XQLFW + QMUL-SurvFace

## ส่วนที่ควรเพิ่มในขอบเขตการวิจัย

งานวิจัยนี้ประเมินการกำหนด threshold สำหรับการยืนยันใบหน้าแบบ 1:1 ภายใต้สามบริบทของข้อมูล ได้แก่ (1) LFW แบบลดความละเอียดสังเคราะห์ ซึ่งใช้เป็น baseline ในสภาวะที่ควบคุม degradation ได้ (2) XQLFW ซึ่งเป็น benchmark cross-quality ที่เผยแพร่โดยกลุ่มวิจัยอื่น และ (3) QMUL-SurvFace ซึ่งเป็น benchmark ภาพใบหน้าความละเอียดต่ำจากกล้อง surveillance จริง โดยผลบน LFW และ XQLFW ใช้การประเมินแบบ end-to-end ส่วนผลบน QMUL-SurvFace ใช้การประเมินแบบ recognition-only/no-detect เนื่องจากชุดข้อมูลดังกล่าวจัดเตรียมภาพใบหน้าที่ crop มาแล้วและมีความละเอียดต่ำมาก

## ส่วนที่ควรเพิ่มในวิธีการวิจัย

หลังจาก calibrate threshold จาก LFW development split แล้ว งานวิจัยนำ threshold เดิมไปประเมินบนชุดทดสอบโดยไม่ปรับค่าใหม่ เพื่อวัดความสามารถในการ generalize ของ threshold strategy โดย XQLFW ใช้คำสั่ง `--clean-only` เพื่อไม่เพิ่ม degradation ซ้ำ ส่วน SurvFace ใช้คำสั่ง `--clean-only --no-detect` เพื่อหลีกเลี่ยงการลดคุณภาพซ้ำและเพื่อให้สอดคล้องกับ verification protocol ของ benchmark ซึ่งนิยามงานเป็นการเปรียบเทียบคู่ภาพใบหน้าที่เตรียมไว้แล้ว ผลลัพธ์ของ SurvFace จึงถูกรายงานเป็น recognition-only benchmark ไม่ใช่ end-to-end detection benchmark

## ตารางที่ 1 ผลการเปรียบเทียบวิธีกำหนด threshold บนชุดทดสอบ LFW, XQLFW และ QMUL-SurvFace

{md_table(["ชุดข้อมูล", "รูปแบบการประเมิน", "วิธี threshold", "FMR", "FNMR", "TAR", "สถานะ alpha=0.01"], md_metric_rows)}

หมายเหตุ: FMR คืออัตราการยอมรับผิด, FNMR คืออัตราการปฏิเสธผิด และ TAR = 1 − FNMR. ผล XQLFW เป็น diagnostic only เนื่องจากพบ identity overlap กับ LFW development split

## ตารางที่ 2 ช่วงความเชื่อมั่น 95% ของผลต่าง quality-conditioned − global

{md_table(["ชุดข้อมูล", "ตัวชี้วัด", "นิยามผลต่าง", "95% CI", "ความหมาย"], md_ci_rows)}

หมายเหตุ: ช่วง CI ที่ไม่คร่อม 0 แสดงว่าผลต่างมีทิศทางชัดเจนในการทดลองนี้

## สรุปผลการทดลองเบื้องต้น

ผลบน LFW แสดงให้เห็นว่า quality-conditioned threshold สามารถลดทั้ง FMR และ FNMR ได้เล็กน้อยเมื่อเทียบกับ global threshold ภายใต้การทดลองแบบ end-to-end ที่ควบคุม degradation เอง อย่างไรก็ตาม เมื่อประเมินบน QMUL-SurvFace ซึ่งเป็นภาพใบหน้าความละเอียดต่ำจริงจาก surveillance พบว่า quality-conditioned threshold ลด FMR จาก {pct(surv_global['observed_FMR'])} เหลือ {pct(surv_quality['observed_FMR'])} แต่เพิ่ม FNMR จาก {pct(surv_global['observed_FNMR'])} เป็น {pct(surv_quality['observed_FNMR'])} แสดงให้เห็น trade-off ระหว่างการลด false accept และการเพิ่ม false reject ในสภาวะภาพ CCTV จริง{xqlfw_proposal_paragraph}

## จุดต่างจากงานวิจัยที่เกี่ยวข้อง

งานนี้ไม่ควรนำเสนอว่าเป็นวิธีที่ดีกว่างาน quality-aware face recognition ทุกด้าน แต่ควรวางตำแหน่งเป็นงานที่ศึกษา threshold calibration ตามคุณภาพภาพบนระบบ face verification เดิม โดยไม่ต้อง train model ใหม่ จุดแข็งคือมีขั้นตอนทดลองที่อธิบายได้ ตรวจสอบย้อนกลับได้ และแสดง trade-off ระหว่าง FMR กับ FNMR ได้ชัดเจน

{md_table(["กลุ่มงานที่เกี่ยวข้อง", "เขาเน้นอะไร", "งานเราเติมอะไร", "ข้อจำกัดของงานเรา"], related_work_rows)}

## การศึกษาที่เกี่ยวข้อง

{chr(10).join(RELATED_STUDY_PARAGRAPHS)}

## ข้อจำกัดที่ควรเขียนกำกับ

1. ผลบน QMUL-SurvFace เป็น recognition-only/no-detect benchmark เนื่องจาก benchmark ให้ภาพใบหน้า crop มาแล้ว ไม่ใช่ภาพฉากที่ต้องตรวจจับใบหน้าใหม่
2. การข้าม detection ทำให้ไม่สามารถรายงานผล SurvFace เป็น end-to-end detection pipeline ได้ แต่เหมาะสำหรับวัด embedding และ threshold strategy บนภาพใบหน้าความละเอียดต่ำจริง
3. threshold ที่ calibrate จาก LFW ยังไม่สามารถคุม FMR ที่ alpha=0.01 บน QMUL-SurvFace ได้ แสดงถึง domain shift ระหว่าง LFW และภาพ surveillance จริง
4. XQLFW มีผล diagnostic แล้ว แต่พบ identity overlap กับ LFW development split เดิม จึงยังไม่ใช้เป็นผล benchmark หลักจนกว่าจะออกแบบ calibration split ใหม่ที่ไม่เกิด leakage

## ไฟล์ผลลัพธ์ที่ใช้อ้างอิง

- HTML report: `research/outputs/lfw_survface_benchmark_report.html`
- เอกสารที่อ้างอิง: `research/outputs/references_ieee.md`
- การศึกษาที่เกี่ยวข้อง: `research/outputs/related_studies.md`
- LFW metrics: `research/outputs/main_experiment/test_metrics.csv`
- LFW CI: `research/outputs/main_experiment/statistical_summary.csv`
- SurvFace metrics: `research/outputs/survface_experiment/test_metrics.csv`
- SurvFace CI: `research/outputs/survface_experiment/statistical_summary.csv`
- SurvFace lock: `research/outputs/survface_experiment/experiment_lock.json`
{xqlfw_file_bullets}

## เอกสารที่อ้างอิง

{chr(10).join(f"[{idx}] {entry}" for idx, entry in enumerate(REFERENCE_ENTRIES, start=1))}
"""

    PROPOSAL_MD.write_text(proposal, encoding="utf-8")

    print(json.dumps({
        "html": str(REPORT_HTML),
        "proposal_insert": str(PROPOSAL_MD),
        "references": str(REFERENCES_MD),
        "related_studies": str(RELATED_STUDIES_MD),
        "lfw_lock": lfw_lock.get("experiment_id"),
        "survface_lock": surv_lock.get("experiment_id"),
        "survface_no_detect": surv_feature_manifest.get("no_detect"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
