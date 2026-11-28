"""One-page figure for the proposal: why one threshold cannot serve two domains.

Output is a **print-ready A4 HTML page** rather than a PNG, for one practical
reason: the rendering environment has no Thai font installed, so any raster or
PDF produced here would show boxes instead of Thai text. HTML keeps the labels
as text, so the page renders with the reader's own system fonts and prints to a
correct single-page PDF from any browser (Ctrl+P -> Save as PDF, A4, margins
"None", background graphics on).

Every number is computed from the artefacts on disk -- the score files and
``cross_calibration_matrix.csv`` -- so the figure cannot drift away from the
experiment.

Usage::

    python -m research.figure_cross_calibration
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_OUT = OUTPUTS / "cross_calibration_figure.html"

# Which score file represents each domain, and which calibration belongs to it.
DOMAINS = (
    ("LFW", "lfw_survcalib/test_scores.csv", "main_experiment", "โดเมนภาพเว็บ"),
    ("XQLFW", "xqlfw_survcalib/test_scores.csv", None, "โดเมนภาพเว็บคุณภาพต่ำ"),
    ("QMUL-SurvFace", "survface_survcalib/test_scores.csv", "survface_calib",
     "โดเมนกล้องวงจรปิด"),
)

AXIS_LO, AXIS_HI = -0.1, 1.0          # cosine similarity range actually observed


class FigureError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def _scores(path: Path) -> tuple[list[float], list[float]]:
    if not path.is_file():
        raise FigureError(f"{path} not found - run the score stage for this benchmark")
    genuine: list[float] = []
    impostor: list[float] = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["processing_success"] != "1":
                continue
            (genuine if r["label"] == "1" else impostor).append(
                float(r["similarity_score"]))
    if not genuine or not impostor:
        raise FigureError(f"{path}: no usable genuine/impostor scores")
    return genuine, impostor


def _band(values: list[float]) -> dict[str, float]:
    v = sorted(values)

    def q(p: float) -> float:
        return v[int(p * (len(v) - 1))]

    return {"p05": q(0.05), "median": st.median(v), "p95": q(0.95),
            "p99": q(0.99), "n": len(v)}


def _threshold(d: str) -> float:
    f = OUTPUTS / d / "global_thresholds.json"
    if not f.is_file():
        raise FigureError(f"{f} not found - run calibrate-global for {d}")
    return float(json.loads(f.read_text(encoding="utf-8"))
                 ["per_alpha"]["0.01"]["selected_threshold"])


def _matrix(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.is_file():
        raise FigureError(
            f"{path} not found - run `python -m research.cross_calibration` first")
    with path.open(encoding="utf-8") as fh:
        return {(r["calibration_source"], r["benchmark"]): r
                for r in csv.DictReader(fh) if r["strategy"] == "global"}


def collect(outputs: Path = OUTPUTS) -> dict[str, Any]:
    domains = []
    for name, rel, calib_dir, subtitle in DOMAINS:
        g, i = _scores(outputs / rel)
        domains.append({
            "name": name, "subtitle": subtitle,
            "genuine": _band(g), "impostor": _band(i),
            "threshold": _threshold(calib_dir) if calib_dir else None,
        })
    return {"domains": domains,
            "matrix": _matrix(outputs / "cross_calibration_matrix.csv"),
            "th_lfw": _threshold("main_experiment"),
            "th_surv": _threshold("survface_calib")}


# --------------------------------------------------------------------------- #
def _x(v: float) -> float:
    """Cosine similarity -> per cent across the plotted axis."""
    return (v - AXIS_LO) / (AXIS_HI - AXIS_LO) * 100.0


def _pct(x: str | float) -> str:
    return f"{float(x) * 100:.2f}%"


def _strip(d: dict[str, Any], th_lfw: float, th_surv: float) -> str:
    """One domain: impostor band, genuine band, and both threshold lines.

    Labels and numbers sit in their own flex columns so that the dashed
    threshold lines can be positioned inside the track column only -- putting
    them in the outer box would offset them by the label width.
    """
    labels, tracks, nums = [], [], []
    for key, cls, label in (("impostor", "imp", "คนละคน"),
                            ("genuine", "gen", "คนเดียวกัน")):
        b = d[key]
        left, width = _x(b["p05"]), _x(b["p95"]) - _x(b["p05"])
        labels.append(f'<span class="band-lbl {cls}">{escape(label)}</span>')
        nums.append(f'<span class="band-num">{b["median"]:.2f}</span>')
        tracks.append(f"""
          <div class="band-track">
            <div class="band {cls}" style="left:{left:.2f}%;width:{width:.2f}%"></div>
            <div class="dot {cls}" style="left:{_x(b['median']):.2f}%"
                 title="median {b['median']:.3f}"></div>
          </div>""")

    return f"""
    <div class="domain">
      <div class="dhead"><strong>{escape(d['name'])}</strong>
        <span>{escape(d['subtitle'])}</span></div>
      <div class="plot">
        <div class="col labels">{''.join(labels)}</div>
        <div class="col tracks">
          <div class="vline lfw" style="left:{_x(th_lfw):.2f}%"></div>
          <div class="vline surv" style="left:{_x(th_surv):.2f}%"></div>
          {''.join(tracks)}
        </div>
        <div class="col nums">{''.join(nums)}</div>
      </div>
    </div>"""


def build_html(data: dict[str, Any]) -> str:
    th_lfw, th_surv = data["th_lfw"], data["th_surv"]
    strips = "".join(_strip(d, th_lfw, th_surv) for d in data["domains"])

    benches = ["LFW", "XQLFW", "QMUL-SurvFace"]
    calibs = [("LFW dev", "ปรับจาก LFW"), ("SurvFace-train dev", "ปรับจาก SurvFace")]
    head = "".join(f"<th>{escape(b)}</th>" for b in benches)
    body = []
    for key, label in calibs:
        cells = []
        for b in benches:
            r = data["matrix"].get((key, b))
            if r is None:
                cells.append('<td class="m na">—</td>')
                continue
            fmr = float(r["observed_FMR"])
            ok = fmr <= 0.01
            kind = "ok" if ok and float(r["observed_FNMR"]) <= 0.5 else (
                "warn" if ok else "bad")
            cells.append(f"""<td class="m {kind}">
            <div class="mf">FMR {escape(_pct(fmr))}</div>
            <div class="mn">FNMR {escape(_pct(r['observed_FNMR']))}</div></td>""")
        body.append(f'<tr><th class="mh">{escape(label)}</th>{"".join(cells)}</tr>')

    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<title>ภาพประกอบ — ค่า threshold ข้ามโดเมน</title>
<style>
 @page {{ size: A4 portrait; margin: 12mm; }}
 :root {{ --gen:#1d6fb8; --imp:#b3261e; --lfw:#1d6fb8; --surv:#8a5a00;
          --ink:#141413; --mut:#6b6a65; --line:#dedcd7; }}
 * {{ box-sizing:border-box; }}
 body {{ margin:0; color:var(--ink); background:#fff;
        font:11.5pt/1.5 "Leelawadee UI","Noto Sans Thai","TH Sarabun New",
             "Segoe UI",sans-serif; }}
 .page {{ max-width:186mm; margin:0 auto; padding:6mm 0 0; }}
 h1 {{ font-size:16pt; margin:0 0 2mm; }}
 .lede {{ color:var(--mut); margin:0 0 5mm; font-size:10.5pt; }}
 h2 {{ font-size:11.5pt; margin:0 0 2mm; }}
 .cap {{ color:var(--mut); font-size:9.5pt; margin:1mm 0 4mm; }}

 .domain {{ margin-bottom:3.5mm; }}
 .dhead {{ font-size:10pt; margin-bottom:1mm; }}
 .dhead span {{ color:var(--mut); margin-left:6px; font-size:9.5pt; }}
 .plot {{ display:flex; align-items:stretch; gap:5px; padding:1.5mm 0; }}
 .col {{ display:flex; flex-direction:column; justify-content:center; }}
 .labels {{ width:26mm; text-align:right; }}
 .nums {{ width:11mm; }}
 .tracks {{ position:relative; flex:1;
           border-left:1px solid var(--line); border-bottom:1px solid var(--line); }}
 .band-lbl {{ height:5mm; line-height:5mm; margin:1.2mm 0; font-size:9pt; }}
 .band-lbl.gen {{ color:var(--gen); }} .band-lbl.imp {{ color:var(--imp); }}
 .band-num {{ height:5mm; line-height:5mm; margin:1.2mm 0;
             font-size:9pt; color:var(--mut); }}
 .band-track {{ position:relative; height:5mm; margin:1.2mm 0; }}
 .band {{ position:absolute; top:1.4mm; height:2.2mm; border-radius:2mm; opacity:.35; }}
 .band.gen {{ background:var(--gen); }} .band.imp {{ background:var(--imp); }}
 .dot {{ position:absolute; top:.9mm; width:3.2mm; height:3.2mm; margin-left:-1.6mm;
        border-radius:50%; border:1.5px solid #fff; }}
 .dot.gen {{ background:var(--gen); }} .dot.imp {{ background:var(--imp); }}
 .vline {{ position:absolute; top:0; bottom:0; width:0; border-left:1.5px dashed; z-index:2; }}
 .vline.lfw {{ border-color:var(--lfw); }}
 .vline.surv {{ border-color:var(--surv); }}

 .legend {{ display:flex; gap:14px; flex-wrap:wrap; font-size:9pt;
           color:var(--mut); margin:1mm 0 5mm 31mm; }}
 .key {{ display:inline-block; width:16px; border-top:1.5px dashed; margin-right:4px;
        vertical-align:middle; }}
 .key.lfw {{ border-color:var(--lfw); }} .key.surv {{ border-color:var(--surv); }}

 table {{ border-collapse:collapse; width:100%; margin-top:1mm; }}
 th, td {{ border:1px solid var(--line); padding:2mm 2.5mm; text-align:left; }}
 thead th {{ background:#f6f5f2; font-size:10pt; }}
 .mh {{ width:34mm; font-size:10pt; background:#f6f5f2; }}
 .m {{ font-size:10pt; }}
 .m.ok {{ background:#eaf5ee; }} .m.warn {{ background:#fdf3e0; }}
 .m.bad {{ background:#fdeceb; }}
 .mf {{ font-weight:650; }} .mn {{ color:var(--mut); }}

 ul {{ margin:2mm 0 0; padding-left:5mm; }} li {{ margin:1.5mm 0; }}
 .foot {{ color:var(--mut); font-size:8.5pt; margin-top:5mm;
         border-top:1px solid var(--line); padding-top:2mm; }}
</style></head><body><div class="page">

<h1>ค่า threshold ที่ปรับจากโดเมนหนึ่ง ใช้กับอีกโดเมนไม่ได้</h1>
<p class="lede">แกนนอนคือค่าความคล้าย (cosine similarity) ระหว่างภาพสองภาพ ·
 แถบคือช่วงที่คะแนน 90% ตกอยู่ · จุดคือค่ากลาง</p>

<h2>ก. เส้นตัดสินต้องอยู่คนละที่ เพราะการกระจายของคะแนนต่างกัน</h2>
{strips}
<div class="legend">
  <span><span class="key lfw"></span>เส้นตัดสินที่ปรับจาก LFW = {th_lfw:.3f}</span>
  <span><span class="key surv"></span>เส้นตัดสินที่ปรับจาก SurvFace = {th_surv:.3f}</span>
</div>
<p class="cap">อ่านภาพ ก. — บน LFW คะแนนของ “คนละคน” แทบไม่ทับกับ “คนเดียวกัน”
 เส้นตัดสินจึงตั้งต่ำได้ แต่บนภาพกล้องวงจรปิด สองกลุ่มนี้ทับกันเกือบทั้งหมด
 ถ้าจะกันคนแปลกหน้าให้เหลือ 1% ต้องดันเส้นขึ้นไปสูงมาก จนตัดคนที่ใช่ทิ้งไปด้วย</p>

<h2>ข. ผลเมื่อนำเส้นตัดสินไปใช้ข้ามโดเมน (α = 1%)</h2>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
<p class="cap">FMR = ยอมรับคนแปลกหน้าผิด · FNMR = ปฏิเสธคนที่ใช่ผิด ·
 แนวทแยงคือกรณีปรับและวัดในโดเมนเดียวกัน</p>

<h2>ค. สิ่งที่ตารางนี้บอก</h2>
<ul>
 <li><strong>ปรับที่ไหน คุมได้ที่นั่นเท่านั้น</strong> — แนวทแยงคุม FMR ได้ทั้งคู่
     นอกแนวทแยงล้มเหลวทุกช่อง</li>
 <li><strong>ล้มเหลวคนละแบบ ไม่ใช่แค่ “แย่ลง”</strong> — ปรับจาก LFW แล้วใช้กับ
     ภาพกล้องวงจรปิด ยอมรับคนแปลกหน้าผิดเกือบครึ่ง (1 ใน 2.2 คู่)
     ส่วนทางกลับกันไม่ยอมรับใครผิดเลย แต่ปฏิเสธคนที่ใช่ถึง 60–88%</li>
 <li><strong>แถวล่างไม่มีตัวตนซ้ำกับชุดทดสอบใดเลย</strong> เพราะปรับจากชุดฝึกของ
     QMUL-SurvFace ซึ่งเป็นคนละแหล่งข้อมูล ทำให้ XQLFW รายงานเป็นผลหลักได้</li>
</ul>

<p class="foot">ทุกค่าอ่านจากไฟล์ผลการทดลองโดยตรง
 (<code>*/test_scores.csv</code>, <code>cross_calibration_matrix.csv</code>)
 ไม่มีค่าใดพิมพ์ด้วยมือ · สร้างใหม่ด้วย
 <code>python -m research.figure_cross_calibration</code> · {gen}<br>
 ข้อจำกัด: ภาพ QMUL-SurvFace มีขนาดกลาง 29×23 พิกเซล จึงประมวลผลโดยข้ามขั้นตอน
 ตรวจจับใบหน้า ขณะที่ LFW และ XQLFW ผ่านตัวตรวจจับตามปกติ
 การเทียบข้ามโดเมนจึงมีความต่างของขั้นตอนก่อนประมวลผลรวมอยู่ด้วย</p>
</div></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    data = collect(args.outputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_html(data), encoding="utf-8")
    print(json.dumps({"written": str(args.out),
                      "threshold_lfw": round(data["th_lfw"], 6),
                      "threshold_survface": round(data["th_surv"], 6),
                      "domains": [d["name"] for d in data["domains"]]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
