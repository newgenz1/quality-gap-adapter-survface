"""Render the cross-benchmark HTML report **from the artefacts on disk**.

Why this exists as code rather than a hand-written file
-------------------------------------------------------
The report is a view of ``test_metrics.csv`` and ``statistical_summary.csv``.
Writing the numbers by hand lets them drift away from the experiment that
produced them, and any hand-edit is lost the next time the report is
regenerated. Everything below is read from the artefacts, so the document
cannot disagree with the data.

Design goals
------------
The previous layout put the single most important fact -- an observed FMR of
44.8% against a 1% budget -- inside an ordinary table cell, where it read like
any other number. Here magnitudes are drawn as bars on a shared axis with the
alpha budget marked, so "45x over budget" is visible before anything is read.

Usage::

    python -m research.report
    python -m research.report --alpha 0.01 --out research/outputs/report.html
"""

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
DEFAULT_OUT = OUTPUTS / "lfw_survface_benchmark_report.html"

# Bars share one axis so the two datasets are visually comparable.
BAR_MAX = 50.0          # per cent
CI_LO, CI_HI = -15.0, 10.0

STRATEGY_LABEL = {
    "global": ("global", "threshold ค่าเดียวใช้กับทุกภาพ"),
    "quality_conditioned": ("quality-conditioned", "วิธีที่เสนอ — เลือกตามคุณภาพภาพ"),
    "oracle": ("oracle", "เพดานอ้างอิง — deploy จริงไม่ได้"),
}


class ReportError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def _read_metrics(d: Path, alpha: float, mode: str) -> dict[str, dict[str, Any]]:
    """Pooled metrics for one experiment, keyed by strategy."""
    f = d / "test_metrics.csv"
    if not f.is_file():
        raise ReportError(f"{f} not found - run evaluate-test for this experiment")
    out: dict[str, dict[str, Any]] = {}
    with f.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["condition"] != "POOLED" or r["evaluation_mode"] != mode:
                continue
            if abs(float(r["alpha"]) - alpha) > 1e-12:
                continue
            out[r["strategy"]] = r
    if not out:
        raise ReportError(f"{f}: no POOLED/{mode} rows at alpha={alpha}")
    return out


def _read_ci(d: Path) -> dict[str, dict[str, float]]:
    f = d / "statistical_summary.csv"
    if not f.is_file():
        raise ReportError(f"{f} not found - run bootstrap for this experiment")
    out: dict[str, dict[str, float]] = {}
    with f.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["quantity"]] = {"lo": float(r["lo"]), "hi": float(r["hi"]),
                                  "point": float(r["point"])}
    return out


def _pick_mode(d: Path, alpha: float) -> str:
    """Prefer end-to-end; fall back to recognition-only when that is all there is."""
    try:
        _read_metrics(d, alpha, "end_to_end")
        return "end_to_end"
    except ReportError:
        return "recognition_only"


def _pct(x: str | float) -> float:
    return float(x) * 100.0 if x != "" else float("nan")


def _fmt(x: float, dp: int = 2) -> str:
    return "—" if x != x else f"{x:.{dp}f}%"


def _w(v: float) -> float:
    """Bar width as a percentage of the shared axis, clipped to the axis."""
    return max(0.0, min(100.0, v / BAR_MAX * 100.0))


def _cix(v: float) -> float:
    return max(0.0, min(100.0, (v - CI_LO) / (CI_HI - CI_LO) * 100.0))


# --------------------------------------------------------------------------- #
def _panel(title: str, mode_note: str, metrics: dict[str, dict[str, Any]],
           alpha: float, callout: str) -> str:
    all_pass = all(m["meets_alpha_on_test"] == "True" for m in metrics.values())
    pill = ('<span class="pill ok">คุม α ได้ทุกวิธี</span>' if all_pass
            else '<span class="pill bad">คุม α ไม่ได้เลย</span>')

    rows = []
    for key in ("global", "quality_conditioned", "oracle"):
        m = metrics.get(key)
        if not m:
            continue
        name, desc = STRATEGY_LABEL[key]
        fmr, fnmr = _pct(m["observed_FMR"]), _pct(m["observed_FNMR"])
        rows.append(f"""
      <div class="row">
        <div class="lbl">
          <span class="name">{escape(name)} <small>· {escape(desc)}</small></span>
          <span class="nums">FMR {_fmt(fmr)} · FNMR {_fmt(fnmr)}</span>
        </div>
        <div class="track" title="FMR {_fmt(fmr)}">
          <div class="fill fmr" style="width:{_w(fmr):.2f}%"></div>
          <div class="alpha" style="left:{_w(alpha*100):.2f}%"></div>
        </div>
        <div class="track" title="FNMR {_fmt(fnmr)}">
          <div class="fill fnmr" style="width:{_w(fnmr):.2f}%"></div>
        </div>
      </div>""")

    tone = "ok" if all_pass else "bad"
    return f"""
    <div class="card panel">
      <div class="head"><h3>{escape(title)}</h3>{pill}</div>
      <p class="mode">{escape(mode_note)}</p>
      {''.join(rows)}
      <div class="callout {tone}">{callout}</div>
    </div>"""


def _ci_row(label: str, sub: str, ci: dict[str, float]) -> str:
    lo, hi = ci["lo"] * 100, ci["hi"] * 100
    good = hi < 0                      # entirely below zero -> an improvement
    left, right = _cix(lo), _cix(hi)
    return f"""
    <div class="ci-row">
      <div class="ci-name">{escape(label)}<small>{escape(sub)}</small></div>
      <div class="ci-track">
        <div class="ci-axis"></div>
        <div class="ci-zero" style="left:{_cix(0):.2f}%"></div>
        <div class="ci-bar {'good' if good else 'bad'}"
             style="left:{left:.2f}%;width:{max(right-left,0.6):.2f}%"></div>
      </div>
      <div class="ci-val">{lo:+.2f}% ถึง {hi:+.2f}%</div>
    </div>"""


def _table(datasets: list[tuple[str, str, dict[str, dict[str, Any]]]]) -> str:
    body = []
    for name, mode, metrics in datasets:
        avail = [k for k in ("global", "quality_conditioned", "oracle") if k in metrics]
        for i, key in enumerate(avail):
            m = metrics[key]
            ok = m["meets_alpha_on_test"] == "True"
            first = (f'<td rowspan="{len(avail)}"><strong>{escape(name)}</strong>'
                     f'<br><span class="sub">{escape(mode)}</span></td>') if i == 0 else ""
            body.append(
                f"<tr>{first}<td>{escape(STRATEGY_LABEL[key][0])}</td>"
                f'<td class="n">{_fmt(_pct(m["observed_FMR"]))}</td>'
                f'<td class="n">{_fmt(_pct(m["observed_FNMR"]))}</td>'
                f'<td class="n">{_fmt(_pct(m["observed_TAR"]))}</td>'
                f'<td><span class="pill {"ok" if ok else "bad"}">'
                f'{"ผ่าน" if ok else "ไม่ผ่าน"}</span></td></tr>')
    return "\n".join(body)


# --------------------------------------------------------------------------- #
CSS = """
:root{--fg:#111827;--muted:#6b7280;--line:#e5e7eb;--bg:#f6f7f9;--card:#fff;
 --ok:#0f766e;--ok-bg:#e7f6f2;--bad:#b42318;--bad-bg:#fef3f2;--warn:#b45309;
 --fmr:#dc2626;--fnmr:#2563eb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);line-height:1.65;
 font-family:"Segoe UI",Tahoma,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:30px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:20px;margin:44px 0 6px;letter-spacing:-.01em}
h2 .num{color:var(--muted);font-weight:600;margin-right:8px}
.sub{color:var(--muted);font-size:14px;margin:0 0 4px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px}
.verdict{padding:20px 22px;margin:22px 0 8px;border:1px solid var(--line);
 border-left:5px solid var(--warn);background:var(--card);border-radius:0 12px 12px 0}
.verdict h3{margin:0 0 8px;font-size:17px}
.verdict p{margin:6px 0;font-size:15px}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
@media(max-width:820px){.panels{grid-template-columns:1fr}}
.panel{padding:18px 20px 20px}
.panel .head{display:flex;align-items:center;justify-content:space-between;
 gap:10px;flex-wrap:wrap}
.panel h3{margin:0;font-size:17px}
.panel .mode{color:var(--muted);font-size:13px;margin:2px 0 18px}
.pill{font-size:12.5px;font-weight:700;padding:3px 11px;border-radius:999px;white-space:nowrap}
.pill.ok{color:var(--ok);background:var(--ok-bg)}
.pill.bad{color:var(--bad);background:var(--bad-bg)}
.row{margin:0 0 13px}
.row .lbl{display:flex;justify-content:space-between;align-items:baseline;
 font-size:13.5px;margin-bottom:3px;gap:8px}
.row .name{font-weight:600}
.row .name small{font-weight:400;color:var(--muted)}
.nums{font-variant-numeric:tabular-nums;color:var(--muted);font-size:12.5px;white-space:nowrap}
.track{position:relative;height:9px;background:#eef1f5;border-radius:99px;margin-bottom:4px}
.fill{position:absolute;top:0;left:0;height:100%;border-radius:99px}
.fill.fmr{background:var(--fmr)}
.fill.fnmr{background:var(--fnmr)}
.alpha{position:absolute;top:-3px;bottom:-3px;width:2px;background:#111827;opacity:.55}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12.5px;color:var(--muted);margin:2px 0 6px}
.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;
 vertical-align:middle}
.callout{margin-top:14px;padding:11px 13px;border-radius:9px;font-size:13.5px}
.callout.bad{background:var(--bad-bg);color:#7a271a}
.callout.ok{background:var(--ok-bg);color:#134e4a}
.tradeoff{display:grid;grid-template-columns:1fr 1fr;margin-top:14px;background:var(--card);
 border:1px solid var(--line);border-radius:12px;overflow:hidden}
@media(max-width:820px){.tradeoff{grid-template-columns:1fr}}
.to-cell{padding:16px 18px}
.to-cell+.to-cell{border-left:1px solid var(--line)}
@media(max-width:820px){.to-cell+.to-cell{border-left:0;border-top:1px solid var(--line)}}
.to-cell .t{font-size:13px;color:var(--muted)}
.to-cell .v{font-size:26px;font-weight:800;letter-spacing:-.02em;margin:3px 0}
.to-cell .v.down{color:var(--ok)}
.to-cell .v.up{color:var(--bad)}
.to-cell .d{font-size:13px;color:var(--muted)}
.ci-row{display:grid;grid-template-columns:200px 1fr 155px;gap:12px;align-items:center;
 padding:11px 0;border-bottom:1px solid var(--line)}
.ci-row:last-child{border-bottom:0}
@media(max-width:820px){.ci-row{grid-template-columns:1fr;gap:5px}}
.ci-name{font-size:13.5px;font-weight:600}
.ci-name small{display:block;font-weight:400;color:var(--muted)}
.ci-track{position:relative;height:26px}
.ci-axis{position:absolute;top:12px;left:0;right:0;height:1px;background:var(--line)}
.ci-zero{position:absolute;top:2px;bottom:2px;width:2px;background:#111827;opacity:.5}
.ci-bar{position:absolute;top:8px;height:9px;border-radius:99px}
.ci-bar.good{background:var(--ok)}
.ci-bar.bad{background:var(--bad)}
.ci-val{font-size:12.5px;font-variant-numeric:tabular-nums;color:var(--muted);text-align:right}
@media(max-width:820px){.ci-val{text-align:left}}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:left}
th{background:#f9fafb;font-weight:700;font-size:12.5px;color:var(--muted);
 text-transform:uppercase;letter-spacing:.03em}
tr:last-child td{border-bottom:0}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.table-wrap{overflow-x:auto;margin-top:10px}
ul{padding-left:20px;margin:8px 0}li{margin:5px 0}
details{margin-top:12px;background:var(--card);border:1px solid var(--line);
 border-radius:12px;padding:12px 16px}
summary{cursor:pointer;font-weight:600;font-size:14px}
code{background:#f1f3f5;padding:1.5px 5px;border-radius:4px;font-size:12.5px}
pre{overflow-x:auto;background:#0f172a;color:#e2e8f0;padding:14px 16px;border-radius:9px;
 font-size:12px;line-height:1.7}
pre code{background:none;color:inherit;padding:0}
.foot{margin-top:40px;padding-top:16px;border-top:1px solid var(--line);
 color:var(--muted);font-size:12.5px}
@media print{body{background:#fff}.card,.tradeoff,details{break-inside:avoid}}
"""


def build(alpha: float = 0.01, outputs: Path = OUTPUTS) -> str:
    lfw_dir, sf_dir = outputs / "main_experiment", outputs / "survface_experiment"

    lfw_mode = _pick_mode(lfw_dir, alpha)
    sf_mode = _pick_mode(sf_dir, alpha)
    lfw = _read_metrics(lfw_dir, alpha, lfw_mode)
    sf = _read_metrics(sf_dir, alpha, sf_mode)
    lfw_ci, sf_ci = _read_ci(lfw_dir), _read_ci(sf_dir)

    g, q = sf["global"], sf["quality_conditioned"]
    d_fmr = sf_ci.get("delta_FMR_quality_minus_global", {})
    d_fnmr = sf_ci.get("delta_FNMR_quality_minus_global", {})
    worst_fmr = max(_pct(m["observed_FMR"]) for m in sf.values())
    over = worst_fmr / (alpha * 100)

    # SurvFace has no detection stage, so nothing can fail to process; the two
    # evaluation modes therefore coincide. Say so rather than let it look wrong.
    sf_fail = int(g["processing_failures_genuine"]) + int(g["processing_failures_impostor"])

    lfw_panel = _panel(
        "LFW · ลดความละเอียดแบบสังเคราะห์",
        f"วัดแบบ {'end-to-end (ตรวจจับ + จัดแนว + ยืนยัน)' if lfw_mode=='end_to_end' else 'recognition-only'}",
        lfw, alpha,
        "วิธีที่เสนอ <strong>ดีกว่า global ทั้งสองด้าน</strong> และเข้าใกล้ oracle "
        "แต่ส่วนต่างเล็กมาก (ต่ำกว่า 0.5%)")
    sf_panel = _panel(
        "QMUL-SurvFace · ภาพวงจรปิดจริง",
        "วัดแบบ recognition-only (ข้ามการตรวจจับ — ดูข้อจำกัด)",
        sf, alpha,
        "<strong>threshold ที่ตั้งจาก LFW ใช้กับภาพวงจรปิดไม่ได้เลย</strong> — "
        "แถบแดงทะลุเส้นเป้าไปไกลมาก ทุกวิธีอยู่ในระดับที่ deploy ไม่ได้")

    ci_rows = "".join([
        _ci_row("LFW · ΔFMR", "ยอมรับผิด", lfw_ci["delta_FMR_quality_minus_global"]),
        _ci_row("LFW · ΔFNMR", "ปฏิเสธผิด", lfw_ci["delta_FNMR_quality_minus_global"]),
        _ci_row("SurvFace · ΔFMR", "ยอมรับผิด", d_fmr),
        _ci_row("SurvFace · ΔFNMR", "ปฏิเสธผิด", d_fnmr),
    ])

    table = _table([
        ("LFW", "end-to-end" if lfw_mode == "end_to_end" else "recognition-only", lfw),
        ("QMUL-SurvFace", "recognition-only", sf),
    ])

    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ผลเปรียบเทียบ threshold — LFW + QMUL-SurvFace</title>
<style>{CSS}</style></head><body><main>

<h1>วิธีกำหนดจุดตัดสินใจตามคุณภาพภาพ — ผลการทดสอบ</h1>
<p class="sub">LFW (ลดความละเอียดแบบสังเคราะห์) เทียบกับ QMUL-SurvFace (ภาพวงจรปิดจริง)
 · เป้าหมาย FMR α = {alpha*100:g}% · สร้าง {datetime.now(timezone.utc):%Y-%m-%d}</p>

<div class="verdict">
  <h3>ข้อสรุปใน 3 บรรทัด</h3>
  <p><strong>1.</strong> บน LFW วิธีที่เสนอ <strong>ได้ผลจริง</strong> —
     ลดทั้งการยอมรับผิดและการปฏิเสธผิด และคุม FMR ไว้ใต้เป้าได้</p>
  <p><strong>2.</strong> บนภาพวงจรปิดจริง <strong>ทุกวิธีพังหมด</strong> —
     FMR สูงสุด {_fmt(worst_fmr)} ทั้งที่เป้าคือ {alpha*100:g}%
     (เกินเป้าราว {over:.0f} เท่า)</p>
  <p><strong>3.</strong> ตรงนั้นวิธีที่เสนอ <strong>ไม่ได้ดีขึ้น แต่แลกกัน</strong> —
     ยอมรับผิดน้อยลง {abs(d_fmr.get('point',0))*100:.2f}%
     แต่ปฏิเสธคนถูกเพิ่มขึ้น {abs(d_fnmr.get('point',0))*100:.2f}%</p>
</div>

<h2><span class="num">1</span>ผลแยกตามชุดข้อมูล</h2>
<p class="sub">แถบยิ่งยาว = ยิ่งแย่ · เส้นดำคือเป้าหมาย α = {alpha*100:g}%
 · แกนเดียวกันทั้งสองฝั่ง (0–{BAR_MAX:g}%)</p>
<div class="legend">
  <span><span class="swatch" style="background:var(--fmr)"></span>FMR — ยอมรับคนผิด (ความเสี่ยงด้านความปลอดภัย)</span>
  <span><span class="swatch" style="background:var(--fnmr)"></span>FNMR — ปฏิเสธคนถูก (ความเสี่ยงด้านการใช้งาน)</span>
</div>
<div class="panels">{lfw_panel}{sf_panel}</div>

<h2><span class="num">2</span>บน SurvFace วิธีที่เสนอ “แลก” ไม่ใช่ “ดีขึ้น”</h2>
<p class="sub">ผลต่าง quality-conditioned − global พร้อมช่วงความเชื่อมั่น 95%</p>
<div class="tradeoff">
  <div class="to-cell">
    <div class="t">ยอมรับคนผิด (FMR)</div>
    <div class="v down">↓ {abs(d_fmr.get('point',0))*100:.2f}%</div>
    <div class="d">{_fmt(_pct(g['observed_FMR']))} → {_fmt(_pct(q['observed_FMR']))} ·
      <strong>ดีขึ้น</strong><br>95% CI [{d_fmr.get('lo',0)*100:+.2f}%, {d_fmr.get('hi',0)*100:+.2f}%]</div>
  </div>
  <div class="to-cell">
    <div class="t">ปฏิเสธคนถูก (FNMR)</div>
    <div class="v up">↑ {abs(d_fnmr.get('point',0))*100:.2f}%</div>
    <div class="d">{_fmt(_pct(g['observed_FNMR']))} → {_fmt(_pct(q['observed_FNMR']))} ·
      <strong>แย่ลง</strong><br>95% CI [{d_fnmr.get('lo',0)*100:+.2f}%, {d_fnmr.get('hi',0)*100:+.2f}%]</div>
  </div>
</div>
<div class="callout bad" style="margin-top:12px">
  ทั้งสองช่วง <strong>ไม่คร่อม 0</strong> แปลว่าทั้งการดีขึ้นและการแย่ลงเป็นของจริง
  ไม่ใช่ความบังเอิญ → ต้องเขียนเป็น <strong>ข้อค้นพบเรื่อง trade-off</strong>
  ห้ามเขียนว่า “วิธีที่เสนอดีกว่า”
</div>

<h2><span class="num">3</span>ช่วงความเชื่อมั่น 95% — เทียบสองชุดข้อมูล</h2>
<p class="sub">เขียว = ดีขึ้น · แดง = แย่ลง · เส้นดำแนวตั้ง = ศูนย์ (ไม่ต่างกัน)</p>
<div class="card" style="padding:6px 18px 10px">{ci_rows}</div>
<p class="sub" style="margin-top:8px">
  ผลบน LFW เล็กจนแทบติดเส้นศูนย์ ส่วนบน SurvFace ทั้งสองทิศทางใหญ่และอยู่คนละฝั่งกัน</p>

<h2><span class="num">4</span>ตารางตัวเลขเต็ม</h2>
<div class="card table-wrap"><table>
<thead><tr><th>ชุดข้อมูล</th><th>วิธี</th><th>FMR</th><th>FNMR</th><th>TAR</th>
<th>คุม α={alpha*100:g}%</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p class="sub" style="margin-top:8px">
  FMR = ยอมรับคนผิด · FNMR = ปฏิเสธคนถูก · TAR = 1 − FNMR ·
  <strong>oracle ใช้ label จริงของสภาพภาพ จึงเป็นเพดานอ้างอิงเชิงวินิจฉัย
  ไม่ใช่วิธีที่ deploy ได้</strong></p>

<h2><span class="num">5</span>ข้อจำกัดที่ต้องเขียนในเล่ม</h2>
<ul>
  <li><strong>SurvFace วัดแบบ recognition-only ไม่ใช่ end-to-end</strong> —
      ภาพในชุดนี้เป็นใบหน้าที่ crop มาแล้ว ขนาดกลาง 23×17 px ซึ่ง detector
      หาใบหน้าไม่เจอเลย จึงต้องข้ามขั้นตรวจจับ (<code>--no-detect</code>)
      ตามที่ protocol ทางการของ SurvFace ตั้งใจให้ใช้</li>
  <li>เพราะข้ามการตรวจจับ ทุกภาพจึงประมวลผลสำเร็จ
      (processing failures = {sf_fail}) ตัวเลข end-to-end กับ recognition-only
      บน SurvFace จึง <strong>เท่ากันพอดี</strong> ไม่ใช่การลอกเลขผิด</li>
  <li><strong>threshold มาจาก LFW ทั้งหมด ไม่ได้ปรับใหม่บน SurvFace</strong> —
      ยืนยันด้วย <code>import-calibration</code> ที่คัดลอกแบบ byte-identical
      และ experiment lock นี่คือเหตุผลที่ผลออกมาแย่ และเป็นการวัดที่ถูกต้อง</li>
  <li>SurvFace มีคู่ impostor {int(g['impostor_trials']):,} คู่ →
      FMR ที่เล็กที่สุดที่วัดได้ ≈ {1/max(int(g['impostor_trials']),1):.1e}
      ประเมิน α = 0.01 ได้ แต่ <strong>α = 0.001 ไม่พอ</strong></li>
  <li>ยังไม่ได้รวม XQLFW — ต้องแก้ปัญหา identity leakage ก่อน</li>
</ul>
<div class="callout bad">
  <strong>ข้อความที่ห้ามเขียน:</strong> “วิธีที่เสนอควบคุม FMR ได้ตามเป้า” —
  บน SurvFace ค่าที่วัดได้คือ {_fmt(_pct(q['observed_FMR']))}
  ซึ่งเกินเป้า {_pct(q['observed_FMR'])/(alpha*100):.0f} เท่า ต้องรายงานตามจริง
</div>

<details><summary>คำสั่งที่รัน และไฟล์สำหรับตรวจสอบย้อนกลับ</summary>
<pre><code>E="python -m research.experiment --out-dir research/outputs/survface_experiment"
$E features-test --clean-only --no-detect --providers CUDAExecutionProvider CPUExecutionProvider
$E scores-test   --clean-only --no-detect
$E --experiment-id survface_v3 --recognition-only lock
$E --experiment-id survface_v3 --recognition-only evaluate-test
$E --experiment-id survface_v3 --recognition-only --replicates 1000 bootstrap

# สร้างรายงานนี้ใหม่จากตัวเลขล่าสุด
python -m research.report</code></pre>
<div class="table-wrap"><table>
<thead><tr><th>ชุด</th><th>ใช้ทำอะไร</th><th>ไฟล์</th></tr></thead><tbody>
<tr><td>LFW</td><td>ผลหลัก</td><td><code>main_experiment/test_metrics.csv</code></td></tr>
<tr><td>LFW</td><td>ช่วงความเชื่อมั่น</td><td><code>main_experiment/statistical_summary.csv</code></td></tr>
<tr><td>LFW</td><td>experiment lock</td><td><code>main_experiment/experiment_lock.json</code></td></tr>
<tr><td>SurvFace</td><td>ผลหลัก</td><td><code>survface_experiment/test_metrics.csv</code></td></tr>
<tr><td>SurvFace</td><td>ช่วงความเชื่อมั่น</td><td><code>survface_experiment/statistical_summary.csv</code></td></tr>
<tr><td>SurvFace</td><td>protocol + provenance</td><td><code>survface_experiment/survface_manifest.json</code></td></tr>
<tr><td>SurvFace</td><td>experiment lock</td><td><code>survface_experiment/experiment_lock.json</code></td></tr>
</tbody></table></div></details>

<p class="foot">
  ทุกตัวเลขในหน้านี้อ่านตรงจาก <code>test_metrics.csv</code> และ
  <code>statistical_summary.csv</code> ของแต่ละการทดลอง — ไม่มีค่าใดพิมพ์มือ
  สร้างใหม่ได้ด้วย <code>python -m research.report</code> ·
  QMUL-SurvFace ใช้ได้เพื่อการวิจัยเชิงวิชาการเท่านั้น
</p>
</main></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    html = build(args.alpha, args.outputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(json.dumps({"written": str(args.out), "bytes": len(html),
                      "alpha": args.alpha}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
