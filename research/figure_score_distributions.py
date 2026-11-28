"""One page showing *why* the cross-domain numbers look the way they do.

The cross-calibration matrix reports what happens at one operating point. It
cannot show the reader whether a bad cell is a misplaced threshold or an
overlapping score distribution - those look identical in a table of FMR and
FNMR. This figure shows the mechanism directly:

**Left - score distributions.** Genuine and impostor scores per dataset, drawn
on a shared axis. The distance between the two humps is the discriminability
the model actually has on that data. The *impostor* hump is the one to watch:
when it slides to the right, strangers start looking alike and the threshold
has to follow, which is exactly the cross-domain failure the matrix reports.

**Right - detection error trade-off.** FMR against FNMR over the whole
threshold sweep, on logarithmic axes. A curve nearer the origin is a better
system at *every* operating point, so this separates "wrong threshold" from
"weak representation" at a glance. The marker on each curve is the best point
reachable at the target FMR **on that dataset's own scores** - an in-domain
upper reference, not an achieved result.

Everything is computed from the score files and drawn as inline SVG: no
plotting library, no external assets, no network. Open the HTML anywhere.

Usage::

    python -m research.figure_score_distributions
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.discriminability import (  # noqa: E402
    ScoreArrays, d_prime, equal_error_rate, operating_point_at_fmr, roc_auc,
    split_scores, sweep_rates,
)
from research.evaluate import load_trials  # noqa: E402

CODE_VERSION = "figure_score_distributions.py/1.0.0"

OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_HTML = OUTPUTS / "score_distributions_figure.html"
DEFAULT_MANIFEST = OUTPUTS / "score_distributions_manifest.json"

# Colour-blind-safe, distinguishable in greyscale by ordering.
SERIES_COLOURS = ("#1f6b7c", "#a8641a", "#7d3c98")

HIST_BINS = 64
SCORE_RANGE = (-0.3, 1.0)

# A DET sweep has one point per observed score - tens of thousands of them.
# The curve is monotone, so evenly decimating it is visually lossless at screen
# resolution and keeps the page small enough to open anywhere.
MAX_DET_POINTS = 600


class Dataset(NamedTuple):
    label: str
    directory: str
    split: str


LAYOUT: tuple[Dataset, ...] = (
    Dataset("LFW", "main_experiment", "test"),
    Dataset("XQLFW", "xqlfw_experiment", "test"),
    Dataset("QMUL-SurvFace", "survface_experiment", "test"),
)


class FigureError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def load_dataset(outputs: Path, ds: Dataset, quality_column: str
                 ) -> tuple[ScoreArrays, dict[str, Any]]:
    f = outputs / ds.directory / f"{ds.split}_scores.csv"
    if not f.is_file():
        raise FigureError(f"{f} not found - run `scores-{ds.split}` first")
    trials = load_trials(f, ds.split, quality_column)
    arrays = split_scores(trials)
    stats = {
        "label": ds.label,
        "auc": roc_auc(arrays.genuine, arrays.impostor),
        "d_prime": d_prime(arrays.genuine, arrays.impostor),
        "genuine_mean": float(arrays.genuine.mean()),
        "impostor_mean": float(arrays.impostor.mean()),
        "genuine_trials": int(arrays.genuine.size),
        "impostor_trials": int(arrays.impostor.size),
        **equal_error_rate(arrays.genuine, arrays.impostor),
    }
    return arrays, stats


# --------------------------------------------------------------------------- #
# SVG primitives
# --------------------------------------------------------------------------- #
def _hist_path(values: np.ndarray, x0: float, x1: float, y0: float, y1: float
               ) -> str:
    """Closed polygon of a density histogram, scaled to its own maximum."""
    counts, edges = np.histogram(values, bins=HIST_BINS, range=SCORE_RANGE)
    peak = counts.max() or 1
    centres = (edges[:-1] + edges[1:]) / 2.0
    sx = (x1 - x0) / (SCORE_RANGE[1] - SCORE_RANGE[0])
    pts = [f"{x0:.1f},{y1:.1f}"]
    for c, v in zip(centres, counts):
        px = x0 + (c - SCORE_RANGE[0]) * sx
        py = y1 - (v / peak) * (y1 - y0)
        pts.append(f"{px:.1f},{py:.1f}")
    pts.append(f"{x1:.1f},{y1:.1f}")
    return " ".join(pts)


def distribution_svg(arrays: ScoreArrays, stats: dict[str, Any],
                     colour: str, width: int = 430, height: int = 168) -> str:
    """One dataset's genuine/impostor score distributions."""
    ml, mr, mt, mb = 10, 10, 16, 30
    x0, x1 = ml, width - mr
    y0, y1 = mt, height - mb

    ticks = []
    for v in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        px = x0 + (v - SCORE_RANGE[0]) * (x1 - x0) / (SCORE_RANGE[1] - SCORE_RANGE[0])
        ticks.append(
            f'<line x1="{px:.1f}" y1="{y1}" x2="{px:.1f}" y2="{y1 + 4}" '
            f'class="ax"/><text x="{px:.1f}" y="{y1 + 17}" class="tick" '
            f'text-anchor="middle">{v:g}</text>')

    imp_mean_x = x0 + (stats["impostor_mean"] - SCORE_RANGE[0]) * \
        (x1 - x0) / (SCORE_RANGE[1] - SCORE_RANGE[0])

    return f"""<svg viewBox="0 0 {width} {height}" role="img"
     aria-label="การกระจายคะแนนของ {escape(stats['label'])}">
  <polygon points="{_hist_path(arrays.impostor, x0, x1, y0, y1)}"
           class="imp"/>
  <polygon points="{_hist_path(arrays.genuine, x0, x1, y0, y1)}"
           fill="{colour}" fill-opacity="0.32" stroke="{colour}"
           stroke-width="1.4"/>
  <line x1="{imp_mean_x:.1f}" y1="{y0}" x2="{imp_mean_x:.1f}" y2="{y1}"
        class="mean"/>
  <text x="{imp_mean_x + 5:.1f}" y="{y0 + 11}" class="mean-lab halo"
        >ค่าเฉลี่ย impostor {stats['impostor_mean']:.3f}</text>
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="ax"/>
  {''.join(ticks)}
</svg>"""


def det_svg(curves: list[tuple[str, np.ndarray, np.ndarray, dict[str, float]]],
            fmr_target: float, width: int = 470, height: int = 400) -> str:
    """Detection error trade-off on logarithmic axes."""
    ml, mr, mt, mb = 56, 14, 14, 46
    x0, x1 = ml, width - mr
    y0, y1 = mt, height - mb
    lo, hi = -3.0, 0.0                      # log10 of 0.001 .. 1.0

    def px(fmr: float) -> float:
        return x0 + (max(min(np.log10(fmr), hi), lo) - lo) / (hi - lo) * (x1 - x0)

    def py(fnmr: float) -> float:
        return y1 - (max(min(np.log10(fnmr), hi), lo) - lo) / (hi - lo) * (y1 - y0)

    grid, labels = [], []
    for e in range(int(lo), int(hi) + 1):
        v = 10.0 ** e
        gx, gy = px(v), py(v)
        grid.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y1}" class="grid"/>')
        grid.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" class="grid"/>')
        txt = f"{v:g}" if v >= 0.01 else f"{v:.3f}"
        labels.append(f'<text x="{gx:.1f}" y="{y1 + 16}" class="tick" '
                      f'text-anchor="middle">{txt}</text>')
        labels.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" class="tick" '
                      f'text-anchor="end">{txt}</text>')

    tx = px(fmr_target)
    # label sits at the foot of the line: the top of the plot is where the
    # SurvFace curve and its marker live, and a label there would sit on them
    target = (f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y1}" class="target"/>'
              f'<text x="{tx + 5:.1f}" y="{y1 - 8}" class="target-lab halo">'
              f'เป้าหมาย FMR {fmr_target:.0%}</text>')

    paths, marks, legend = [], [], []
    for idx, (label, fmr, fnmr, op) in enumerate(curves):
        colour = SERIES_COLOURS[idx % len(SERIES_COLOURS)]
        keep = np.flatnonzero((fmr > 0) & (fnmr > 0))
        if keep.size > MAX_DET_POINTS:
            keep = keep[np.linspace(0, keep.size - 1, MAX_DET_POINTS
                                    ).round().astype(int)]
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}"
                       for a, b in zip(fmr[keep], fnmr[keep]))
        paths.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                     f'stroke-width="2" stroke-linejoin="round"/>')
        if op["achieved_fmr"] > 0 and op["fnmr"] > 0:
            marks.append(f'<circle cx="{px(op["achieved_fmr"]):.1f}" '
                         f'cy="{py(op["fnmr"]):.1f}" r="4.5" fill="{colour}" '
                         f'stroke="#fff" stroke-width="1.5"/>')
        ly = y0 + 18 + idx * 19
        legend.append(f'<rect x="{x1 - 150}" y="{ly - 9}" width="11" height="11" '
                      f'rx="2" fill="{colour}"/>'
                      f'<text x="{x1 - 134}" y="{ly}" class="legend">'
                      f'{escape(label)}</text>')

    return f"""<svg viewBox="0 0 {width} {height}" role="img"
     aria-label="เส้น DET เปรียบเทียบสามชุดข้อมูล">
  {''.join(grid)}
  {target}
  {''.join(paths)}
  {''.join(marks)}
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="ax"/>
  <line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="ax"/>
  {''.join(labels)}
  <text x="{(x0 + x1) / 2:.0f}" y="{height - 8}" class="axis-title"
        text-anchor="middle">FMR (มาตราส่วนลอการิทึม)</text>
  <text x="14" y="{(y0 + y1) / 2:.0f}" class="axis-title" text-anchor="middle"
        transform="rotate(-90 14 {(y0 + y1) / 2:.0f})">FNMR</text>
  {''.join(legend)}
</svg>"""


# --------------------------------------------------------------------------- #
def build_html(loaded: list[tuple[Dataset, ScoreArrays, dict[str, Any]]],
               fmr_target: float) -> str:
    curves = []
    panels = []
    rows = []
    for idx, (ds, arrays, stats) in enumerate(loaded):
        colour = SERIES_COLOURS[idx % len(SERIES_COLOURS)]
        _, fmr, fnmr = sweep_rates(arrays.genuine, arrays.impostor)
        op = operating_point_at_fmr(arrays.genuine, arrays.impostor, fmr_target)
        curves.append((ds.label, fmr, fnmr, op))

        panels.append(f"""<figure class="panel">
      <figcaption><span class="dot" style="background:{colour}"></span>
        {escape(ds.label)}
        <span class="sub">AUC {stats['auc']:.3f} · EER {stats['eer']:.1%}
        · d′ {stats['d_prime']:.2f}</span></figcaption>
      {distribution_svg(arrays, stats, colour)}
    </figure>""")

        rows.append(f"""<tr>
      <td>{escape(ds.label)}</td>
      <td class="n">{stats['auc']:.3f}</td>
      <td class="n">{stats['eer']:.1%}</td>
      <td class="n">{stats['d_prime']:.2f}</td>
      <td class="n">{stats['impostor_mean']:.3f}</td>
      <td class="n">{op['tar']:.1%}</td>
    </tr>""")

    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>การกระจายคะแนนและเส้น DET</title>
<style>
 :root {{ --line:#e3e3e0; --ink:#1b1b19; --muted:#5c5b57; }}
 body {{ margin:0; padding:32px 20px 64px; background:#faf9f7; color:var(--ink);
        font:16px/1.6 -apple-system,"Segoe UI",Roboto,"Noto Sans Thai",sans-serif; }}
 main {{ max-width:1000px; margin:0 auto; }}
 h1 {{ font-size:26px; margin:0 0 4px; }}
 .lede {{ color:var(--muted); margin:0 0 26px; max-width:70ch; }}
 .cols {{ display:grid; grid-template-columns:minmax(320px,1fr) minmax(320px,1fr);
         gap:20px; align-items:start; }}
 @media (max-width:820px) {{ .cols {{ grid-template-columns:1fr; }} }}
 .stack {{ display:flex; flex-direction:column; gap:14px; }}
 .panel {{ margin:0; border:1px solid var(--line); border-radius:12px;
          background:#fff; padding:10px 12px 4px; }}
 figcaption {{ font-size:14px; font-weight:650; display:flex; align-items:center;
              gap:8px; flex-wrap:wrap; }}
 .sub {{ font-weight:400; color:var(--muted); font-size:13px; }}
 .dot {{ width:11px; height:11px; border-radius:3px; display:inline-block; }}
 svg {{ width:100%; height:auto; display:block; }}
 .imp {{ fill:#8d8d87; fill-opacity:0.30; stroke:#6e6e68; stroke-width:1.2; }}
 .ax {{ stroke:#9a9a94; stroke-width:1; }}
 .grid {{ stroke:var(--line); stroke-width:1; }}
 .target {{ stroke:#b3261e; stroke-width:1.2; stroke-dasharray:4 3; }}
 .target-lab {{ font-size:11px; fill:#b3261e; }}
 .mean {{ stroke:#6e6e68; stroke-width:1.2; stroke-dasharray:3 3; }}
 .mean-lab {{ font-size:10.5px; fill:#5c5b57; }}
 /* keeps small labels readable where they cross a filled curve */
 .halo {{ paint-order:stroke; stroke:#fff; stroke-width:3px; stroke-linejoin:round; }}
 .tick {{ font-size:11px; fill:var(--muted); }}
 .axis-title {{ font-size:12px; fill:var(--muted); }}
 .legend {{ font-size:12px; fill:var(--ink); }}
 table {{ border-collapse:collapse; width:100%; margin-top:24px;
         background:#fff; border:1px solid var(--line); border-radius:12px;
         overflow:hidden; }}
 th,td {{ padding:9px 12px; text-align:left; border-bottom:1px solid var(--line);
         font-size:14px; }}
 th {{ background:#f2f1ee; font-size:12.5px; color:var(--muted); }}
 td.n {{ text-align:right; font-variant-numeric:tabular-nums; }}
 tr:last-child td {{ border-bottom:none; }}
 .box {{ border:1px solid var(--line); border-left:5px solid var(--ink);
        border-radius:12px; background:#fff; padding:16px 18px; margin:26px 0 0; }}
 ul {{ margin:8px 0 0; padding-left:20px; }} li {{ margin:6px 0; }}
 code {{ background:#f0efec; padding:1px 5px; border-radius:5px; font-size:13.5px; }}
 .foot {{ color:#77756f; font-size:13px; margin-top:28px; }}
</style></head><body><main>
<h1>คะแนนกระจายอย่างไร และเส้น DET บอกอะไร</h1>
<p class="lede">ซ้าย: การกระจายคะแนนคู่บุคคลเดียวกัน (สี) เทียบกับคู่ต่างบุคคล (เทา) ·
 ขวา: FMR เทียบ FNMR ตลอดช่วง threshold · จุดบนเส้นคือจุดที่ดีที่สุดที่ทำได้
 ณ FMR เป้าหมาย <strong>โดยใช้คะแนนของชุดนั้นเอง</strong> จึงเป็นค่าอ้างอิงเพดาน ไม่ใช่ผลที่วัดได้จริง</p>

<div class="cols">
  <div class="stack">{''.join(panels)}</div>
  <figure class="panel">
    <figcaption>เส้น DET <span class="sub">ยิ่งใกล้มุมซ้ายล่างยิ่งดีทุกจุดปฏิบัติการ</span></figcaption>
    {det_svg(curves, fmr_target)}
  </figure>
</div>

<table>
 <thead><tr><th>ชุดข้อมูล</th><th>AUC</th><th>EER</th><th>d′</th>
 <th>ค่าเฉลี่ย impostor</th><th>TAR ที่ FMR เป้าหมาย (ในโดเมน)</th></tr></thead>
 <tbody>{''.join(rows)}</tbody>
</table>

<div class="box">
<strong>อ่านอย่างไร</strong>
<ul>
 <li><strong>ระยะห่างระหว่างสองหุบเขา</strong> คืออำนาจจำแนกที่แบบจำลองมีจริงบนชุดนั้น
     ไม่เกี่ยวกับว่าเลือก threshold ตรงไหน</li>
 <li><strong>หุบเขา impostor ที่เลื่อนไปทางขวา</strong> คือกลไกของความล้มเหลวข้ามโดเมน
     เมื่อคนแปลกหน้าเริ่มดูคล้ายกัน threshold ต้องขยับตาม</li>
 <li><strong>คอลัมน์สุดท้ายของตาราง</strong> ตอบคำถามว่า “ถ้าไปปรับ threshold ใหม่ในโดเมน
     ปลายทางจะแก้ปัญหาได้ไหม” ถ้าค่ายังต่ำ แปลว่าการปรับเทียบใหม่เป็นเงื่อนไขจำเป็น
     แต่ไม่เพียงพอ</li>
 <li>ค่าทั้งหมดคำนวณจากคู่ที่ประมวลผลสำเร็จเท่านั้น (โหมด <code>recognition_only</code>)
     เพราะคู่ที่ประมวลผลไม่สำเร็จไม่มีคะแนนให้จัดอันดับ จำนวนที่ถูกตัดออกบันทึกไว้ใน
     <code>score_discriminability.csv</code></li>
</ul>
</div>

<p class="foot">สร้างเมื่อ {escape(generated)} · ทุกค่าอ่านจาก <code>test_scores.csv</code>
 ของแต่ละไดเรกทอรี สร้างใหม่ด้วย
 <code>python -m research.figure_score_distributions</code></p>
</main></body></html>
"""


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--html", type=Path, default=DEFAULT_HTML)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--fmr-target", type=float, default=0.01)
    ap.add_argument("--quality-column", default="probe_blur_score")
    args = ap.parse_args(argv)

    loaded = []
    for ds in LAYOUT:
        arrays, stats = load_dataset(args.outputs, ds, args.quality_column)
        loaded.append((ds, arrays, stats))

    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(build_html(loaded, args.fmr_target), encoding="utf-8")

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "fmr_target": args.fmr_target,
        "datasets": [{"label": d.label, "directory": d.directory,
                      "split": d.split} for d in LAYOUT],
        "statistics": [s for _, _, s in loaded],
        "evaluation_mode": "recognition_only",
        "marker_status": ("the marker on each DET curve is fitted and measured "
                          "on the same scores: an in-domain upper reference, "
                          "not an achieved result"),
        "rendering": "inline SVG computed in Python; no plotting library, no external assets",
        "outputs": [args.html.name, args.manifest.name],
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    print(json.dumps({"html": str(args.html), "manifest": str(args.manifest),
                      "datasets": len(loaded)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
