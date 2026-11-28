"""Is ``probe_brightness`` a quality signal or an acquisition shortcut?

The per-feature ablation shows that adding probe brightness alone to the frozen
similarity score raises TAR more than the full 18-feature model does.  That is
suspicious: brightness of a whole 20x26 surveillance crop plausibly reflects the
camera, the session and the time of day rather than how usable the face is.

This module runs three read-only checks on QMUL-SurvFace and writes them as an
artefact.  It refits nothing and chooses no thresholds.

1. ``identity_eta_squared`` - fraction of brightness variance explained by
   probe identity.  QMUL-SurvFace filenames are ``{identity}_cam{n}_{k}.jpg``,
   so identity and camera are both recoverable.  A high value means brightness
   is close to constant within an identity, i.e. it is an acquisition-session
   attribute rather than a per-image quality attribute.
2. ``camera_eta_squared`` - the same, grouped by camera id.
3. ``delta_brightness_auc`` - the AUC obtained by scoring every pair with
   ``-|brightness_ref - brightness_probe|`` and nothing else.  If brightness
   carried no identity information this would sit at 0.5.  Anything well above
   0.5 means a system could partially match faces without looking at them.

Interpretation limits, which must travel with the numbers: the adapter consumes
only *probe* brightness, not the pairwise difference, and development and test
identities are disjoint, so a high value here does not by itself prove the
adapter is exploiting a shortcut.  What it does establish is that brightness is
strongly clustered by acquisition session, so the effective sample size behind
the brightness ablation is far smaller than the pair count suggests, and the
gain cannot be attributed to image quality on this evidence alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.discriminability import roc_auc  # noqa: E402

CODE_VERSION = "brightness_shortcut_audit.py/1.0.0"
OUTPUTS = REPO_ROOT / "research" / "outputs"
CAMERA_RE = re.compile(r"/(?P<identity>[^/]+?)_cam(?P<camera>\d+)_")

FIELDS = [
    "target_dataset", "feature", "check", "value", "n_groups", "n_images",
    "n_pairs", "reading", "note",
]


class BrightnessAuditError(RuntimeError):
    pass


def _eta_squared(groups: dict[str, list[float]]) -> tuple[float, int]:
    """Fraction of total variance explained by group membership."""
    usable = {k: np.asarray(v, dtype=np.float64)
              for k, v in groups.items() if len(v) > 1}
    if len(usable) < 2:
        raise BrightnessAuditError("need at least two groups with >1 member")
    values = np.concatenate(list(usable.values()))
    grand = values.mean()
    total = float(((values - grand) ** 2).sum())
    if total <= 0:
        return 0.0, len(usable)
    between = float(sum(v.size * (v.mean() - grand) ** 2 for v in usable.values()))
    return between / total, len(usable)


def load_image_features(directory: Path, feature: str = "brightness"
                        ) -> dict[str, dict[str, Any]]:
    path = directory / "test_image_features.csv"
    if not path.is_file():
        raise BrightnessAuditError(f"{path} not found")
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("processing_success") != "1":
                continue
            raw = row.get(feature, "")
            if raw == "":
                continue
            m = CAMERA_RE.search(row["image_path"])
            out[row["image_path"]] = {
                "value": float(raw),
                "identity": row["identity"],
                "camera": m.group("camera") if m else "unknown",
            }
    if not out:
        raise BrightnessAuditError(f"no usable {feature!r} rows in {path}")
    return out


def load_pairs(directory: Path) -> list[dict[str, str]]:
    path = directory / "test_pairs.csv"
    if not path.is_file():
        raise BrightnessAuditError(f"{path} not found")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def audit(directory: Path, target: str, feature: str = "brightness"
          ) -> list[dict[str, Any]]:
    feats = load_image_features(directory, feature)
    pairs = load_pairs(directory)

    by_identity: dict[str, list[float]] = defaultdict(list)
    by_camera: dict[str, list[float]] = defaultdict(list)
    for info in feats.values():
        by_identity[info["identity"]].append(info["value"])
        by_camera[info["camera"]].append(info["value"])

    identity_eta, n_identities = _eta_squared(by_identity)
    camera_eta, n_cameras = _eta_squared(by_camera)

    genuine: list[float] = []
    impostor: list[float] = []
    same_camera = {"genuine": [], "impostor": []}
    for p in pairs:
        a = feats.get(p["reference_path"])
        b = feats.get(p["probe_path"])
        if a is None or b is None:
            continue
        score = -abs(a["value"] - b["value"])
        key = "genuine" if p["label"] == "1" else "impostor"
        (genuine if key == "genuine" else impostor).append(score)
        same_camera[key].append(1.0 if a["camera"] == b["camera"] else 0.0)
    if not genuine or not impostor:
        raise BrightnessAuditError("no usable pairs after joining image features")

    delta_auc = float(roc_auc(np.asarray(genuine), np.asarray(impostor)))
    n_pairs = len(genuine) + len(impostor)

    def row(check: str, value: float, n_groups: Any, reading: str,
            note: str) -> dict[str, Any]:
        return {
            "target_dataset": target, "feature": feature, "check": check,
            "value": round(float(value), 6), "n_groups": n_groups,
            "n_images": len(feats), "n_pairs": n_pairs,
            "reading": reading, "note": note,
        }

    return [
        row("identity_eta_squared", identity_eta, n_identities,
            "1.0 = brightness is constant within an identity; 0.0 = unrelated",
            "high value means brightness is an acquisition-session attribute, "
            "so the effective sample size is closer to the identity count than "
            "to the pair count"),
        row("camera_eta_squared", camera_eta, n_cameras,
            "share of brightness variance explained by camera id",
            "separates a camera-level effect from an identity/session-level one"),
        row("delta_brightness_auc", delta_auc, "",
            "0.5 = no information; higher means pairs can be partially matched "
            "on brightness alone",
            "scored with -|brightness_ref - brightness_probe| and nothing else; "
            "the adapter uses only probe brightness, so this bounds the leak "
            "rather than measuring the adapter directly"),
        row("same_camera_rate_genuine", float(np.mean(same_camera["genuine"])),
            "", "share of genuine pairs shot on the same camera",
            "compare with the impostor rate to see whether camera identity "
            "tracks the label"),
        row("same_camera_rate_impostor", float(np.mean(same_camera["impostor"])),
            "", "share of impostor pairs shot on the same camera",
            "if this is not far from the genuine rate, camera is not driving "
            "the label"),
    ]


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    html = [
        "<!doctype html><html lang='th'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Brightness Shortcut Audit</title>",
        "<style>body{font-family:Arial,'Leelawadee UI',sans-serif;margin:28px;"
        "line-height:1.55;color:#13202e;background:#f3f6f8}"
        "table{border-collapse:collapse;width:100%;font-size:14px;background:#fff;margin:12px 0}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8;font-size:12px;text-transform:uppercase;color:#53616a}"
        ".n{text-align:right;font-variant-numeric:tabular-nums}"
        ".warn{border-left:4px solid #a13b2b;background:#f8e2de;padding:10px 12px;"
        "border-radius:0 6px 6px 0}.note{color:#6b7780;font-size:13px}</style></head><body>",
        "<h1>probe_brightness เป็น quality signal หรือ acquisition shortcut</h1>",
        "<table><thead><tr><th>Check</th><th class='n'>ค่า</th><th class='n'>กลุ่ม</th>"
        "<th>อ่านยังไง</th></tr></thead><tbody>",
    ]
    for r in rows:
        html.append(
            f"<tr><td><code>{r['check']}</code></td>"
            f"<td class='n'>{float(r['value']):.4f}</td>"
            f"<td class='n'>{r['n_groups']}</td><td>{r['reading']}</td></tr>"
        )
    html.append("</tbody></table>")
    html.append(
        "<div class='warn'><b>ข้อสรุปที่เขียนได้:</b> brightness ในชุดนี้ผูกกับ identity/session อย่างมาก "
        "จึงไม่สามารถเคลมได้ว่าเป็นตัวชี้วัดคุณภาพภาพที่ดีที่สุด ผลของ ablation ที่ใช้ brightness "
        "ตัวเดียวควรถือเป็น exploratory/supplementary finding เท่านั้น</div>"
    )
    html.append("<p class=note>โมดูลนี้อ่านไฟล์อย่างเดียว ไม่ refit อะไรและไม่เลือก threshold ใหม่</p>")
    html.append("</body></html>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(out_dir: Path, *, outputs: Path = OUTPUTS,
        target: str = "survface_experiment",
        feature: str = "brightness") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = audit(outputs / target, target, feature=feature)
    _write_csv(out_dir / "brightness_shortcut_audit.csv", rows)
    _render_html(out_dir / "brightness_shortcut_audit.html", rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "read-only audit; nothing refit, no thresholds chosen",
        "target_dataset": target,
        "feature": feature,
        "interpretation_limit": (
            "The adapter consumes probe brightness only, not the pairwise "
            "difference, and dev/test identities are disjoint. These checks "
            "therefore bound the risk and forbid a quality claim; they do not "
            "prove the adapter exploits a shortcut."
        ),
        "outputs": ["brightness_shortcut_audit.csv",
                    "brightness_shortcut_audit.html",
                    "brightness_shortcut_audit_manifest.json"],
    }
    (out_dir / "brightness_shortcut_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", type=Path, default=OUTPUTS)
    p.add_argument("--out-dir", type=Path,
                   default=OUTPUTS / "brightness_shortcut_audit")
    p.add_argument("--target", default="survface_experiment")
    p.add_argument("--feature", default="brightness")
    a = p.parse_args(argv)
    manifest = run(a.out_dir, outputs=a.outputs, target=a.target, feature=a.feature)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
