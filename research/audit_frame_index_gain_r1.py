"""Descriptive audit: does the quality-gap gain concentrate in same-camera genuine
pairs whose filename frame indices are close (likely same tracklet)?
Read-only over cached outputs. No pixels opened."""
import csv, os, re, sys, statistics as st
from collections import defaultdict

ROOT = sys.argv[1]
COHORTS = {
    "internal_validation_1": "survface_symmetric_quality_gap_validation_v1",
    "internal_replication_2": "survface_symmetric_quality_gap_replication_v1",
    "519_identity_holdout": "qmagface_survface_comparison_v2",
    "official_survface_test": "survface_experiment",
}
PRED = os.path.join(ROOT, "mdpi_r1_13d_interaction_control_v1", "pair_predictions.csv")
PAT = re.compile(r"^(\d+)_cam(\d+)_(\d+)\.\w+$")

preds = defaultdict(dict)  # (cohort,target,model) -> pair_id -> accept
for r in csv.DictReader(open(PRED, encoding="utf-8")):
    c = r["cohort"].replace("_retrospective", "")
    if r["label"] != "1":
        continue
    preds[(c, r["development_fmr_target"], r["model"])][r["pair_id"]] = int(r["accept"])


def parse(p):
    m = PAT.match(os.path.basename(p.split("::")[-1]))
    return (m.group(1), m.group(2), int(m.group(3))) if m else None


def bucket(ref, probe):
    a, b = parse(ref), parse(probe)
    if not a or not b:
        return "unparsed", None
    if a[1] != b[1]:
        return "cross_cam", None
    g = abs(a[2] - b[2])
    if g <= 2:
        return "same_cam_dIdx<=2", g
    if g <= 10:
        return "same_cam_dIdx3-10", g
    return "same_cam_dIdx>10", g


for cohort, d in COHORTS.items():
    pairs = {r["pair_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, d, "test_pairs.csv"), encoding="utf-8")) if r["label"] == "1"}
    scores = {}
    sp = os.path.join(ROOT, d, "test_scores.csv")
    if os.path.exists(sp):
        for r in csv.DictReader(open(sp, encoding="utf-8")):
            s = r.get("score") or r.get("similarity_score")
            if s not in (None, ""):
                scores[r["pair_id"]] = float(s)
    strata = defaultdict(list)
    for pid, r in pairs.items():
        b, _ = bucket(r["reference_path"], r["probe_path"])
        strata[b].append(pid)
    for target in ("0.005", "0.01"):
        p12 = preds.get((cohort, target, "12D_pair_mean"), {})
        p15 = preds.get((cohort, target, "15D_with_gaps"), {})
        if not p12:
            continue
        print(f"\n## {cohort}  target={target}")
        print(f"{'stratum':22s} {'n':>5s} {'TAR12':>7s} {'TAR15':>7s} {'dTAR_pp':>8s} {'med_cos':>8s}")
        for b in ("same_cam_dIdx<=2", "same_cam_dIdx3-10", "same_cam_dIdx>10", "cross_cam", "unparsed"):
            ids = [p for p in strata.get(b, []) if p in p12 and p in p15]
            if not ids:
                continue
            t12 = sum(p12[p] for p in ids) / len(ids)
            t15 = sum(p15[p] for p in ids) / len(ids)
            cs = [scores[p] for p in ids if p in scores]
            mc = f"{st.median(cs):.3f}" if cs else "  n/a"
            print(f"{b:22s} {len(ids):5d} {100*t12:7.2f} {100*t15:7.2f} {100*(t15-t12):+8.2f} {mc:>8s}")
