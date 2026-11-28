"""Check whether 1,600 versus 3,200 optimizer steps change frozen decisions."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import analyze_qmagface_survface_comparison_v2 as thresholding  # noqa: E402
from research import reanalyze_frozen_quality_gap_benchmarks as evaluation  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap  # noqa: E402
from research.evaluate_survface_identity_validation import load_adapter  # noqa: E402
from research.metric_adapter import fit_metric_adapter  # noqa: E402

FIT = ROOT / "research/outputs/survface_calib"
OUT = ROOT / "research/outputs/mdpi_r1_convergence_score_sensitivity_v1"
MODEL_1600 = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
TARGETS = (0.01, 0.005)
COHORTS = {
    "519_identity_holdout": ROOT / "research/outputs/qmagface_survface_comparison_v2",
    "official_survface_test": ROOT / "research/outputs/survface_experiment",
}


def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()


def write_csv(p: Path, rows: list[dict[str, Any]]) -> None:
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main() -> None:
    if OUT.exists(): raise FileExistsError(OUT)
    cal_rows=gap.prepare_gap_rows(FIT,"test",split_override="dev")
    cal_pairs=mean_base.read_csv(FIT/"test_pairs.csv")
    cal_ids=sorted(r["identity"] for r in mean_base.read_csv(FIT/"test_identities.csv"))
    counts,boot_meta=thresholding.calibration_bootstrap_multiplicities(cal_pairs,cal_ids)
    models={
        "1600_steps":load_adapter(MODEL_1600),
        "3200_steps":fit_metric_adapter(gap.prepare_gap_rows(FIT,"dev",split_override="dev"),
                                         seed=20260727,max_iter=3200,feature_specs=gap.GAP_FEATURES),
    }
    for m in models.values():
        if m.preprocessor.feature_names != [n for n,_ in gap.GAP_FEATURES]:
            raise RuntimeError("Feature schema mismatch")
    thresholds={}
    threshold_rows=[]
    for name,model in models.items():
        probs_by_id={r.pair_id:float(s) for r,s in zip(cal_rows,model.predict_proba(cal_rows))}
        scores=np.asarray([probs_by_id[r["pair_id"]] for r in cal_pairs])
        thresholds[name]={}
        for target in TARGETS:
            result=thresholding.conservative_threshold(cal_pairs,scores,counts,cal_ids,target)
            thresholds[name][str(target)]=float(result["score_threshold"])
            threshold_rows.append({"model":name,**result})

    metric_rows=[];contrast_rows=[]
    for ci,(cohort,directory) in enumerate(COHORTS.items()):
        rows=gap.prepare_gap_rows(directory,"test",split_override="test")
        probs={n:np.asarray(m.predict_proba(rows),dtype=np.float64) for n,m in models.items()}
        processed=np.asarray([r.processed for r in rows],dtype=bool)
        labels=np.asarray([r.label for r in rows],dtype=np.int8)
        for target in TARGETS:
            accepted={n:(p>=thresholds[n][str(target)])&processed for n,p in probs.items()}
            intervals,paired=evaluation.identity_cluster_bootstrap(rows,accepted,seed=20261125+ci+int(target*100))
            for name,p in probs.items():
                point=evaluation.point_metrics(rows,accepted[name])
                valid=processed&np.isfinite(p)
                metric_rows.append({"cohort":cohort,"development_fmr_target":target,"model":name,
                                    "threshold":thresholds[name][str(target)],**point,
                                    "AUC":evaluation.auc_rank(labels[valid],p[valid]),**intervals[name]})
            contrast_rows.append({"cohort":cohort,"development_fmr_target":target,
                                  "contrast":"3200_steps_minus_1600_steps",
                                  **paired["3200_steps_minus_1600_steps"]})
    inputs=[Path(__file__),Path(thresholding.__file__),Path(gap.__file__),Path(evaluation.__file__),
            ROOT/"research/metric_adapter.py",MODEL_1600,
            *(FIT/f"test_{n}" for n in ("pairs.csv","identities.csv","scores.csv","image_features.csv","embeddings.npy")),
            *(FIT/f"dev_{n}" for n in ("pairs.csv","scores.csv","image_features.csv","embeddings.npy")),
            *(p/f"test_{n}" for p in COHORTS.values() for n in ("pairs.csv","scores.csv","image_features.csv","embeddings.npy","identities.csv"))]
    OUT.mkdir(parents=True)
    write_csv(OUT/"frozen_thresholds.csv",threshold_rows)
    write_csv(OUT/"metrics.csv",metric_rows)
    write_csv(OUT/"paired_contrasts.csv",contrast_rows)
    manifest={"analysis_id":"mdpi_r1_convergence_score_sensitivity_v1",
              "created_utc":datetime.now(timezone.utc).isoformat(),
              "status":"post-hoc sensitivity; evaluation outcomes previously viewed",
              "training_only_loss_at_1600":0.541918388492353,
              "training_only_loss_at_3200":float(models["3200_steps"].train_loss),
              "threshold_rule":"same calibration-only point FMR plus one-sided 95% identity-bootstrap upper bound rule",
              "threshold_bootstrap":boot_meta,
              "input_sha256":{str(p.relative_to(ROOT)):sha(p) for p in inputs},
              "outputs":["frozen_thresholds.csv","metrics.csv","paired_contrasts.csv"]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"manifest":manifest,"metrics":metric_rows,"contrasts":contrast_rows},indent=2,ensure_ascii=False))


if __name__=="__main__": main()
