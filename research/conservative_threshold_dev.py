"""Explore stricter FMR operating targets using development data only.

This script reuses the frozen v1 adapter and compares threshold targets on the
identity-disjoint SurvFace-training calibration holdout. It never loads the
LFW, XQLFW, or official SurvFace benchmark test outputs. The stricter-target
analysis was initiated after prior review of benchmark outcomes, so it is
exploratory and not a blind or confirmatory analysis. The reported TAR is
measured on the same calibration holdout used to select the threshold and is
therefore descriptive, not an independent performance estimate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.calibration import Trial, select_threshold
from research.metric_adapter import (
    MetricAdapter,
    MetricPreprocessor,
    _prob_trials,
    _row_identities,
    load_metric_rows,
)


DEFAULT_OUTPUTS = Path("research/outputs")
DEFAULT_INPUT = DEFAULT_OUTPUTS / "survface_calib"
DEFAULT_MODEL = (
    DEFAULT_OUTPUTS
    / "survface_holdout_adapter_split_v1"
    / "adapter"
    / "metric_adapter_model.json"
)
DEFAULT_OUT = DEFAULT_OUTPUTS / "survface_conservative_threshold_dev_v1"
DEFAULT_ALPHAS = (0.01, 0.005, 0.0025)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_adapter(path: Path) -> MetricAdapter:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["preprocessor"] = MetricPreprocessor(**raw["preprocessor"])
    for metadata_key in (
        "model_type",
        "output",
        "uses_condition_label",
        "feature_family",
    ):
        raw.pop(metadata_key, None)
    return MetricAdapter(**raw)


def _global_trials(rows: Sequence[Any]) -> list[Trial]:
    return [
        Trial(
            pair_id=row.pair_id,
            label=row.label,
            score=row.score,
            condition=row.condition,
            quality=row.features.get("probe_blur_score", float("nan")),
            ref_identity=row.ref_identity,
            probe_identity=row.probe_identity,
            processed=row.processed,
            split=row.split,
        )
        for row in rows
    ]


def _input_paths(input_dir: Path, fit_split: str, calibration_split: str) -> list[Path]:
    names = (
        "embeddings.npy",
        "images.csv",
        "image_features.csv",
        "pairs.csv",
        "scores.csv",
        "identities.csv",
        "features_manifest.json",
        "scores_manifest.json",
    )
    paths = [input_dir / "split_manifest.json"]
    for split in (fit_split, calibration_split):
        paths.extend(input_dir / f"{split}_{name}" for name in names)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing development inputs: " + ", ".join(missing))
    return paths


def run(
    *,
    input_dir: Path = DEFAULT_INPUT,
    model_path: Path = DEFAULT_MODEL,
    out_dir: Path = DEFAULT_OUT,
    fit_split: str = "dev",
    calibration_split: str = "test",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not alphas or any(not 0.0 < alpha < 1.0 for alpha in alphas):
        raise ValueError("alphas must be a non-empty sequence strictly between 0 and 1")

    fit_rows = load_metric_rows(input_dir, fit_split)
    # This 'test' split is the held-out identity partition inside the SurvFace
    # training data directory. Override the label to 'dev' so test-data guards
    # remain active for every threshold-selection operation.
    calibration_rows = load_metric_rows(
        input_dir, calibration_split, split_override="dev"
    )
    fit_ids = _row_identities(fit_rows)
    calibration_ids = _row_identities(calibration_rows)
    if fit_ids & calibration_ids:
        raise ValueError(
            f"Fit and calibration identities overlap: {len(fit_ids & calibration_ids)}"
        )
    if any(row.split != "dev" for row in fit_rows + calibration_rows):
        raise ValueError("All rows must be tagged development data")

    adapter = _load_adapter(model_path)
    probabilities = adapter.predict_proba(calibration_rows)
    adapter_trials = _prob_trials(calibration_rows, probabilities, "dev")
    global_trials = _global_trials(calibration_rows)

    records: list[dict[str, Any]] = []
    for alpha in sorted(set(float(value) for value in alphas), reverse=True):
        for method, trials in (
            ("global_cosine", global_trials),
            ("quality_aware_metric_adapter", adapter_trials),
        ):
            selected = select_threshold(trials, alpha, end_to_end=True)
            records.append(
                {
                    "alpha_target": alpha,
                    "method": method,
                    "selected_threshold": selected["selected_threshold"],
                    "calibration_FMR": selected["development_FMR"],
                    "calibration_TAR": selected["development_TAR"],
                    "false_matches": selected["false_matches"],
                    "genuine_trials": selected["genuine_trials"],
                    "impostor_trials": selected["impostor_trials"],
                    "fit_identity_count": len(fit_ids),
                    "calibration_identity_count": len(calibration_ids),
                    "identity_overlap": 0,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "development_threshold_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    inputs = _input_paths(input_dir, fit_split, calibration_split)
    manifest = {
        "experiment_id": "survface_conservative_threshold_dev_v1",
        "purpose": "development-only threshold sensitivity; not benchmark evaluation",
        "analysis_motivation": (
            "Initiated after prior review of benchmark outcomes; exploratory and not blind or confirmatory."
        ),
        "created_runtime": platform.python_version(),
        "fit_source": str(input_dir / fit_split),
        "calibration_source": str(input_dir / calibration_split),
        "calibration_split_semantics": (
            "The directory's 'test' split is a 600-identity holdout within the "
            "SurvFace training calibration source; it is not an official benchmark test set."
        ),
        "fit_identity_count": len(fit_ids),
        "calibration_identity_count": len(calibration_ids),
        "fit_calibration_identity_overlap": 0,
        "adapter_model": str(model_path),
        "adapter_model_sha256": _sha256(model_path),
        "feature_names": adapter.preprocessor.feature_names,
        "alpha_targets": sorted(set(float(value) for value in alphas), reverse=True),
        "threshold_rule": "maximize calibration TAR subject to calibration FMR <= alpha; conservative highest-threshold tie rule",
        "calibration_TAR_warning": (
            "Threshold and TAR are computed on the same calibration holdout. These TAR values are descriptive and are not independent validation estimates."
        ),
        "benchmark_test_data_read": False,
        "input_hashes": {str(path): _sha256(path) for path in inputs},
        "outputs": [csv_path.name, "development_threshold_sweep_manifest.json"],
    }
    (out_dir / "development_threshold_sweep_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fit-split", default="dev")
    parser.add_argument("--calibration-split", default="test")
    parser.add_argument(
        "--alphas",
        default=",".join(str(value) for value in DEFAULT_ALPHAS),
        help="comma-separated development FMR targets, such as 0.01,0.005,0.0025",
    )
    args = parser.parse_args()
    alpha_values = [float(value.strip()) for value in args.alphas.split(",") if value.strip()]
    manifest = run(
        input_dir=args.input_dir,
        model_path=args.model,
        out_dir=args.out_dir,
        fit_split=args.fit_split,
        calibration_split=args.calibration_split,
        alphas=alpha_values,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
