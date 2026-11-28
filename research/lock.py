"""Phase 10 - experiment locking.

The lock is created **after** every calibration artefact exists and **before**
the test score file is opened. It records a SHA-256 for each input that a test
evaluation depends on. ``verify_lock`` is called at the top of test evaluation:
if any locked file changed, evaluation stops.

This is what makes "do not retune on test data" mechanically enforceable rather
than a promise. Changing a threshold after seeing a test result requires
creating a **new experiment id**, which leaves an audit trail.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

CODE_VERSION = "lock.py/1.0.0"
LOCK_NAME = "experiment_lock.json"

# Files whose content must not change between locking and test evaluation.
LOCKED_FILES = (
    "dev_identities.csv",
    "test_identities.csv",
    "dev_pairs.csv",
    "test_pairs.csv",
    "dev_scores.csv",
    "test_scores.csv",
    "global_thresholds.json",
    "quality_bin_definition.json",
    "quality_conditioned_thresholds.json",
    "oracle_thresholds.json",
)

__all__ = ["LockError", "create_lock", "verify_lock", "LOCK_NAME", "LOCKED_FILES"]


class LockError(RuntimeError):
    """Raised when the lock is missing, incomplete, or violated."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git(cmd: list[str], cwd: Path) -> str:
    try:
        r = subprocess.run(["git", *cmd], cwd=cwd, capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() or "UNVERIFIED"
    except Exception:  # noqa: BLE001
        return "UNVERIFIED"


def create_lock(out_dir: Path, *, experiment_id: str, repo_root: Path,
                model_path: Path, detector_path: Path, dataset_archive: Path,
                config: dict[str, Any], overwrite: bool = False,
                extra_locked_files: Sequence[str] | None = None,
                artefact_overrides: dict[str, str] | None = None) -> dict[str, Any]:
    """Hash every calibration input and freeze them under *experiment_id*."""
    lock_path = out_dir / LOCK_NAME
    if lock_path.exists() and not overwrite:
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        raise LockError(
            f"Experiment {existing.get('experiment_id')!r} is already locked at "
            f"{lock_path}. Re-locking would erase the audit trail. Create a NEW "
            "experiment id (--experiment-id) or pass --overwrite-lock deliberately."
        )

    locked_names = tuple(LOCKED_FILES) + tuple(extra_locked_files or ())
    missing = [f for f in locked_names if not (out_dir / f).is_file()]
    if missing:
        raise LockError(
            "Cannot lock: these calibration artefacts do not exist yet -> "
            f"{missing}. Run the calibration stages first."
        )

    files = {f: sha256_file(out_dir / f) for f in locked_names}
    artefacts = {
        "model": sha256_file(model_path) if model_path.is_file() else "UNVERIFIED",
        "detector": sha256_file(detector_path) if detector_path.is_file() else "UNVERIFIED",
        "dataset_archive": sha256_file(dataset_archive) if dataset_archive.is_file()
        else "UNVERIFIED",
    }
    if artefact_overrides:
        artefacts.update(artefact_overrides)
    cfg_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    lock = {
        "code_version": CODE_VERSION,
        "experiment_id": experiment_id,
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "locked_files": files,
        "artefacts": artefacts,
        "configuration": config,
        "configuration_sha256": cfg_hash,
        "git_commit": _git(["rev-parse", "HEAD"], repo_root),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "note": ("Created after all calibration artefacts existed and before the "
                 "test score file was opened for evaluation. Test evaluation "
                 "verifies this lock and refuses to run if anything changed."),
    }
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock


def verify_lock(out_dir: Path, *, allow_experiment_id: str | None = None
                ) -> dict[str, Any]:
    """Re-hash every locked file and stop on the first mismatch."""
    lock_path = out_dir / LOCK_NAME
    if not lock_path.is_file():
        raise LockError(
            f"No {LOCK_NAME} in {out_dir}. Test evaluation requires a lock so that "
            "thresholds provably predate the test data. Run the lock stage first."
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    if allow_experiment_id and lock.get("experiment_id") != allow_experiment_id:
        raise LockError(
            f"Lock is for experiment {lock.get('experiment_id')!r} but "
            f"{allow_experiment_id!r} was requested."
        )

    changed, missing = [], []
    for name, expected in lock["locked_files"].items():
        p = out_dir / name
        if not p.is_file():
            missing.append(name)
            continue
        actual = sha256_file(p)
        if actual != expected:
            changed.append({"file": name, "locked_sha256": expected,
                            "current_sha256": actual})

    if missing or changed:
        raise LockError(
            "EXPERIMENT LOCK VIOLATED - test evaluation refused.\n"
            f"  missing files : {missing}\n"
            f"  changed files : {[c['file'] for c in changed]}\n"
            "A locked calibration artefact changed after the lock was taken. "
            "This is exactly the situation the lock exists to prevent. If the "
            "change is intentional, create a NEW experiment id and re-lock; do "
            "not silently overwrite, because the previous test result would no "
            "longer correspond to these thresholds."
        )

    return {"experiment_id": lock["experiment_id"], "verified": True,
            "files_verified": len(lock["locked_files"]),
            "locked_utc": lock["locked_utc"],
            "configuration_sha256": lock["configuration_sha256"],
            "artefacts": lock["artefacts"]}
