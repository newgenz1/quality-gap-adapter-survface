"""Run every reporting stage over every benchmark directory, in order.

Why a runner
------------
The reporting stages are cheap, read-only and independent of the model, but
there are six benchmark directories and each carries its **own** experiment id.
Typing them by hand is how a wrong ``--experiment-id`` ends up silently pointed
at the wrong lock, so this script reads each id out of that directory's
``experiment_lock.json`` instead of accepting one from the command line.

Nothing here calibrates, evaluates, or writes into a locked artefact. Every
stage it runs is additive: if you delete every file this script produces and
run it again, you get the same files back.

Order
-----
1. ``discriminability`` per directory - AUC/EER/d' and the matched-FMR table
2. ``quality_transfer``               - do the frozen quality bins transfer?
3. ``figure_score_distributions``     - distributions and DET, one page
4. ``cross_calibration``              - the fitted-on x measured-on matrix

Usage::

    python -m research.run_reports
    python -m research.run_reports --alpha 0.01 --skip-matched-fmr
    python -m research.run_reports --only main_experiment,survface_experiment
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.cross_calibration import LAYOUT  # noqa: E402
from research.lock import LOCK_NAME  # noqa: E402

OUTPUTS = REPO_ROOT / "research" / "outputs"

# Same directories the cross-calibration matrix declares, in the same order, so
# the two cannot drift apart.
EXPERIMENT_DIRS: tuple[str, ...] = tuple(dict.fromkeys(c.directory for c in LAYOUT))


class RunnerError(RuntimeError):
    pass


def resolve_experiment_id(directory: Path) -> str:
    """Read the experiment id this directory was actually locked under."""
    lock = directory / LOCK_NAME
    if not lock.is_file():
        raise RunnerError(
            f"{lock} not found - {directory.name} has no experiment lock, so "
            "the reporting stages have nothing to verify against. Run `lock` "
            "and `evaluate-test` for it first."
        )
    try:
        experiment_id = json.loads(lock.read_text(encoding="utf-8"))["experiment_id"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise RunnerError(f"{lock} is unreadable or has no experiment_id: {exc}")
    return str(experiment_id)


def _run(args: list[str], *, label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    result = subprocess.run([sys.executable, *args], cwd=REPO_ROOT)
    if result.returncode != 0:
        raise RunnerError(f"{label} failed with exit code {result.returncode}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS)
    ap.add_argument("--alpha", default="0.01",
                    help="FMR target passed to the discriminability stage")
    ap.add_argument("--skip-matched-fmr", action="store_true",
                    help="omit the diagnostic matched-FMR table everywhere")
    ap.add_argument("--only", default="",
                    help="comma-separated subset of experiment directories")
    ap.add_argument("--keep-going", action="store_true",
                    help="report a failing directory and carry on to the rest "
                         "instead of stopping at the first one")
    args = ap.parse_args(argv)

    wanted = [d.strip() for d in args.only.split(",") if d.strip()] or \
        list(EXPERIMENT_DIRS)
    unknown = [d for d in wanted if d not in EXPERIMENT_DIRS]
    if unknown:
        raise SystemExit(f"unknown directory/ies {unknown}; "
                         f"known: {list(EXPERIMENT_DIRS)}")

    failures: list[str] = []
    for name in wanted:
        directory = args.outputs / name
        try:
            experiment_id = resolve_experiment_id(directory)
            cmd = ["-m", "research.experiment",
                   "--out-dir", str(directory),
                   "--alpha", args.alpha,
                   "--experiment-id", experiment_id]
            if args.skip_matched_fmr:
                cmd.append("--skip-matched-fmr")
            cmd.append("discriminability")
            _run(cmd, label=f"discriminability · {name} (lock: {experiment_id})")
        except RunnerError as exc:
            if not args.keep_going:
                raise SystemExit(f"\n{exc}")
            print(f"SKIPPED {name}: {exc}", file=sys.stderr, flush=True)
            failures.append(name)

    for module, label in (("research.quality_transfer", "quality bin transfer"),
                          ("research.figure_score_distributions", "score distributions figure"),
                          ("research.cross_calibration", "cross-calibration matrix")):
        try:
            _run(["-m", module], label=label)
        except RunnerError as exc:
            if not args.keep_going:
                raise SystemExit(f"\n{exc}")
            print(f"SKIPPED {label}: {exc}", file=sys.stderr, flush=True)
            failures.append(label)

    print("\n=== done ===")
    print(f"directories reported: {len(wanted) - len([f for f in failures if f in wanted])}"
          f"/{len(wanted)}")
    if failures:
        print(f"skipped: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
