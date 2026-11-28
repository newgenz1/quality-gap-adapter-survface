"""Phase 2 - pair protocol.

Pairs are generated **after** the identity split and **before** any image is
processed. Development and test pairs are generated independently, with the
same policy, from disjoint identity sets, so a cross-split pair is structurally
impossible.

Rules
-----
genuine  : two *different* images of the *same* identity
impostor : images from *different* identities
* no duplicate pairs, and no reversed duplicates -- ``(a, b)`` and ``(b, a)``
  collapse to one key
* orientation (which image is reference and which is probe) is decided
  deterministically from the configured seed and recorded
* a configurable cap per identity (genuine) and per identity-pair (impostor)
  stops one identity dominating the experiment
* ``pair_id`` is stable across degradation conditions

FMR feasibility
---------------
Estimating FMR at ``alpha`` needs enough impostor trials for ``alpha`` to be
resolvable: the smallest non-zero observable FMR is ``1 / n_impostor``.
:func:`assess_alpha_feasibility` reports which targets a given trial count can
support and never silently claims an unsupported one.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

from research.split import ImageRef

CODE_VERSION = "protocol.py/1.0.0"

# Recommended minimum impostor trials per split for a target FMR.
# 1/alpha resolves a single false match; 10/alpha gives a usable estimate.
ALPHA_MIN_IMPOSTOR = {0.01: 1_000, 0.001: 10_000}

__all__ = [
    "Pair", "ProtocolError", "generate_pairs", "assess_alpha_feasibility",
    "save_pairs", "PAIR_FIELDS",
]

PAIR_FIELDS = [
    "pair_id", "split", "reference_path", "probe_path",
    "reference_identity", "probe_identity", "label", "pair_type",
    "orientation_seed", "reference_sha256", "probe_sha256",
]


class ProtocolError(RuntimeError):
    """Raised on capacity shortfall or a protocol violation."""


@dataclass(frozen=True)
class Pair:
    pair_id: str
    split: str
    reference_path: str
    probe_path: str
    reference_identity: str
    probe_identity: str
    label: int              # 1 genuine, 0 impostor
    pair_type: str          # "genuine" | "impostor"
    orientation_seed: int
    reference_sha256: str
    probe_sha256: str


def _key(a: str, b: str) -> tuple[str, str]:
    """Order-independent key so reversed duplicates collapse."""
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _orient(x: ImageRef, y: ImageRef, seed: int) -> tuple[ImageRef, ImageRef]:
    """Deterministically choose which image is the reference.

    Derived from the seed and the (order-independent) pair key, so the same
    seed always yields the same orientation regardless of iteration order.
    """
    a, b = (x, y) if x.path <= y.path else (y, x)
    h = hashlib.sha256(f"{seed}|{a.path}|{b.path}".encode()).digest()
    return (a, b) if h[0] & 1 else (b, a)


def assess_alpha_feasibility(n_impostor: int) -> dict[str, Any]:
    """Which FMR targets this many impostor trials can support."""
    out: dict[str, Any] = {
        "impostor_trials": n_impostor,
        "smallest_non_zero_observable_FMR": (1.0 / n_impostor) if n_impostor else None,
        "targets": {},
    }
    for a, need in sorted(ALPHA_MIN_IMPOSTOR.items(), reverse=True):
        ok = n_impostor >= need
        out["targets"][str(a)] = {
            "recommended_min_impostor_trials": need,
            "available": ok,
            "reason": "" if ok else (
                f"only {n_impostor} impostor trials; {need} recommended so that "
                f"alpha={a} is estimable rather than resolved by a handful of trials"
            ),
        }
    return out


# --------------------------------------------------------------------------- #
def generate_pairs(images_by_identity: dict[str, list[ImageRef]], split: str, *,
                   n_genuine: int, n_impostor: int, seed: int,
                   max_genuine_per_identity: int = 4,
                   max_impostor_per_identity_pair: int = 1,
                   allow_shortfall: bool = False) -> list[Pair]:
    """Build exactly the requested pairs for one split when capacity allows.

    Raises :class:`ProtocolError` on shortfall unless *allow_shortfall*.
    """
    rng = random.Random(seed)
    idents = sorted(images_by_identity)
    if len(idents) < 2:
        raise ProtocolError(f"split {split!r} has {len(idents)} identities; need >= 2")

    seen: set[tuple[str, str]] = set()
    pairs: list[Pair] = []

    # ---- genuine ----
    pool: list[tuple[str, ImageRef, ImageRef]] = []
    for ident in idents:
        imgs = sorted(images_by_identity[ident], key=lambda r: r.path)
        if len(imgs) < 2:
            continue
        combos = list(combinations(imgs, 2))
        rng.shuffle(combos)
        for a, b in combos[:max_genuine_per_identity]:
            pool.append((ident, a, b))
    rng.shuffle(pool)
    for ident, a, b in pool:
        if len(pairs) >= n_genuine:
            break
        k = _key(a.path, b.path)
        if k in seen:
            continue
        seen.add(k)
        ref, prb = _orient(a, b, seed)
        pairs.append(Pair(f"{split}_G{len(pairs):06d}", split, ref.path, prb.path,
                          ref.identity, prb.identity, 1, "genuine", seed,
                          ref.sha256, prb.sha256))
    n_gen = len(pairs)

    # ---- impostor: deterministic round-robin over shuffled identity pairs ----
    queues: dict[tuple[str, str], list[tuple[ImageRef, ImageRef]]] = {}
    for ia, ib in combinations(idents, 2):
        combos = [(a, b) for a in images_by_identity[ia] for b in images_by_identity[ib]]
        rng.shuffle(combos)
        queues[(ia, ib)] = combos[:max_impostor_per_identity_pair]
    order = list(queues)
    rng.shuffle(order)

    while len(pairs) - n_gen < n_impostor:
        progressed = False
        for ip in order:
            if len(pairs) - n_gen >= n_impostor:
                break
            q = queues[ip]
            while q:
                a, b = q.pop()
                k = _key(a.path, b.path)
                if k in seen:
                    continue
                seen.add(k)
                ref, prb = _orient(a, b, seed)
                pairs.append(Pair(f"{split}_I{len(pairs) - n_gen:06d}", split,
                                  ref.path, prb.path, ref.identity, prb.identity,
                                  0, "impostor", seed, ref.sha256, prb.sha256))
                progressed = True
                break
        if not progressed:
            break

    got_g, got_i = n_gen, len(pairs) - n_gen
    if (got_g < n_genuine or got_i < n_impostor) and not allow_shortfall:
        raise ProtocolError(
            f"[{split}] pair shortfall - genuine {got_g}/{n_genuine}, "
            f"impostor {got_i}/{n_impostor}. Raise the caps "
            f"(max_genuine_per_identity={max_genuine_per_identity}, "
            f"max_impostor_per_identity_pair={max_impostor_per_identity_pair}), "
            "lower the requested counts, or pass allow_shortfall explicitly."
        )
    return pairs


# --------------------------------------------------------------------------- #
def validate_pairs(pairs: Sequence[Pair], allowed_identities: set[str],
                   split: str) -> dict[str, Any]:
    """Structural checks that must hold before any inference."""
    problems: list[str] = []
    keys = [_key(p.reference_path, p.probe_path) for p in pairs]
    if len(keys) != len(set(keys)):
        problems.append("duplicate or reversed-duplicate pairs present")
    for p in pairs:
        if p.split != split:
            problems.append(f"{p.pair_id}: split mismatch")
        if p.reference_path == p.probe_path:
            problems.append(f"{p.pair_id}: reference and probe are the same image")
        if p.label == 1 and p.reference_identity != p.probe_identity:
            problems.append(f"{p.pair_id}: genuine label with different identities")
        if p.label == 0 and p.reference_identity == p.probe_identity:
            problems.append(f"{p.pair_id}: impostor label with the same identity")
        if p.reference_identity not in allowed_identities or \
                p.probe_identity not in allowed_identities:
            problems.append(f"{p.pair_id}: CROSS-SPLIT identity")
    if problems:
        raise ProtocolError(f"[{split}] pair validation failed: " +
                            "; ".join(problems[:10]))
    return {"split": split, "pairs": len(pairs),
            "genuine": sum(p.label for p in pairs),
            "impostor": sum(1 for p in pairs if p.label == 0),
            "unique_keys": len(set(keys)), "validated": True}


def save_pairs(dev_pairs: Sequence[Pair], test_pairs: Sequence[Pair],
               out_dir: Path, *, seed: int, caps: dict[str, int],
               requested: dict[str, int],
               dev_identities: set[str], test_identities: set[str]) -> dict[str, Any]:
    """Write both pair lists and the protocol manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ps in (("dev", dev_pairs), ("test", test_pairs)):
        with (out_dir / f"{name}_pairs.csv").open("w", newline="",
                                                  encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=PAIR_FIELDS)
            w.writeheader()
            w.writerows(asdict(p) for p in ps)

    dev_report = validate_pairs(dev_pairs, dev_identities, "dev")
    test_report = validate_pairs(test_pairs, test_identities, "test")

    # cross-split proof: no pair_id and no image path is shared
    shared_paths = ({p.reference_path for p in dev_pairs} |
                    {p.probe_path for p in dev_pairs}) & \
                   ({p.reference_path for p in test_pairs} |
                    {p.probe_path for p in test_pairs})
    if shared_paths:
        raise ProtocolError(
            f"LEAKAGE: {len(shared_paths)} image paths appear in both splits")

    manifest = {
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pair_generation_seed": seed,
        "orientation_rule": ("sha256(seed | sorted(paths)) parity; deterministic "
                             "and independent of iteration order"),
        "caps": caps,
        "requested": requested,
        "dev": dev_report,
        "test": test_report,
        "alpha_feasibility": {
            "dev": assess_alpha_feasibility(dev_report["impostor"]),
            "test": assess_alpha_feasibility(test_report["impostor"]),
        },
        "cross_split_check": {"shared_image_paths": 0, "status": "PASS"},
        "note": ("Generated after the identity split and before any image was "
                 "processed. dev and test drawn from disjoint identity sets."),
        "outputs": ["dev_pairs.csv", "test_pairs.csv", "pair_protocol_manifest.json"],
    }
    (out_dir / "pair_protocol_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
