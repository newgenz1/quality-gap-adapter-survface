"""Controlled image degradation — low-resolution only.

Scope (deliberately narrow)
---------------------------
Exactly two conditions are supported: ``clean`` and ``low_resolution``.
Blur, noise, JPEG and brightness are **not** implemented yet, by decision.

Distinction that matters for the thesis
--------------------------------------
This module implements **deliberate experimental degradation**, which is an
independent variable. It must not be confused with:

* *normal preprocessing* — e.g. ``app/utils/face_detector.py:216-224`` resizes to
  640 px so detection runs faster, and ``_preprocess_arcface`` scales to
  112x112. Those are pipeline mechanics, not experimental conditions.
* *training-time augmentation* — not present anywhere in this repository.

Method
------
Down-up sampling: the probe is resized down to ``size x size`` and back up to
its original dimensions. This removes high-frequency detail while keeping the
image geometry, so the detector still sees a face at the original scale.

Degradation is applied to the **probe only**, **before face detection**, so the
whole chain (detection, landmarks, alignment, embedding) sees the degraded
image exactly as a real deployment would.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

__all__ = [
    "CLEAN",
    "LOW_RESOLUTION",
    "CONDITIONS",
    "INTERPOLATIONS",
    "DegradationSpec",
    "apply_degradation",
]

CLEAN = "clean"
LOW_RESOLUTION = "low_resolution"
CONDITIONS = (CLEAN, LOW_RESOLUTION)

# Name -> OpenCV flag. Resolved lazily so importing this module never requires cv2.
INTERPOLATIONS: dict[str, str] = {
    "nearest": "INTER_NEAREST",
    "linear": "INTER_LINEAR",
    "area": "INTER_AREA",
    "cubic": "INTER_CUBIC",
    "lanczos4": "INTER_LANCZOS4",
}


def _cv2_flag(name: str) -> int:
    import cv2

    key = name.lower()
    if key not in INTERPOLATIONS:
        raise ValueError(
            f"Unknown interpolation {name!r}. Choose from {sorted(INTERPOLATIONS)}."
        )
    return getattr(cv2, INTERPOLATIONS[key])


@dataclass(frozen=True)
class DegradationSpec:
    """A fully specified, reproducible degradation condition.

    Attributes
    ----------
    condition:
        ``"clean"`` or ``"low_resolution"``.
    size:
        Intermediate square side length in pixels for ``low_resolution``.
        Ignored when ``condition == "clean"``.
    down_interpolation:
        Interpolation used for the downsampling step. ``"area"`` is the standard
        choice for downscaling because it averages over the source region.
    up_interpolation:
        Interpolation used to restore the original size.
    """

    condition: str = CLEAN
    size: int | None = None
    down_interpolation: str = "area"
    up_interpolation: str = "linear"

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}; got {self.condition!r}")
        if self.condition == LOW_RESOLUTION:
            if self.size is None or self.size < 2:
                raise ValueError("low_resolution requires size >= 2")
            _ = INTERPOLATIONS[self.down_interpolation.lower()]
            _ = INTERPOLATIONS[self.up_interpolation.lower()]

    @property
    def label(self) -> str:
        """Short, filesystem- and CSV-safe identifier for this condition."""
        if self.condition == CLEAN:
            return CLEAN
        return f"{LOW_RESOLUTION}_{self.size}px_{self.down_interpolation}-{self.up_interpolation}"

    def as_row(self) -> dict[str, Any]:
        """Flat dict for embedding into every output CSV row."""
        return {
            "degradation_condition": self.condition,
            "degradation_label": self.label,
            "degradation_size_px": "" if self.size is None else self.size,
            "degradation_down_interp": "" if self.condition == CLEAN else self.down_interpolation,
            "degradation_up_interp": "" if self.condition == CLEAN else self.up_interpolation,
        }

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label"] = self.label
        return d


def apply_degradation(image: np.ndarray, spec: DegradationSpec) -> np.ndarray:
    """Return a degraded copy of *image* according to *spec*.

    Parameters
    ----------
    image:
        ``(H, W, 3)`` BGR image (OpenCV convention).
    spec:
        The condition to apply.

    Returns
    -------
    np.ndarray
        Same shape and dtype as *image*. For ``clean`` this is a copy, so callers
        can never accidentally mutate the source.

    Notes
    -----
    This operation is fully deterministic; no random seed is involved. If a
    stochastic degradation (noise) is added later, it must take an explicit seed.
    """
    import cv2

    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected (H,W,3) BGR image; got {None if image is None else image.shape}")

    if spec.condition == CLEAN:
        return image.copy()

    h, w = image.shape[:2]
    assert spec.size is not None  # guaranteed by __post_init__
    small = cv2.resize(image, (spec.size, spec.size), interpolation=_cv2_flag(spec.down_interpolation))
    restored = cv2.resize(small, (w, h), interpolation=_cv2_flag(spec.up_interpolation))
    return restored


def parse_conditions(
    size: int, down_interp: str, up_interp: str, include_clean: bool = True
) -> list[DegradationSpec]:
    """Build the condition list used by the pilot: clean + one low-resolution level."""
    specs: list[DegradationSpec] = []
    if include_clean:
        specs.append(DegradationSpec(condition=CLEAN))
    specs.append(
        DegradationSpec(
            condition=LOW_RESOLUTION,
            size=size,
            down_interpolation=down_interp,
            up_interpolation=up_interp,
        )
    )
    return specs
