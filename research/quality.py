"""Observable operational image-quality indicators.

**These are NOT a FIQA score.** They are raw, individually-interpretable
measurements taken from the face region of the image *as actually presented to
the detector*. They are deliberately kept separate and un-combined:

* no weighted sum, no learned model, no single "quality" number
* no quality bins
* no threshold selection
* the degradation condition and its severity are **never** used as an input --
  every value here is computable at inference time without knowing whether or
  how the image was degraded

Metric definitions mirror the production checker
``app/utils/face_quality.py::FaceQualityChecker.evaluate`` where they overlap:

===============  ==========================================  =====================
indicator        definition                                  production parity
===============  ==========================================  =====================
face_width/height bbox extent in pixels, clamped to image     yes (lines 143-146)
face_area        width * height, in pixels                    derived
blur_score       variance of Laplacian on the grey face crop  yes (line 152)
brightness       mean of the grey face crop                   yes (lines 168-170)
contrast         standard deviation of the grey face crop     new (not in prod)
det_score        detector confidence for the selected face    yes (line 147)
===============  ==========================================  =====================

``research/`` never imports ``app.utils.face_quality`` because that module
constructs the production singleton, which pulls in cupy, tensorrt, pycuda and
tensorflow at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

__all__ = ["QualityIndicators", "QUALITY_COLUMNS", "measure_quality", "clamp_bbox"]

# Column stems, used to build both probe_* and reference_* CSV headers.
QUALITY_COLUMNS = (
    "face_width",
    "face_height",
    "face_area",
    "blur_score",
    "brightness",
    "contrast",
    "det_score",
)


@dataclass(frozen=True)
class QualityIndicators:
    """Raw observable indicators. Values are kept separate on purpose."""

    face_width: int
    face_height: int
    face_area: int
    blur_score: float
    brightness: float
    contrast: float
    det_score: float

    def as_row(self, prefix: str) -> dict[str, Any]:
        """Flatten to CSV columns, e.g. ``probe_blur_score``."""
        d = asdict(self)
        return {f"{prefix}_{k}": v for k, v in d.items()}

    @staticmethod
    def empty_row(prefix: str) -> dict[str, Any]:
        """Blank columns for rows where no measurement could be taken."""
        return {f"{prefix}_{k}": "" for k in QUALITY_COLUMNS}


def clamp_bbox(bbox, shape) -> tuple[int, int, int, int] | None:
    """Clamp an ``[x1,y1,x2,y2]`` bbox to image bounds. ``None`` if degenerate."""
    h, w = shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def measure_quality(
    image: np.ndarray, bbox, det_score: float
) -> tuple[QualityIndicators | None, str]:
    """Measure indicators on the face region of *image*.

    Parameters
    ----------
    image:
        The image **as presented to the detector**, i.e. already degraded when a
        degradation condition is active. Never the pre-degradation original.
    bbox:
        Detector bounding box for the selected face, in *image* coordinates.
    det_score:
        Detector confidence for the selected face.

    Returns
    -------
    (indicators, reason)
        ``indicators`` is ``None`` when the bbox is degenerate or the crop is
        empty; ``reason`` then explains why. On success ``reason`` is ``""``.
    """
    import cv2

    if image is None or image.ndim != 3:
        return None, "invalid image array"

    clamped = clamp_bbox(bbox, image.shape)
    if clamped is None:
        return None, "degenerate bbox after clamping to image bounds"
    x1, y1, x2, y2 = clamped

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None, "empty face crop"

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return (
        QualityIndicators(
            face_width=int(x2 - x1),
            face_height=int(y2 - y1),
            face_area=int((x2 - x1) * (y2 - y1)),
            blur_score=round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 6),
            brightness=round(float(np.mean(grey)), 6),
            contrast=round(float(np.std(grey)), 6),
            det_score=round(float(det_score), 6),
        ),
        "",
    )
