"""ArcFace 5-point face alignment — NumPy only.

Mirrors production ``app/utils/face_detector.py::align_arcface`` (lines 156-165),
which uses ``skimage.transform.SimilarityTransform`` + ``cv2.warpAffine``.

This module reimplements the same similarity transform with the Umeyama
algorithm so that ``research/`` has **no scikit-image dependency** and no
dependency on the production import chain (which pulls in cupy, tensorrt,
pycuda and tensorflow).

Equivalence with the production implementation is asserted by
``research/tests/test_align.py`` whenever scikit-image is installed.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ARC_FACE_DST", "umeyama_similarity", "estimate_align_matrix", "align_face"]

# Canonical ArcFace 112x112 destination landmarks.
# Copied verbatim from app/utils/face_detector.py lines 22-28.
ARC_FACE_DST = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.6963],  # right eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.3655],  # right mouth corner
    ],
    dtype=np.float32,
)

_IMAGE_SIZE = 112


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (scale + rotation + translation).

    Implements Umeyama (1991) for the 2-D case, which is what
    ``skimage.transform.SimilarityTransform.estimate`` computes.

    Parameters
    ----------
    src, dst:
        ``(N, 2)`` float arrays of corresponding points, ``N >= 2``.

    Returns
    -------
    np.ndarray
        ``(2, 3)`` affine matrix ``M`` such that ``dst ~= M @ [src, 1]``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(f"src/dst must both be (N,2); got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 2:
        raise ValueError("at least 2 point correspondences are required")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    cov = dst_demean.T @ src_demean / n
    u, s, vt = np.linalg.svd(cov)

    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[-1] = -1.0

    rank = np.linalg.matrix_rank(cov)
    if rank == 0:
        raise ValueError("degenerate point configuration: covariance has rank 0")
    if rank == 1:
        # Rare colinear case; follow the standard special-case handling.
        if np.linalg.det(u) * np.linalg.det(vt) > 0:
            rot = u @ vt
        else:
            d_last = d[-1]
            d[-1] = -1.0
            rot = u @ np.diag(d) @ vt
            d[-1] = d_last
    else:
        rot = u @ np.diag(d) @ vt

    var_src = src_demean.var(axis=0).sum()
    if var_src <= 0:
        raise ValueError("degenerate point configuration: zero source variance")
    scale = float((s * d).sum() / var_src)

    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * rot
    m[:, 2] = dst_mean - scale * rot @ src_mean
    return m


def estimate_align_matrix(kps: np.ndarray, dst: np.ndarray | None = None) -> np.ndarray:
    """Estimate the 2x3 warp matrix mapping *kps* onto the ArcFace template."""
    kps = np.asarray(kps, dtype=np.float64)
    if kps.shape != (5, 2):
        raise ValueError(f"expected 5 landmarks of shape (5,2); got {kps.shape}")
    return umeyama_similarity(kps, ARC_FACE_DST if dst is None else np.asarray(dst))


def align_face(image: np.ndarray, kps: np.ndarray, image_size: int = _IMAGE_SIZE) -> np.ndarray:
    """Warp *image* so that *kps* land on the ArcFace template.

    Parameters
    ----------
    image:
        Full frame, ``(H, W, 3)``, BGR (OpenCV convention).
    kps:
        ``(5, 2)`` landmarks in **full-frame pixel coordinates**, as
        ``float``. Do not pass integer-rounded landmarks: production rounds
        them at ``app/utils/face_detector.py:348`` *after* alignment, but
        rounding *before* alignment loses sub-pixel accuracy.
    image_size:
        Output side length. ``ARC_FACE_DST`` is defined for 112.

    Returns
    -------
    np.ndarray
        ``(image_size, image_size, 3)`` aligned crop, same dtype as *image*.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("opencv-python is required for align_face") from exc

    if image_size != _IMAGE_SIZE:
        scale = image_size / _IMAGE_SIZE
        dst = ARC_FACE_DST * scale
    else:
        dst = ARC_FACE_DST

    m = estimate_align_matrix(kps, dst)
    return cv2.warpAffine(
        image,
        m.astype(np.float32),
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )
