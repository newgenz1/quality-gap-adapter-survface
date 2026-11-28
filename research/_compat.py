"""Import-time compatibility shims for the research package.

Problem
-------
``insightface/__init__.py`` does ``from . import app``, which imports
``app/mask_renderer.py``, which imports ``albumentations``. Older
``albumentations`` releases fail under NumPy >= 2 with::

    File albumentations/core/type_definitions.py, line 90
        BIG_INTEGER = MAX_VALUES_BY_DTYPE[np.uint32]
    KeyError: <class 'numpy.uint32'>

so **every** ``import insightface`` raises, including the detector import used
by the research pipeline.

Fix
---
``mask_renderer`` is never used by this package -- we only need the SCRFD
detector from ``insightface.model_zoo``. When ``albumentations`` is broken we
install a minimal stub in ``sys.modules`` *before* importing insightface, so the
unused dependency cannot break the import chain.

The stub is installed **only** when the real package genuinely fails to import,
and the outcome is recorded in :data:`COMPAT_REPORT` so every run manifest can
state exactly what happened.
"""

from __future__ import annotations

import sys
import types
from typing import Any

__all__ = ["COMPAT_REPORT", "ensure_insightface_importable", "import_face_analysis"]

COMPAT_REPORT: dict[str, Any] = {
    "insightface_import": "not-attempted",
    "albumentations_status": "not-checked",
    "shim_applied": False,
    "notes": "",
}

_STUB_SUBMODULES = (
    "albumentations.augmentations",
    "albumentations.core",
    "albumentations.core.transforms_interface",
    "albumentations.pytorch",
)


def _install_albumentations_stub(reason: str) -> None:
    """Insert a minimal placeholder so ``import albumentations`` succeeds."""
    stub = types.ModuleType("albumentations")
    stub.__doc__ = (
        "Stub installed by research/_compat.py. The real albumentations package "
        f"failed to import ({reason}). It is only used by insightface's unused "
        "mask_renderer, so a stub is safe for this package."
    )
    stub.__version__ = "0.0.0-stub"
    stub.RESEARCH_STUB = True

    class _Missing:
        """Any attribute access raises, so accidental use is loud, not silent."""

        def __init__(self, *a: Any, **k: Any) -> None:
            raise RuntimeError(
                "albumentations is stubbed out by research/_compat.py and is not "
                "usable. Install a NumPy 2 compatible albumentations if you need it."
            )

    stub.Compose = _Missing
    stub.BasicTransform = _Missing
    stub.ImageOnlyTransform = _Missing
    stub.DualTransform = _Missing

    def __getattr__(name: str) -> Any:  # noqa: N807
        return _Missing

    stub.__getattr__ = __getattr__  # type: ignore[attr-defined]

    sys.modules["albumentations"] = stub
    for name in _STUB_SUBMODULES:
        sub = types.ModuleType(name)
        sub.__getattr__ = __getattr__  # type: ignore[attr-defined]
        sys.modules[name] = sub


def ensure_insightface_importable() -> dict[str, Any]:
    """Make ``import insightface`` work, stubbing albumentations only if needed."""
    if COMPAT_REPORT["insightface_import"] in {"ok", "ok-with-shim"}:
        return COMPAT_REPORT

    # 1. Is albumentations importable on its own?
    try:
        import albumentations  # noqa: F401

        COMPAT_REPORT["albumentations_status"] = "importable"
    except Exception as exc:  # noqa: BLE001
        COMPAT_REPORT["albumentations_status"] = f"broken: {type(exc).__name__}: {exc}"
        _install_albumentations_stub(f"{type(exc).__name__}: {exc}")
        COMPAT_REPORT["shim_applied"] = True
        COMPAT_REPORT["notes"] = (
            "albumentations stubbed; insightface mask_renderer is unused by research/"
        )

    # 2. Now try insightface.
    try:
        import insightface  # noqa: F401

        COMPAT_REPORT["insightface_import"] = (
            "ok-with-shim" if COMPAT_REPORT["shim_applied"] else "ok"
        )
        COMPAT_REPORT["insightface_version"] = getattr(insightface, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        # Second chance: the failure may be albumentations even though step 1 passed
        # (import order effects). Stub and retry once.
        if not COMPAT_REPORT["shim_applied"]:
            _install_albumentations_stub(f"{type(exc).__name__}: {exc}")
            COMPAT_REPORT["shim_applied"] = True
            for mod in [m for m in sys.modules if m.startswith("insightface")]:
                del sys.modules[mod]
            try:
                import insightface  # noqa: F401

                COMPAT_REPORT["insightface_import"] = "ok-with-shim"
                COMPAT_REPORT["insightface_version"] = getattr(
                    insightface, "__version__", "unknown"
                )
                return COMPAT_REPORT
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
        COMPAT_REPORT["insightface_import"] = f"FAILED: {type(exc).__name__}: {exc}"
        raise RuntimeError(
            f"insightface could not be imported: {type(exc).__name__}: {exc}. "
            "Detection is required for feature extraction."
        ) from exc

    return COMPAT_REPORT


def import_face_analysis():
    """Return ``insightface.app.FaceAnalysis`` with the shim applied if required."""
    ensure_insightface_importable()
    from insightface.app import FaceAnalysis

    return FaceAnalysis
