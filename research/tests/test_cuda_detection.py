"""Regression tests for CUDA mode detection (bug B1).

Bug
---
On a machine with a working RTX 4050 the benchmark reported::

    getCudaEnabledDeviceCount()=1 ... available=False

because ``probe_environment`` wrapped every ``cv2.cuda.DeviceInfo`` accessor in
one ``try`` block. A single unavailable accessor discarded the whole device
record, ``is_compatible`` went missing, and ``detect_modes`` -- which required
``any(d["is_compatible"])`` -- concluded CUDA was unavailable.

Fix
---
1. Probe each accessor independently (``probe_cuda_device``).
2. Decide availability from a **functional** upload/resize/download round-trip
   (``cuda_functional_check``), not from metadata.

These tests run without a GPU by constructing environment dictionaries directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.benchmark import (  # noqa: E402
    MODE_1,
    MODE_2,
    MODE_3,
    detect_modes,
    probe_cuda_device,
)


def env(*, n_devices=1, devices=None, functional_ok=True, functional=None,
        providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
    return {
        "cv2_cuda_enabled_device_count": n_devices,
        "cv2_cuda_devices": devices if devices is not None else [{"index": 0}],
        "cv2_cuda_functional_check": functional if functional is not None else {
            "attempted": True, "ok": functional_ok, "stage": "complete", "error": ""},
        "cv2_build_cuda_lines": ["NVIDIA CUDA: YES (ver 12.9)"],
        "onnxruntime_available_providers": list(providers),
    }


def modes(e):
    return {m.name: m for m in detect_modes(e)}


# --------------------------------------------------------------------------- #
# the exact regression
# --------------------------------------------------------------------------- #
def test_B1_missing_is_compatible_no_longer_disables_cuda():
    """The reported bug: device record lacks is_compatible, GPU works anyway."""
    m = modes(env(devices=[{"index": 0, "name": "NVIDIA GeForce RTX 4050 Laptop GPU"}]))
    assert m[MODE_2].available is True
    assert m[MODE_3].available is True


def test_B1_accessor_error_no_longer_disables_cuda():
    """One broken accessor must not poison the whole record."""
    devices = [{"index": 0, "name": "RTX 4050",
                "majorVersion_error": "AttributeError: majorVersion"}]
    m = modes(env(devices=devices))
    assert m[MODE_2].available is True


def test_B1_is_compatible_false_is_overridden_by_working_functional_check():
    """Metadata is advisory; a successful round-trip wins."""
    m = modes(env(devices=[{"index": 0, "is_compatible": False}], functional_ok=True))
    assert m[MODE_2].available is True


# --------------------------------------------------------------------------- #
# genuine unavailability is still detected
# --------------------------------------------------------------------------- #
def test_no_cuda_device_at_all():
    m = modes(env(n_devices=0, devices=[], functional_ok=False,
                  functional={"attempted": True, "ok": False,
                              "stage": "GpuMat.upload", "error": "no CUDA support"},
                  providers=("CPUExecutionProvider",)))
    assert m[MODE_1].available is True
    assert m[MODE_2].available is False
    assert m[MODE_3].available is False
    assert "getCudaEnabledDeviceCount()=0" in m[MODE_2].unavailable_reason


def test_device_present_but_functional_check_fails():
    """Driver/runtime mismatch: device listed, round-trip fails -> unavailable."""
    f = {"attempted": True, "ok": False, "stage": "cuda.resize",
         "error": "cv2.error: no CUDA-capable device is detected"}
    m = modes(env(devices=[{"index": 0, "is_compatible": True}], functional=f))
    assert m[MODE_2].available is False
    r = m[MODE_2].unavailable_reason
    assert "functional check FAILED" in r
    assert "cuda.resize" in r          # names the failing stage
    assert "is_compatible=[True]" in r  # shows the contradicting metadata


def test_mode_3_needs_both_opencv_cuda_and_ort_cuda():
    m = modes(env(providers=("CPUExecutionProvider",)))
    assert m[MODE_2].available is True          # OpenCV CUDA only
    assert m[MODE_3].available is False
    assert "CUDAExecutionProvider not in" in m[MODE_3].unavailable_reason


def test_mode_1_is_always_available():
    for e in (env(), env(n_devices=0, functional_ok=False,
                         providers=("CPUExecutionProvider",))):
        assert modes(e)[MODE_1].available is True


def test_mode_providers_are_correct():
    m = modes(env())
    assert m[MODE_1].ort_providers == ["CPUExecutionProvider"]
    assert m[MODE_2].ort_providers == ["CPUExecutionProvider"]
    assert m[MODE_3].ort_providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert m[MODE_1].cuda_preprocessing is False
    assert m[MODE_2].cuda_preprocessing is True
    assert m[MODE_3].cuda_preprocessing is True


# --------------------------------------------------------------------------- #
# per-attribute probing
# --------------------------------------------------------------------------- #
def test_probe_cuda_device_never_raises_and_reports_per_attribute_errors():
    """Index far out of range: returns a record, never an exception."""
    rec = probe_cuda_device(9999)
    assert isinstance(rec, dict) and rec["index"] == 9999
    # either DeviceInfo itself failed, or individual accessors did - both recorded
    assert "device_info_error" in rec or any(k.endswith("_error") for k in rec)


def test_probe_cuda_device_tolerates_method_and_property_bindings():
    """Accessors bound as plain values must be read, not called."""
    import research.benchmark as bm

    class FakeDI:
        name = "FakeGPU"                    # property-style
        def isCompatible(self):             # method-style  # noqa: N802
            return True
        majorVersion = 8                    # property-style
        def minorVersion(self):             # noqa: N802
            return 9
        def totalMemory(self):              # noqa: N802
            return 6 * 1024**3
        multiProcessorCount = 20

    class FakeCuda:
        DeviceInfo = staticmethod(lambda i: FakeDI())

    class FakeCv2:
        cuda = FakeCuda()

    orig = sys.modules.get("cv2")
    sys.modules["cv2"] = FakeCv2()
    try:
        rec = bm.probe_cuda_device(0)
    finally:
        if orig is not None:
            sys.modules["cv2"] = orig
        else:
            del sys.modules["cv2"]

    assert rec["name"] == "FakeGPU"
    assert rec["is_compatible"] is True
    assert rec["compute_capability"] == "8.9"
    assert rec["multi_processor_count"] == 20
    assert not any(k.endswith("_error") for k in rec)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
