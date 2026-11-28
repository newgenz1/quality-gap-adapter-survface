"""Research package — isolated from the production real-time system.

This package must NOT import from ``app/`` at module scope. ``app`` transitively
requires cupy, tensorrt, pycuda and tensorflow, which would make research code
unrunnable on machines without the full production stack.

The dependency direction is one-way and shallow:
``app.utils.face_detector`` imports ``research.detector_config`` (a pure,
dependency-free validation module) and nothing else.
"""

__all__ = ["align", "detector_config", "embedder", "provenance"]
