"""Shared OpenFWI/OOD evaluation entry points.

The plotting implementation lives with the OpenFWI figures so all spatial
comparison figures use exactly the same color scale and axis styling.
"""

from __future__ import annotations

from pathlib import Path
import sys


OPENFWI_PLOT_DIR = Path(__file__).resolve().parent / "02_openfwi"
if str(OPENFWI_PLOT_DIR) not in sys.path:
    sys.path.insert(0, str(OPENFWI_PLOT_DIR))

from generalization_common import evaluate_velocity, resize_velocity  # noqa: E402


__all__ = ["evaluate_velocity", "resize_velocity"]
