"""
globato.elevation.fusion.validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schema, spatial compatibility and optional numerical checks.
"""

from __future__ import annotations

import numpy as np
from .grid import FusionGrid
from .schema import FUSION_BANDS, FUSION_STATE_DATATYPE, FUSION_STATE_VERSION


def fusion_state_schema_errors(src):
    tags = src.tags()
    problems = []
    if tags.get("GLOBATO_DATATYPE") != FUSION_STATE_DATATYPE:
        problems.append("not a FusionState (GLOBATO_DATATYPE)")

    if tags.get("GLOBATO_FUSION_VERSION") != str(FUSION_STATE_VERSION):
        problems.append("FusionState version mismatch")

    if src.count != len(FUSION_BANDS):
        problems.append("band count mismatch")

    if tuple(src.descriptions) != FUSION_BANDS:
        problems.append("band schema mismatch")

    if any(dtype != "float64" for dtype in src.dtypes):
        problems.append("dtype mismatch (expected float64)")

    if src.nodata is not None:
        problems.append("FusionState must not declare nodata")

    return problems


def fusion_grid_errors(src, grid):
    return grid.compatibility_errors(FusionGrid.from_dataset(src))


def validate_fusion_state(src, *, grid=None):
    errors = fusion_state_schema_errors(src)
    actual = FusionGrid.from_dataset(src)
    if grid is not None:
        errors.extend(grid.compatibility_errors(actual))

    if errors:
        raise ValueError("Invalid FusionState: " + "; ".join(errors))


def numerical_errors(state):
    """Basic v1 invariants; negative weights remain permitted by legacy math."""
    errors = []
    count = state["count"]
    if not np.all(np.isfinite(state.data)):
        errors.append("nonfinite statistics")

    if np.any((count < 0) | (count != np.floor(count))):
        errors.append("negative or nonintegral count")

    if np.any(state.data[:, count == 0] != 0):
        errors.append("nonzero statistics in empty cells")

    if np.any(state["weighted_uncertainty_sq"] < 0):
        errors.append("negative uncertainty numerator")

    return errors
