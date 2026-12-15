"""
globato.elevation.fusion.validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schema, spatial compatibility and optional numerical checks.
"""

from __future__ import annotations

import numpy as np
from .grid import FusionGrid
from .schema import (
    FUSION_STATE_BANDS,
    FUSION_STATE_DATATYPE,
    FUSION_STATE_VERSION,
    FINALIZED_FUSION_BANDS,
    FINALIZED_FUSION_DATATYPE,
    FINALIZED_FUSION_STORAGE_TAG,
)


def fusion_state_schema_errors(src):
    tags = src.tags()
    problems = []
    if tags.get("GLOBATO_DATATYPE") != FUSION_STATE_DATATYPE:
        problems.append("not a FusionState (GLOBATO_DATATYPE)")

    if tags.get("GLOBATO_FUSION_VERSION") != str(FUSION_STATE_VERSION):
        problems.append("FusionState version mismatch")

    if src.count != len(FUSION_STATE_BANDS):
        problems.append("band count mismatch")

    if tuple(src.descriptions) != FUSION_STATE_BANDS:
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


def detect_fusion_datatype(src):
    """Return the canonical numerical type, not the legacy storage tag."""
    tag = src.tags().get("GLOBATO_DATATYPE")
    if tag == FUSION_STATE_DATATYPE:
        return tag

    if tag in (FINALIZED_FUSION_STORAGE_TAG, FINALIZED_FUSION_DATATYPE):
        return FINALIZED_FUSION_DATATYPE

    return None


def finalized_fusion_schema_errors(src):
    errors = []
    if detect_fusion_datatype(src) != FINALIZED_FUSION_DATATYPE:
        errors.append("not a FinalizedFusion (GLOBATO_DATATYPE)")

    version = src.tags().get("GLOBATO_FUSION_VERSION")
    if version is not None and version != str(FUSION_STATE_VERSION):
        errors.append("FusionState version mismatch")

    if src.count != len(FINALIZED_FUSION_BANDS):
        errors.append("band count mismatch")

    if tuple(src.descriptions) != FINALIZED_FUSION_BANDS:
        errors.append("band schema mismatch")

    if len(set(src.dtypes)) != 1 or any(
        d not in ("float32", "float64") for d in src.dtypes
    ):
        errors.append("dtype mismatch (expected float32 or float64)")

    return errors


def fusion_schema_errors(src):
    datatype = detect_fusion_datatype(src)
    if datatype == FUSION_STATE_DATATYPE:
        return fusion_state_schema_errors(src)

    if datatype == FINALIZED_FUSION_DATATYPE:
        return finalized_fusion_schema_errors(src)

    return ["unknown fusion datatype (GLOBATO_DATATYPE)"]


def validate_finalized_fusion(src, *, grid=None):
    errors = finalized_fusion_schema_errors(src)
    actual = FusionGrid.from_dataset(src)
    if grid is not None:
        errors.extend(grid.compatibility_errors(actual))

    if errors:
        raise ValueError("Invalid FinalizedFusion: " + "; ".join(errors))


def finalized_numerical_errors(final):
    errors = []
    valid = final.valid
    if any(not np.all(np.isfinite(a[valid])) for a in final.to_mapping().values()):
        errors.append("nonfinite finalized statistics")

    count = final.count[valid]
    if np.any((count <= 0) | (count != np.floor(count))):
        errors.append("nonpositive or nonintegral count in valid cells")

    if np.any(final.mean_weight[valid] == 0):
        errors.append("zero mean weight in valid cells")

    if np.any(final.uncertainty[valid] < 0) or np.any(final.stddev[valid] < 0):
        errors.append("negative uncertainty or dispersion")

    return errors
