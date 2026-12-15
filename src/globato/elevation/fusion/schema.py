"""
globato.elevation.fusion.schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Canonical elevation fusion data schemas.
"""

from __future__ import annotations


# Accumulated FusionState
FUSION_STATE_VERSION = 1
FUSION_STATE_DATATYPE = "FUSION_STATE"

FUSION_STATE_BANDS = (
    "z_weighted_sum",  # sum(z * w)
    "count",  # N
    "weight_sum",  # sum(w)
    "z2_weighted_sum",  # sum(z^2 * w)
    "weighted_uncertainty_sq",  # sum((w * u)^2)
    "x_weighted_sum",  # sum(x * w)
    "y_weighted_sum",  # sum(y * w)
)

# One-based indices for rasterio
FUSION_STATE_BAND_MAP = {
    name: index + 1 for index, name in enumerate(FUSION_STATE_BANDS)
}

# Zero-based indices for numpy
FUSION_STATE_BAND_INDEX = {name: index for index, name in enumerate(FUSION_STATE_BANDS)}

FUSION_DTYPE = "float64"
FUSION_NODATA = None


# Finalized MultiStack
FINALIZED_FUSION_BANDS = (
    "z",
    "count",
    "weight",
    "uncertainty",
    "stddev",
    "x",
    "y",
)

# One-based indices for rasterio
FINALIZED_FUSION_BAND_MAP = {
    name: index + 1 for index, name in enumerate(FINALIZED_FUSION_BANDS)
}

# Zero-based indices for numpy
FINALIZED_FUSION_BAND_INDEX = {
    name: index for index, name in enumerate(FINALIZED_FUSION_BANDS)
}

# Canonical numerical type; retain the historical persisted tag.
FINALIZED_FUSION_DATATYPE = "FINALIZED_FUSION"
FINALIZED_FUSION_STORAGE_TAG = "MULTI_STACK"
FINALIZED_FUSION_DTYPE = "float32"
FUSION_BANDS = FUSION_STATE_BANDS
FUSION_BAND_MAP = FUSION_STATE_BAND_MAP
FUSION_BAND_INDEX = FUSION_STATE_BAND_INDEX
MULTISTACK_BANDS = FINALIZED_FUSION_BANDS
MULTISTACK_BAND_MAP = FINALIZED_FUSION_BAND_MAP
MULTISTACK_BAND_INDEX = FINALIZED_FUSION_BAND_INDEX
