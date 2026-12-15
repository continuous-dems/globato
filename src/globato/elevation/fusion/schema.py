"""

globato.elevation.fusion.schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Canonical elevation fusion data schemas.
"""

from __future__ import annotations


# Accumulated FusionState
FUSION_STATE_VERSION = 1
FUSION_STATE_DATATYPE = "FUSION_STATE"

FUSION_BANDS = (
    "z_weighted_sum",  # sum(z * w)
    "count",  # N
    "weight_sum",  # sum(w)
    "z2_weighted_sum",  # sum(z^2 * w)
    "weighted_uncertainty_sq",  # sum((w * u)^2)
    "x_weighted_sum",  # sum(x * w)
    "y_weighted_sum",  # sum(y * w)
)

# One-based indices for rasterio
FUSION_BAND_MAP = {name: index + 1 for index, name in enumerate(FUSION_BANDS)}

# Zero-based indices for numpy
FUSION_BAND_INDEX = {name: index for index, name in enumerate(FUSION_BANDS)}

FUSION_DTYPE = "float64"
FUSION_NODATA = None


# Finalized MultiStack
MULTISTACK_BANDS = (
    "z",
    "count",
    "weight",
    "uncertainty",
    "stddev",
    "x",
    "y",
)

# One-based indices for rasterio
MULTISTACK_BAND_MAP = {name: index + 1 for index, name in enumerate(MULTISTACK_BANDS)}

# Zero-based indices for numpy
MULTISTACK_BAND_INDEX = {name: index for index, name in enumerate(MULTISTACK_BANDS)}
