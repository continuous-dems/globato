"""
globato.elevation.provenance.coverage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Observed coverage from points or native FusionState rasters.
"""

import numpy as np
import rasterio
from pyproj import CRS

from globato.elevation.fusion.schema import FUSION_BAND_MAP, FUSION_BANDS


def fusion_coverage(stream, target):
    """Pass native state through and expose accepted count > 0 on the same grid.

    Metadata records coverage, not point centroids reconstructed from source
    statistics. Refuse mismatched grids rather than silently misplacing cells.
    """
    profile = next(stream)
    if (
        profile.get("count") != len(FUSION_BANDS)
        or any(profile.get(k) != target[k] for k in ("width", "height", "transform"))
        or not CRS.from_user_input(profile["crs"])
        .to_2d()
        .equals(CRS.from_user_input(target["crs"]).to_2d(), ignore_axis_order=True)
    ):
        raise ValueError(
            "FusionState coverage needs the same horizontal CRS, bounds and "
            "resolution as the final stack; set provenance/source_masks.res "
            "to multi_stack.res"
        )
    yield profile, None, None
    for chunk in stream:
        window, _, data, *_ = chunk
        if data.ndim != 3 or data.shape != (
            len(FUSION_BANDS),
            int(window.height),
            int(window.width),
        ):
            raise ValueError("Invalid FusionState coverage chunk")
        count = data[FUSION_BAND_MAP["count"] - 1]
        if np.any(~np.isfinite(count)) or np.any(count < 0):
            raise ValueError("Invalid FusionState coverage count")
        yield chunk, window, count > 0


def _horizontal_crs(value):
    if value is None:
        return None
    if hasattr(value, "to_wkt"):
        value = value.to_wkt()
    return CRS.from_user_input(value).to_2d()


def side_stack_blocks(path, *, width, height, transform, crs):
    """Yield (window, count, weight_sum) for every block of a side-stack with data.

    The side-stack must be on the hook's grid; a mismatch raises rather than
    misplacing cells. Set the hook's ``res`` to the side-stack resolution.
    """

    with rasterio.open(path) as src:
        fusion = src.tags().get("GLOBATO_DATATYPE") == "FUSION_STATE"
        if not fusion or src.count != len(FUSION_BANDS):
            raise ValueError(f"{path!r} is not a FusionState side-stack")
        expected = _horizontal_crs(crs)
        actual = _horizontal_crs(src.crs)
        same_crs = (
            expected is None
            or actual is None
            or actual.equals(expected, ignore_axis_order=True)
        )
        if (src.width, src.height) != (width, height) or src.transform != transform:
            raise ValueError(
                f"Side-stack {path!r} grid ({src.width}x{src.height}, "
                f"{tuple(src.transform)[:6]}) differs from the provenance grid "
                f"({width}x{height}, {tuple(transform)[:6]}); set res to the "
                "side-stack resolution"
            )
        if not same_crs:
            raise ValueError(
                f"Side-stack {path!r} horizontal CRS differs from the provenance grid"
            )
        count_band = FUSION_BAND_MAP["count"]
        weight_band = FUSION_BAND_MAP["weight_sum"]
        for _, window in src.block_windows(1):
            count = src.read(count_band, window=window)
            if not np.any(count > 0):
                continue
            yield window, count, src.read(weight_band, window=window)


def write_legacy_coverage(src, fusion, mask_path, *, stage, strategy=None, tiers=None):
    """Compatibility reconstruction for source coverage and mean/mixed tiers."""
    from .tiers import tier_codes, surviving_tiers

    with rasterio.open(mask_path, "r+") as dst:
        for _, window in src.block_windows(1):
            count = src.read(FUSION_BAND_MAP["count"], window=window)
            if not np.any(count > 0):
                continue

            if stage == "source":
                keep = count > 0
            else:
                weights = src.read(FUSION_BAND_MAP["weight_sum"], window=window)
                source_codes = tier_codes(count, weights, strategy, tiers)
                final_count = fusion.read(FUSION_BAND_MAP["count"], window=window)
                final_weight = fusion.read(FUSION_BAND_MAP["weight_sum"], window=window)
                final_codes = tier_codes(final_count, final_weight, strategy, tiers)
                keep = surviving_tiers(source_codes, final_codes, strategy)

            if np.any(keep):
                dst.write(keep.astype("uint8"), 1, window=window)
