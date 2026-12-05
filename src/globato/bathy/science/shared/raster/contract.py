"""Check that River measured rasters contain usable samples."""

from pathlib import Path

import numpy as np
import rasterio

from globato.bathy.science.shared.raster.nodata import nodata_mask


def validate_raster_has_valid_pixels(path: Path, *, operation: str) -> None:
    """Reject rasters with no valid data according to the River nodata policy."""
    with rasterio.open(path) as dataset:
        for band in dataset.indexes:
            for _, window in dataset.block_windows(band):
                values = dataset.read(band, window=window)
                valid = ~nodata_mask(values, dataset.nodata)
                if np.any(valid & (dataset.read_masks(band, window=window) > 0)):
                    return
    raise RuntimeError(
        f"Raster contract violation after {operation} for {path}: no valid pixels"
    )
