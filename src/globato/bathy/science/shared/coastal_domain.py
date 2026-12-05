"""Align River solve and publication masks to raster grids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def read_aligned_mask(
    mask_path: Path | str,
    template_ds: rasterio.io.DatasetReader,
    *,
    fill_value: int | float = 0,
    dtype: str | np.dtype = "uint8",
) -> np.ndarray:
    """Read one mask on ``template_ds`` grid with nearest-neighbor alignment."""

    path = Path(mask_path)
    with rasterio.open(path) as src:
        if (
            src.width == template_ds.width
            and src.height == template_ds.height
            and src.transform == template_ds.transform
            and src.crs == template_ds.crs
        ):
            return src.read(1).astype(dtype, copy=False)
        destination = np.full(
            (template_ds.height, template_ds.width), fill_value, dtype=dtype
        )
        src_nodata = src.nodata
        if src_nodata in (0, 1) and fill_value not in (0, 1):
            src_nodata = None
        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=template_ds.transform,
            dst_crs=template_ds.crs,
            dst_nodata=fill_value,
            resampling=Resampling.nearest,
        )
        return destination


def read_water_domain(path, target):
    """Read a binary water-domain raster on the target grid."""
    with rasterio.open(path) as src:
        if src.count != 1 or src.crs is None:
            raise ValueError("Water domain must be a georeferenced single-band raster")
        data = src.read(1, masked=True).filled(0)
        if not np.isin(data, (0, 1)).all():
            raise ValueError("Water domain must contain only 0 and 1")
        if (src.crs, src.transform, src.shape) == (
            target.crs,
            target.transform,
            target.shape,
        ):
            return data == 1
        aligned = np.zeros(target.shape, dtype="uint8")
        reproject(
            data.astype("uint8", copy=False),
            aligned,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target.transform,
            dst_crs=target.crs,
        )
        return aligned == 1
