from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Optional

import numpy as np
import rasterio


@contextmanager
def validity_preserving_source(dataset):
    """Yield a band-1 warp source whose explicit mask cannot become data.

    GDAL warps through Rasterio's band handle can ignore per-dataset masks.
    Keep the normal nodata-only fast path; normalize explicitly masked inputs
    into a temporary single-band raster in bounded blocks, not a full RAM copy.
    """
    from rasterio.enums import MaskFlags

    flags = set(dataset.mask_flag_enums[0])
    if not flags.intersection({MaskFlags.per_dataset, MaskFlags.alpha}):
        yield dataset
        return
    dtype = "float64" if dataset.dtypes[0] == "float64" else "float32"
    with TemporaryDirectory(prefix="bathy_valid_source_") as temporary:
        path = Path(temporary) / "valid_source.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=dataset.width,
            height=dataset.height,
            count=1,
            dtype=dtype,
            crs=dataset.crs,
            transform=dataset.transform,
            nodata=np.nan,
            tiled=True,
            compress="deflate",
        ) as target:
            for _, window in target.block_windows(1):
                values = (
                    dataset.read(1, window=window, masked=True)
                    .astype(dtype)
                    .filled(np.nan)
                )
                if dataset.nodata is not None and np.isfinite(dataset.nodata):
                    values[values == dataset.nodata] = np.nan
                values[~np.isfinite(values)] = np.nan
                target.write(values, 1, window=window)
        with rasterio.open(path) as source:
            yield source


_DEFAULT_SENTINELS = (
    -999999.0,
    -99999.0,
    -9999.0,
    9999.0,
    99999.0,
    999999.0,
    -3.402823466e38,
    3.402823466e38,
)


def nodata_sentinels(extra: Optional[Iterable[float]] = None) -> tuple[float, ...]:
    vals = list(_DEFAULT_SENTINELS)
    if extra is not None:
        for v in extra:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            vals.append(fv)
    out: list[float] = []
    for v in vals:
        if np.isfinite(v) and v not in out:
            out.append(float(v))
    return tuple(out)


def nodata_mask(
    arr: np.ndarray,
    nodata: Optional[float] = None,
    *,
    extra: Optional[Iterable[float]] = None,
    extreme_abs: float = 1.0e20,
) -> np.ndarray:
    data = np.asarray(arr)
    mask = ~np.isfinite(data)
    if nodata is not None:
        try:
            nd = float(nodata)
        except (TypeError, ValueError):
            nd = None
        if nd is not None and np.isfinite(nd):
            mask |= np.isclose(
                data.astype(np.float64, copy=False), nd, rtol=0.0, atol=0.0
            )
    sentinels = nodata_sentinels(extra)
    if sentinels:
        sent_mask = np.isin(
            data.astype(np.float64, copy=False), np.asarray(sentinels, dtype=np.float64)
        )
        mask |= sent_mask
    if extreme_abs is not None and extreme_abs > 0:
        with np.errstate(invalid="ignore"):
            mask |= np.abs(data.astype(np.float64, copy=False)) >= float(extreme_abs)
    return mask


def sanitize_array(
    arr: np.ndarray,
    nodata: Optional[float] = None,
    *,
    dtype: str | np.dtype = "float32",
    extra: Optional[Iterable[float]] = None,
    extreme_abs: float = 1.0e20,
) -> np.ndarray:
    out = np.asarray(arr, dtype=dtype).copy()
    out[nodata_mask(out, nodata, extra=extra, extreme_abs=extreme_abs)] = np.nan
    return out
