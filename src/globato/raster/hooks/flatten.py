#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.raster.hooks.flatten
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:copyright: (c) 2010-2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import os
import shutil
import logging

import numpy as np
import rasterio
import scipy.ndimage

from fetchez.utils import int_or, float_or

from globato.utils import resolve_barrier
from .base import RasterGlobalHook

logger = logging.getLogger(__name__)


class RasterFlatten(RasterGlobalHook):
    """Flattens data voids (like lakes) by assigning them a constant elevation
    derived from their boundary/shoreline pixels.
    """

    name = "raster_flatten"
    default_suffix = "_flattened"
    meta_desc = "Flatten raster voids (lakes/reservoirs) using boundary percentiles."
    meta_aliases = ["flatten_lakes", "flatten_voids"]
    meta_tags = ["globato"]

    def __init__(self, size_threshold=100, percentile=5.0, target_mask=None, **kwargs):
        super().__init__(**kwargs)
        self.size_threshold = int_or(size_threshold, 100)
        self.percentile = float_or(percentile, 5.0)
        self.target_mask = target_mask

    def process_raster(self, src_path, dst_path, entry):
        with rasterio.open(src_path) as src:
            profile = src.profile.copy()
            arr = src.read(1).astype(float)
            ndv = src.nodata if src.nodata is not None else -9999.0
            transform = src.transform
            crs = src.crs.to_string() if src.crs else "EPSG:4326"

        is_void = (arr == ndv) | np.isnan(arr)
        arr[is_void] = np.nan

        # OSM masks
        valid_zone_mask = None
        if self.target_mask:
            logger.info(f"[{self.name}] Resolving target mask: {self.target_mask}")
            from fetchez.spatial import Region

            region = Region(*src.bounds)
            res = str(transform[0])

            mask_path = resolve_barrier(
                self.target_mask,
                region=region,
                outdir=os.path.dirname(dst_path),
                res=res,
                output_type="raster",
                target_crs=crs,
                include_lakes=True,
            )

            if mask_path:
                with rasterio.open(mask_path) as msrc:
                    m_arr = msrc.read(1)
                    # If using osm_landmask, water is typically 0.
                    # If passing custom lake polygons, the interior is typically 1.
                    if str(self.target_mask).lower() in [
                        "osm",
                        "landmask",
                        "coastline",
                        "glob_coast",
                    ]:
                        valid_zone_mask = m_arr == 0
                    else:
                        valid_zone_mask = m_arr == 1

        labels, num_features = scipy.ndimage.label(is_void)
        if num_features == 0:
            logger.info(f"[{self.name}] No voids found to flatten.")
            shutil.copy(src_path, dst_path)
            return True

        sizes = scipy.ndimage.sum_labels(
            is_void, labels, index=np.arange(1, num_features + 1)
        )
        struct = scipy.ndimage.generate_binary_structure(2, 2)
        flattened_count = 0

        # Process Each Void
        for i in range(num_features):
            void_id = i + 1
            if sizes[i] < self.size_threshold:
                continue

            void_pixels = labels == void_id

            if valid_zone_mask is not None:
                if not np.any(void_pixels & valid_zone_mask):
                    continue

            # Dilate outward by 1 pixel to capture the shoreline
            expanded = scipy.ndimage.binary_dilation(
                void_pixels, structure=struct, iterations=1
            )
            shoreline = expanded & ~void_pixels

            # Extract valid elevations along that exact shoreline
            shore_elevs = arr[shoreline]
            valid_shore_elevs = shore_elevs[~np.isnan(shore_elevs)]

            # Calculate the surface height (e.g., 5th percentile) and fill!
            if len(valid_shore_elevs) > 0:
                fill_val = np.percentile(valid_shore_elevs, self.percentile)
                arr[void_pixels] = fill_val
                flattened_count += 1

        logger.info(f"[{self.name}] Flattened {flattened_count} target voids.")

        # Restore NoData for any remaining un-flattened voids
        arr[np.isnan(arr)] = ndv

        profile = self.modify_profile(profile)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(arr.astype(profile["dtype"]), 1)

        return True
