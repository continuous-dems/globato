#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.raster.hooks.taper
~~~~~~~~~~~~~~~~~~~~~~~~~~

:copyright: (c) 2016 - 2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import numpy as np
import rasterio
import scipy.ndimage

from .base import RasterGlobalHook


class RasterEdgeTaper(RasterGlobalHook):
    """Feathers the edges of a raster by scaling down a target band
    (like confidence or weight) based on distance from the NoData boundary.
    """

    name = "raster_edge_taper"
    meta_desc = "Feathers the edges of a raster."

    def __init__(self, dist=20, band=1, **kwargs):
        super().__init__(**kwargs)
        self.dist = int(dist)
        self.band = int(band)

    def process_raster(self, src_path, dst_path, entry):
        with rasterio.open(src_path) as src:
            profile = src.profile.copy()
            arr = src.read(self.band).astype(float)
            ndv = src.nodata

        valid_mask = (arr != ndv) & (~np.isnan(arr))

        dist_arr = scipy.ndimage.distance_transform_edt(valid_mask)

        taper = np.clip(dist_arr / float(self.dist), 0.0, 1.0)

        arr[valid_mask] = arr[valid_mask] * taper[valid_mask]

        profile = self.modify_profile(profile)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(arr.astype(profile["dtype"]), self.band)

        return True
