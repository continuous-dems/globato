#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.raster.hooks.binary_blend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Implements a Resolution-Agnostic Morphological step-down using Binary Coding.
Replaces CUDEM by using weight-based bitmasks to route void pixels
to specific interpolators, and blends the transition zones automatically.
"""

import logging

import numpy as np
import rasterio
import scipy.ndimage
from scipy.interpolate import RBFInterpolator

from globato.raster.hooks.base import RasterGlobalHook

logger = logging.getLogger(__name__)


class BinaryBlend(RasterGlobalHook):
    """
    Blends diverse datasets using Binary Code morphology.

    Tier 0 (Weight >= 1.0) = Bit 1 (Dense / Multibeam / Lidar)
    Tier 1 (Weight 0.5 - 1.0) = Bit 2 (Medium)
    Tier 2 (Weight < 0.5) = Bit 4 (Sparse / Gravity)
    """

    name = "binary_blend"
    default_suffix = "_binary_blend"
    meta_category = "multi-stack"
    meta_desc = "Blend diverse datasets using Binary Code morphology."

    def __init__(
        self,
        sparse_smoothing=80.0,  # High tension to prevent pimples!
        dense_smoothing=1.0,  # Low tension for high-fidelity coasts
        rbf_neighbors=200,
        blend_dist=20,  # Width of the transition zone (in pixels)
        **kwargs,
    ):
        super().__init__(strip_bands=True, **kwargs)
        self.sparse_smoothing = float(sparse_smoothing)
        self.dense_smoothing = float(dense_smoothing)
        self.rbf_neighbors = int(rbf_neighbors)
        self.blend_dist = int(blend_dist)

    def process_raster(self, src_path, dst_path, entry):
        with rasterio.open(src_path) as src:
            data = src.read()
            profile = src.profile.copy()
            ndv = src.nodata if src.nodata is not None else -9999

            # Check for the new 8-band MultiStack signature!
            if data.shape[0] < 8:
                logger.error(f"[{self.name}] Requires 8-band MultiStack with Bitmask!")
                return False

            z = data[0].astype("float64")
            bitmask = data[7].astype(np.uint16)

        valid_mask = (z != ndv) & (~np.isnan(z))
        if not np.any(valid_mask):
            return True

        bitmask[~valid_mask] = 0

        # ==========================================
        # 1. BINARY ZONE ISOLATION
        # ==========================================
        DENSE_BIT = 1 << 2  # 0001

        # Identify the true "Dense Data Core" (Multibeam/Lidar)
        dense_core = (bitmask & DENSE_BIT) > 0

        # Create the morphological transition zone
        struct = scipy.ndimage.generate_binary_structure(2, 2)
        dilated_dense = scipy.ndimage.binary_dilation(
            dense_core, structure=struct, iterations=self.blend_dist
        )

        # The blend zone is the dilated footprint MINUS the actual solid data
        blend_zone = dilated_dense & (~dense_core)

        # ==========================================
        # 2. EXTRACT HIGH-FIDELITY COORDINATES
        # ==========================================
        y_valid_idx, x_valid_idx = np.where(valid_mask)

        # Use our shiny new DRY method from base.py!
        # x_valid, y_valid = self._extract_subpixel_coords(
        #     src, data, y_valid_idx, x_valid_idx, apply_jitter=True
        # )
        x_valid, y_valid = self._extract_subpixel_coords(
            data, y_valid_idx, x_valid_idx, src.transform, apply_jitter=True
        )

        source_points = np.column_stack((x_valid, y_valid))
        source_values = z[valid_mask]

        # Get coordinates for ALL voids (missing data)
        missing_mask = ~valid_mask
        y_missing_idx, x_missing_idx = np.where(missing_mask)

        if len(y_missing_idx) == 0:
            return True  # No voids to fill!

        xq, yq = src.transform * (x_missing_idx + 0.5, y_missing_idx + 0.5)
        query_points = np.column_stack((xq, yq))

        logger.info(f"[{self.name}] Interpolating {len(query_points)} voids...")

        # ==========================================
        # 3. GENERATE DUAL SURFACES
        # ==========================================
        # Surface A: The Sparse Ocean (Stiff, Pimple-Free)
        rbf_sparse = RBFInterpolator(
            source_points,
            source_values,
            kernel="thin_plate_spline",
            smoothing=self.sparse_smoothing,
            neighbors=500,  # self.rbf_neighbors,
            # degree=12,
            # epsilon=4.0,
        )
        z_sparse_fill = rbf_sparse(query_points)

        logger.info(f"[{self.name}] Interpolated sparse fill")

        # Surface B: The Dense Coast (High Fidelity)
        rbf_dense = RBFInterpolator(
            source_points,
            source_values,
            smoothing=self.dense_smoothing,
            neighbors=100,  # self.rbf_neighbors,
        )
        z_dense_fill = rbf_dense(query_points)
        logger.info(f"[{self.name}] Interpolated dense fill")
        # Initialize the final void array
        z_final_fill = np.zeros_like(z_sparse_fill)

        # ==========================================
        # 4. MORPHOLOGICAL DISTANCE BLENDING
        # ==========================================
        # Map the 1D query point indices back to their 2D grid locations to see what zone they are in
        q_is_dense_zone = dilated_dense[y_missing_idx, x_missing_idx]
        q_is_blend_zone = blend_zone[y_missing_idx, x_missing_idx]

        # A. Fill pure sparse voids (Open Ocean)
        pure_sparse_idx = ~q_is_dense_zone
        z_final_fill[pure_sparse_idx] = 2  # z_sparse_fill[pure_sparse_idx]

        # B. Fill pure dense voids (Inside Multibeam footprints)
        pure_dense_idx = q_is_dense_zone & ~q_is_blend_zone
        z_final_fill[pure_dense_idx] = z_dense_fill[pure_dense_idx]

        # C. Feather the transition zone
        # Calculate a global distance transform from the solid dense data
        dist_from_core = scipy.ndimage.distance_transform_cdt(
            ~dense_core, metric="taxicab"
        )

        if np.any(q_is_blend_zone):
            # Extract the distance values specifically for the query points in the blend zone
            d_vals = dist_from_core[
                y_missing_idx[q_is_blend_zone], x_missing_idx[q_is_blend_zone]
            ]

            # Normalize weights (0 = touching dense data, 1 = touching sparse open ocean)
            weights = d_vals / float(self.blend_dist)
            weights = np.clip(weights, 0.0, 1.0)

            # Linear feathering between the tight spline and the stiff spline
            blended_vals = ((1.0 - weights) * z_dense_fill[q_is_blend_zone]) + (
                weights * z_sparse_fill[q_is_blend_zone]
            )
            z_final_fill[q_is_blend_zone] = blended_vals

        # ==========================================
        # 5. WRITE OUTPUT
        # ==========================================
        z[missing_mask] = z_final_fill

        profile.update(dtype=rasterio.float32, count=1, nodata=ndv)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(z.astype(rasterio.float32), 1)

        return True
