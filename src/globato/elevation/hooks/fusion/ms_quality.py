#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.hooks.rasters.ms_quality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Quality-aware weighting of Multi-Stack cells based on local spatial
support and elevation consistency.

These hooks modify only the Multi-Stack weight band. They do not alter
elevation values or other accumulated statistics.

Hooks
-----
ms_support_weight
    Softly reduces weight for cells with unusually low local support.

ms_consistency_weight
    Softly reduces weight for low-count cells whose elevation is a
    robust local outlier.
"""

import logging

import numpy as np

from globato.hooks.rasters.base import RasterStreamHook
from globato.elevation.fusion.quality import (
    support_factor,
    consistency_factor,
    candidate_statistics,
    count_scrutiny_factor,
    neighborhood_count,
)

logger = logging.getLogger(__name__)


class MultiStackQuality(RasterStreamHook):
    """Common utilities for Multi-Stack quality hooks."""

    meta_category = "multi-stack"

    def __init__(
        self,
        radius=5,
        floor=0.5,
        min_neighbors=4,
        count_band=2,
        weight_band=3,
        **kwargs,
    ):
        super().__init__(buffer=int(radius), **kwargs)

        self.radius = max(1, int(radius))
        self.floor = float(np.clip(floor, 0.0, 1.0))
        self.min_neighbors = max(1, int(min_neighbors))
        self.count_band = int(count_band)
        self.weight_band = int(weight_band)

    def _validate_bands(self, data):
        required = max(self.count_band, self.weight_band)

        if data.ndim < 3:
            return False

        if data.shape[0] < required:
            logger.warning(
                "[%s] Expected at least %d bands, received %d.",
                self.name,
                required,
                data.shape[0],
            )
            return False

        return True

    def _valid_mask(self, data, ndv):
        z = data[0].astype(np.float64)
        count = data[self.count_band - 1].astype(np.float64)
        weight = data[self.weight_band - 1].astype(np.float64)

        valid = (
            (z != ndv)
            & np.isfinite(z)
            & np.isfinite(count)
            & np.isfinite(weight)
            & (count > 0)
            & (weight > 0)
        )

        return z, count, weight, valid

    def _local_valid_count(self, valid):
        return neighborhood_count(valid, radius=self.radius)


class MultiStackSupportWeight(MultiStackQuality):
    """
    Softly reduce Multi-Stack weights for cells with unusually low
    local support.

    Support is measured relative to surrounding Multi-Stack cells rather
    than by an absolute threshold. Uniformly sparse regions therefore
    receive little or no adjustment, while isolated low-count cells in
    otherwise dense coverage are reduced.

    Args:
        radius (int): Neighborhood radius in pixels.
        floor (float): Minimum weight multiplier.
        power (float): Controls the strength of the relative support
            response. Values below 1 soften the penalty.
        min_neighbors (int): Minimum number of valid neighboring cells
            required before applying the adjustment.
        count_band (int): One-based Multi-Stack count band.
        weight_band (int): One-based Multi-Stack weight band.
    """

    name = "ms_support_weight"
    default_suffix = "_support"

    meta_desc = "Adjust Multi-Stack weights based on relative local data support."

    def __init__(
        self,
        radius=5,
        floor=0.5,
        power=0.5,
        min_neighbors=4,
        count_band=2,
        weight_band=3,
        **kwargs,
    ):
        super().__init__(
            radius=radius,
            floor=floor,
            min_neighbors=min_neighbors,
            count_band=count_band,
            weight_band=weight_band,
            **kwargs,
        )

        self.power = max(float(power), 0.01)

    def process_chunk(self, data, ndv, entry, transform=None, window=None):
        if not self._validate_bands(data):
            return data
        _, count, weight, valid = self._valid_mask(data, ndv)
        if not np.any(valid):
            return data
        factor = support_factor(
            count,
            valid,
            radius=self.radius,
            floor=self.floor,
            power=self.power,
            min_neighbors=self.min_neighbors,
        )
        data[self.weight_band - 1] = (weight * factor).astype(data.dtype)
        return data


class MultiStackConsistencyWeight(MultiStackQuality):
    """
    Softly reduce Multi-Stack weights for poorly supported cells whose
    elevations are robust local outliers.

    Only low-count cells are subjected to the neighborhood statistic.
    Cells at or above ``max_count`` are left untouched by the consistency
    calculation.

    The target cell is excluded from the neighborhood statistic, so an
    extreme observation cannot weaken the test against itself.

    ``method="mad"`` is the preferred statistic. ``method="iqr"`` is also
    available.

    Args:
        radius (int): Neighborhood radius in pixels.
        floor (float): Minimum weight multiplier.
        method (str): Robust statistic: ``"mad"`` or ``"iqr"``.
        sigma (float): Robust deviation threshold before penalty begins.
        min_count (float): Counts at or below this value receive full
            consistency scrutiny.
        max_count (float): Counts at or above this value are protected
            from consistency adjustment.
        max_residual (float): Absolute elevation residual corresponding
            to maximum penalty.
        min_neighbors (int): Minimum valid neighboring cells required
            before consistency adjustment is applied.
        count_band (int): One-based Multi-Stack count band.
        weight_band (int): One-based Multi-Stack weight band.
    """

    name = "ms_consistency_weight"
    default_suffix = "_consistent"

    meta_desc = (
        "Adjust Multi-Stack weights based on robust local elevation consistency."
    )

    def __init__(
        self,
        radius=5,
        floor=0.5,
        method="mad",
        sigma=3.0,
        min_count=1,
        max_count=4,
        max_residual=20.0,
        min_neighbors=8,
        count_band=2,
        weight_band=3,
        **kwargs,
    ):
        super().__init__(
            radius=radius,
            floor=floor,
            min_neighbors=min_neighbors,
            count_band=count_band,
            weight_band=weight_band,
            **kwargs,
        )

        method = str(method).lower()
        if method not in {"mad", "iqr"}:
            raise ValueError(
                f"Unsupported consistency method: {method!r}. Expected 'mad' or 'iqr'."
            )

        self.method = method
        self.sigma = max(float(sigma), 0.1)
        self.min_count = max(float(min_count), 0.0)
        self.max_count = max(
            float(max_count),
            self.min_count + 1.0,
        )
        self.max_residual = max(float(max_residual), 1e-6)

    def _candidate_statistics(self, z, valid, candidate_rows, candidate_cols):
        return candidate_statistics(
            z,
            valid,
            candidate_rows,
            candidate_cols,
            radius=self.radius,
            method=self.method,
        )

    def _count_scrutiny_factor(self, count):
        return count_scrutiny_factor(
            count, min_count=self.min_count, max_count=self.max_count
        )

    def process_chunk(self, data, ndv, entry, transform=None, window=None):
        if not self._validate_bands(data):
            return data
        z, count, weight, valid = self._valid_mask(data, ndv)
        if not np.any(valid):
            return data
        factor = consistency_factor(
            z,
            count,
            valid,
            radius=self.radius,
            floor=self.floor,
            method=self.method,
            sigma=self.sigma,
            min_count=self.min_count,
            max_count=self.max_count,
            max_residual=self.max_residual,
            min_neighbors=self.min_neighbors,
        )
        data[self.weight_band - 1] = (weight * factor).astype(data.dtype)
        return data
