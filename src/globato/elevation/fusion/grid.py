"""
globato.elevation.fusion.grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Spatial contract for accumulated elevation statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral

import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.transform import array_bounds

from .schema import FUSION_BANDS, FUSION_DTYPE, FUSION_NODATA


@dataclass(frozen=True, slots=True)
class FusionGrid:
    width: int
    height: int
    transform: Affine
    crs: CRS | None = None

    def __post_init__(self):
        if any(
            not isinstance(n, Integral) or n <= 0 for n in (self.width, self.height)
        ):
            raise ValueError("Grid dimensions must be positive integers")
        if not isinstance(self.transform, Affine):
            raise TypeError("Expected an Affine transform")
        if (
            not all(isfinite(v) for v in self.transform)
            or self.transform.determinant == 0
        ):
            raise ValueError("Invalid grid transform")
        if self.crs is not None:
            object.__setattr__(self, "crs", CRS.from_user_input(self.crs))

    @classmethod
    def from_region(cls, region, x_inc, y_inc=None, crs=None):
        from fetchez.spatial import Region, parse_increments

        if not isinstance(region, Region):
            region = Region.from_list(region)

        if not region.valid_p():
            raise ValueError("Region is invalid")

        x = float(parse_increments(x_inc, crs=crs))
        y = x if y_inc is None else float(parse_increments(y_inc, crs=crs))
        if not all(isfinite(v) and v > 0 for v in (x, y)):
            raise ValueError("Increments must be finite and positive")

        width, height, gt = region.geo_transform(x_inc=x, y_inc=y, node="grid")
        return cls(width, height, Affine.from_gdal(*gt), crs)

    @classmethod
    def from_dataset(cls, dataset):
        if hasattr(dataset, "transform"):
            return cls(dataset.width, dataset.height, dataset.transform, dataset.crs)

        with rasterio.open(dataset) as src:
            return cls.from_dataset(src)

    @classmethod
    def from_profile(cls, profile):
        return cls(
            profile["width"],
            profile["height"],
            profile["transform"],
            profile.get("crs"),
        )

    @property
    def shape(self):
        """NumPy order: rows, columns."""
        return self.height, self.width

    @property
    def size(self):
        return self.width * self.height

    @property
    def resolution(self):
        t = self.transform
        return hypot(t.a, t.d), hypot(t.b, t.e)

    @property
    def bounds(self):
        return array_bounds(self.height, self.width, self.transform)

    @property
    def region(self):
        from fetchez.spatial import Region

        west, south, east, north = self.bounds
        return Region.from_list([west, east, south, north])

    def to_profile(self):
        return dict(
            driver="GTiff",
            dtype=FUSION_DTYPE,
            nodata=FUSION_NODATA,
            width=self.width,
            height=self.height,
            count=len(FUSION_BANDS),
            crs=self.crs,
            transform=self.transform,
        )

    def to_dict(self):
        return dict(
            width=int(self.width),
            height=int(self.height),
            transform=list(self.transform)[:6],
            crs=self.crs.to_wkt() if self.crs else None,
        )

    def compatibility_errors(self, other):
        errors = []
        if self.shape != other.shape:
            errors.append("grid dimensions mismatch")

        if self.transform != other.transform:
            errors.append("grid transform mismatch")

        if self.crs != other.crs:
            errors.append("CRS mismatch")

        return errors
