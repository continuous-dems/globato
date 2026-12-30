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
from pyproj import CRS as PyprojCRS

from fetchez.spatial import Region, parse_increment

from .schema import FUSION_STATE_BANDS, FUSION_DTYPE, FUSION_NODATA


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
    def from_region(cls, region, x_inc, y_inc=None, *, crs=None):

        if not isinstance(region, Region):
            raise TypeError("Expected a Region with its own spatial reference")

        if not region.valid_p():
            raise ValueError("Region is invalid")

        region_crs = CRS.from_user_input(region.srs) if region.srs else None

        grid_crs = CRS.from_user_input(crs) if crs is not None else region_crs

        # The Region describes horizontal coordinates. The FusionGrid
        # may additionally describe the vertical elevation reference.
        if region_crs is not None and grid_crs is not None:
            region_horizontal = PyprojCRS.from_user_input(region_crs.to_wkt()).to_2d()

            grid_horizontal = PyprojCRS.from_user_input(grid_crs.to_wkt()).to_2d()

            if not region_horizontal.equals(grid_horizontal):
                raise ValueError(
                    "Region horizontal CRS differs from the fusion grid CRS; "
                    "transform the Region before constructing the grid"
                )

        if grid_crs is None:
            # Without a reference, increments must already be in coordinate units.
            x = float(x_inc)
            y = x if y_inc is None else float(y_inc)
        else:
            x = parse_increment(x_inc, crs=grid_crs.to_wkt(), axis="x")
            y = (
                x
                if y_inc is None
                else parse_increment(y_inc, crs=grid_crs.to_wkt(), axis="y")
            )

        if x is None or y is None:
            raise ValueError("Invalid grid increment")

        if not all(isfinite(v) and v > 0 for v in (x, y)):
            raise ValueError("Increments must be finite and positive")

        width, height, gt = region.geo_transform(
            x_inc=x,
            y_inc=y,
            node="grid",
        )

        return cls(
            width,
            height,
            Affine.from_gdal(*gt),
            grid_crs,
        )

    # @classmethod
    # def from_region(cls, region, x_inc, y_inc=None):
    #     from fetchez.spatial import Region, parse_increment

    #     if not isinstance(region, Region):
    #         raise TypeError("Expected a Region with its own spatial reference")

    #     crs = region.srs
    #     crs = CRS.from_user_input(crs) if crs else None
    #     if not region.valid_p():
    #         raise ValueError("Region is invalid")

    #     if crs is None:
    #         # Without a reference, increments must already be in coordinate units.
    #         x = float(x_inc)
    #         y = x if y_inc is None else float(y_inc)
    #     else:
    #         x = parse_increment(x_inc, crs=crs.to_wkt(), axis="x")
    #         y = (
    #             x
    #             if y_inc is None
    #             else parse_increment(y_inc, crs=crs.to_wkt(), axis="y")
    #         )

    #     if x is None or y is None:
    #         raise ValueError("Invalid grid increment")

    #     if not all(isfinite(v) and v > 0 for v in (x, y)):
    #         raise ValueError("Increments must be finite and positive")

    #     width, height, gt = region.geo_transform(x_inc=x, y_inc=y, node="grid")
    #     return cls(width, height, Affine.from_gdal(*gt), crs)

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

    @classmethod
    def from_dict(cls, data):
        """Restore a FusionGrid from its serialized representation."""
        return cls(
            width=data["width"],
            height=data["height"],
            transform=Affine(*data["transform"]),
            crs=data.get("crs"),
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

        if (
            self.transform.b != 0
            or self.transform.d != 0
            or self.transform.a <= 0
            or self.transform.e >= 0
        ):
            raise ValueError("Region conversion requires a north-up, unrotated grid")

        return Region.from_geo_transform(
            (self.transform.to_gdal(), self.width, self.height),
            srs=self.crs.to_wkt() if self.crs else None,
        )

    def to_profile(self):
        return dict(
            driver="GTiff",
            dtype=FUSION_DTYPE,
            nodata=FUSION_NODATA,
            width=self.width,
            height=self.height,
            count=len(FUSION_STATE_BANDS),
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
