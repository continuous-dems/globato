"""
globato.elevation.provenance.storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Persistent per-contribution masks, with legacy constructor compatibility.
"""

from __future__ import annotations

import os
import hashlib

import numpy as np
import rasterio

from .render import MaskRenderer


def source_token(dataset_id, length=12):
    return hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:length]


class MaskSet(MaskRenderer):
    """Persistent collection of single-source coverage masks.

    The individual GeoTIFFs are the persistent state. The VRT and vector
    products are derived indexes that may be rebuilt cheaply.
    """

    TYPE_TAG = "GLOBATO_DATATYPE"
    SOURCE_TAG = "GLOBATO_SOURCE_ID"

    def __init__(
        self,
        region,
        res,
        output,
        output_dir=None,
        vector_output=None,
        *,
        mask_type="SOURCE_MASK",
        resume=True,
        vector_max_size=2048,
        vector_simplify=0.0,
        qgis_style=True,
        qgis_style_field="SOURCE_ID",
        group_by=None,
        dst_gt=None,
        xcount=None,
        ycount=None,
        grid=None,
    ):
        self.region = region
        self.res = float(res)
        self.output = output
        self.vector_output = vector_output
        self.mask_type = mask_type
        self.resume = bool(resume)
        self.vector_max_size = int(vector_max_size)
        self.vector_simplify = max(0.0, float(vector_simplify))
        self.qgis_style = bool(qgis_style)
        self.qgis_style_field = str(qgis_style_field)
        self.group_by = self._parse_group_by(group_by)
        self.dst_gt = dst_gt
        self.xcount = int(xcount) if xcount is not None else None
        self.ycount = int(ycount) if ycount is not None else None

        base = os.path.splitext(output or "source_masks.vrt")[0]
        self.output_dir = output_dir or f"{base}_temp_masks"

        os.makedirs(self.output_dir, exist_ok=True)

        if self.dst_gt is None:
            if not self.xcount or not self.ycount:
                self.xcount, self.ycount, self.dst_gt = region.geo_transform(
                    x_inc=self.res,
                    y_inc=self.res,
                    node="grid",
                )
            else:
                self.dst_gt = region.geo_transform_from_count(
                    x_count=self.xcount,
                    y_count=self.ycount,
                )
        else:
            if not self.xcount or not self.ycount:
                raise ValueError(
                    "MaskSet requires xcount/ycount when dst_gt is supplied"
                )

        self.transform = rasterio.Affine.from_gdal(*self.dst_gt)

        crs = (
            grid.crs
            if grid is not None
            else (getattr(region, "srs", "EPSG:4326") or "EPSG:4326")
        )

        self.profile = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": self.xcount,
            "height": self.ycount,
            "crs": rasterio.crs.CRS.from_user_input(crs) if crs else None,
            "transform": self.transform,
            "compress": "lzw",
            "nodata": 0,
            "tiled": True,
            "sparse_ok": True,
        }

        # dataset_id -> tif path
        self.masks = {}
        self._mask_keys = {}

    @classmethod
    def from_grid(cls, grid, output, **kwargs):
        # Avoid reconstructing a Region or altering the affine.
        return cls(
            None,
            grid.resolution[0],
            output,
            dst_gt=grid.transform.to_gdal(),
            xcount=grid.width,
            ycount=grid.height,
            grid=grid,
            **kwargs,
        )

    def _path(self, dataset_id):
        token = source_token(dataset_id)
        return os.path.join(self.output_dir, f"{token}_mask.tif")

    def _validate(self, path, dataset_id):
        with rasterio.open(path) as src:
            if src.width != self.xcount or src.height != self.ycount:
                return False

            if (
                src.transform != self.transform
                or src.crs != self.profile["crs"]
                or src.nodata != 0
            ):
                return False

            if src.count != 1 or src.dtypes[0] != "uint8":
                return False

            tags = src.tags()
            if tags.get(self.TYPE_TAG) != self.mask_type:
                return False

            if tags.get(self.SOURCE_TAG) != dataset_id:
                return False

        return True

    def register(self, dataset_id, *, description=None, tags=None):
        """Create or resume a source mask and return its path."""

        path = self._path(dataset_id)
        if path in self._mask_keys and self._mask_keys[path] != dataset_id:
            raise ValueError("Mask filename token collision")

        reuse = (
            self.resume and os.path.exists(path) and self._validate(path, dataset_id)
        )

        if not reuse:
            with rasterio.open(path, "w", **self.profile) as dst:
                if description:
                    dst.set_band_description(1, description)

                metadata = {}
                if tags:
                    metadata.update(
                        {
                            str(k): str(v)
                            for k, v in tags.items()
                            if v not in (None, "", "None", "Unknown")
                        }
                    )
                metadata[self.TYPE_TAG] = self.mask_type
                metadata[self.SOURCE_TAG] = dataset_id

                dst.update_tags(**metadata)

        self.masks[dataset_id] = path
        self._mask_keys[path] = dataset_id
        return path

    @staticmethod
    def update(path, window, mask):
        if mask is None or not np.any(mask):
            return

        with rasterio.open(path, "r+") as dst:
            data = dst.read(1, window=window)
            data[mask] = 1
            dst.write(data, 1, window=window)

    def clear_others(self, current_id, window, mask):
        """Clear pixels replaced by current_id from previously accepted masks."""

        if mask is None or not np.any(mask):
            return

        for dataset_id, path in self.masks.items():
            if dataset_id == current_id or not os.path.exists(path):
                continue

            with rasterio.open(path, "r+") as dst:
                data = dst.read(1, window=window)
                changed = (data != 0) & mask

                if np.any(changed):
                    data[changed] = 0
                    dst.write(data, 1, window=window)


def or_bitmask(path, window, coverage, bit):
    """OR one module/instance bit into a persisted coverage window."""
    if not bit or not np.any(coverage):
        return

    with rasterio.open(path, "r+") as dst:
        data = dst.read(1, window=window)
        data[coverage] |= bit
        dst.write(data, 1, window=window)
