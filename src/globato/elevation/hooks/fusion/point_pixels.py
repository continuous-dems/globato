"""
globato.elevation.hooks.point_pixels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetchez stream adapters for the shared elevation fusion library.
"""

from __future__ import annotations

import logging
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.windows import Window
from fetchez.entry import dataset_id
from fetchez.hooks import FetchHook
from fetchez.spatial import Region
from fetchez.utils import int_or, colorize, BOLD, format_dataset_id
from globato.elevation.fusion import (
    FusionGrid,
    FusionState,
    FinalizedFusion as FinalizedFusion,
    FUSION_BANDS,
    FUSION_BAND_MAP as FUSION_BAND_MAP,
    FUSION_STATE_DATATYPE,
    FUSION_STATE_VERSION,
    finalize_fusion_state as finalize_fusion_state,
    fusion_state_schema_errors as fusion_state_schema_errors,
)
from globato.elevation.fusion.pixels import (
    PointPixels as FusionPointPixels,
    PreparedPoints as PreparedPoints,
)

logger = logging.getLogger(__name__)


class PointPixels:
    """Compatibility adapter for the old PointPixels interface.

    Incoming data must provide ``x``, ``y`` and ``z``. ``w`` and ``u`` are
    optional and default to 1 and 0 respectively.

    The returned arrays are sufficient statistics. They are *not* finalized
    raster values. Every field is additive, making this state associative and
    therefore safe for chunking, caching, and later merging.
    """

    def __init__(
        self, src_region=None, x_size=None, y_size=None, dst_gt=None, **kwargs
    ):
        self.src_region = src_region
        self.x_size = int_or(x_size, 10)
        self.y_size = int_or(y_size, 10)
        self.dst_gt = dst_gt.to_gdal() if isinstance(dst_gt, Affine) else dst_gt

    @staticmethod
    def empty_state():
        return {name: None for name in FUSION_BANDS}

    def init_region_from_points(self, points):
        if self.src_region is None:
            self.src_region = Region.from_list(
                [
                    np.min(points["x"]),
                    np.max(points["x"]),
                    np.min(points["y"]),
                    np.max(points["y"]),
                ]
            )
        else:
            self.src_region = Region(*self.src_region)

        if not self.src_region.valid_p():
            # Preserve the existing behavior for degenerate one-point/line
            # regions, but keep it isolated from the accumulation math.
            self.src_region.buffer(2)
            if not self.src_region.valid_p():
                self.src_region.buffer(10)

        self.init_gt()

    def init_gt(self):
        if self.dst_gt is not None:
            return

        if self.src_region is not None:
            self.dst_gt = self.src_region.geo_transform_from_count(
                x_count=self.x_size,
                y_count=self.y_size,
            )

    def __call__(
        self,
        points,
        *,
        source_weight=1.0,
        source_uncertainty=0.0,
    ):
        return self.accumulate(
            points,
            source_weight=source_weight,
            source_uncertainty=source_uncertainty,
        )

    def _reducer(self, points):
        if points is None or len(points) == 0:
            return None
        if self.src_region is None and self.dst_gt is None:
            self.init_region_from_points(points)
        elif self.dst_gt is None:
            self.init_gt()
        if self.dst_gt is None:
            raise ValueError("Cannot determine legacy grid transform")
        crs = getattr(self.src_region, "srs", None)
        grid = FusionGrid(self.x_size, self.y_size, Affine.from_gdal(*self.dst_gt), crs)
        return FusionPointPixels(grid)

    def _prepare(self, points):
        reducer = self._reducer(points)
        return None if reducer is None else reducer.prepare(points)

    def count(self, points):
        reducer = self._reducer(points)
        if reducer is None:
            return None, None, None
        count, window = reducer.count(points)
        return (
            (count, window, self.dst_gt) if window is not None else (None, None, None)
        )

    def coverage(self, points):
        count, window, gt = self.count(points)
        return (count > 0, window, gt) if count is not None else (None, None, None)

    def accumulate(self, points, source_weight=1.0, source_uncertainty=0.0):
        reducer = self._reducer(points)
        if reducer is None:
            return None, None, None
        state, window = reducer.accumulate(points, source_weight, source_uncertainty)
        if state is None:
            return None, None, None
        return state.to_mapping(), window, self.dst_gt


def merge_fusion_states(*states):
    """Element-wise merge compatible FusionState dictionaries."""

    states = [state for state in states if state is not None]
    if not states:
        return PointPixels.empty_state()

    merged = {}
    for name in FUSION_BANDS:
        arrays = [state.get(name) for state in states if state.get(name) is not None]
        merged[name] = None if not arrays else np.add.reduce(arrays)
    return merged


class PixelsToPoints(FetchHook):
    """Finalize FusionState raster chunks into representative point records.

    This operation is intentionally lossy: count and higher-order sufficient
    statistics are collapsed into one representative point per populated cell.
    It must therefore not be used to restore a side-stack cache intended for
    exact accumulation parity.
    """

    name = "pixels2points"
    meta_stage = "stream"
    meta_category = "stream-transform"
    meta_aliases = ["pixels_to_points"]
    meta_desc = "Finalize fusion-state raster chunks into representative points."

    def _raster_to_xyz(self, raster_stream):
        profile = next(raster_stream, None)
        if profile is None:
            return
        datatype = profile.get("GLOBATO_DATATYPE")
        if datatype is not None and datatype != FUSION_STATE_DATATYPE:
            raise ValueError("pixels2points requires an accumulated FusionState")

        for window, buff_win, data, ndv, transform in raster_stream:
            if data.ndim != 3 or data.shape[0] != len(FUSION_BANDS):
                raise ValueError(
                    f"Expected {len(FUSION_BANDS)}-band FusionState; got {data.shape}"
                )

            yield from FusionState(data).finalize().dump(weight="sum")

    def run(self, entries):
        for mod, entry in entries:
            if self.is_raster_stream(entry):
                entry["stream"] = self._raster_to_xyz(entry["stream"])
                entry["stream_type"] = "point-stream"
                if entry.get("data_type") == "fusion-state":
                    entry.pop("data_type")
        return entries


class Point2PixelStream(FetchHook):
    """Convert a point stream into a raster stream of additive FusionState."""

    name = "points2pixels"
    meta_stage = "stream"
    meta_category = "stream-transform"
    meta_aliases = ["point2pixel", "points_to_pixel"]
    meta_desc = "Convert elevation points into associative Globato fusion state."

    def __init__(self, x_inc=None, y_inc=None, **kwargs):
        super().__init__(**kwargs)
        self.x_inc = x_inc
        self.y_inc = y_inc

    def _stream_wrapper(
        self,
        input_stream,
        entry=None,
        region=None,
        *,
        grid=None,
    ):
        count = 0
        entry = entry or {}

        if grid is None:
            if region is None:
                raise ValueError("points2pixels requires a target Region or FusionGrid")

            grid = FusionGrid.from_region(
                region,
                self.x_inc,
                self.y_inc,
            )

        entry_crs = entry.get("src_srs")

        entry_crs = entry.get("src_srs")

        if entry_crs and CRS.from_user_input(entry_crs) != grid.crs:
            raise ValueError(
                "Point stream CRS differs from the fusion grid CRS; "
                "add stream_reproject before accumulation"
                f"\nStream CRS: {entry_crs}"
                f"\nGrid CRS: {grid.crs}"
            )

        reducer = FusionPointPixels(grid)
        profile = grid.to_profile()
        # Stream metadata is carried in the profile by the existing protocol.
        profile.update(
            GLOBATO_DATATYPE=FUSION_STATE_DATATYPE,
            GLOBATO_FUSION_VERSION=FUSION_STATE_VERSION,
        )
        yield profile

        for chunk in input_stream:
            if chunk is None:
                continue
            count += len(chunk)
            state, srcwin = reducer.accumulate(chunk)
            if state is None:
                continue
            window = Window(*srcwin)
            chunk_transform = rasterio.windows.transform(window, grid.transform)
            yield window, window, state.data, None, chunk_transform

        logger.info(
            "Pixelated %s -> %s",
            format_dataset_id(dataset_id(entry)),
            colorize(f"{count:,}", BOLD) + " pts",
        )

    def run(self, entries):
        for mod, entry in entries:
            if self.is_point_stream(entry):
                entry["stream"] = self._stream_wrapper(
                    entry["stream"],
                    entry=entry,
                    region=getattr(mod, "region", None),
                )
                entry["stream_type"] = "raster-stream"
                entry["data_type"] = "fusion-state"
        return entries
