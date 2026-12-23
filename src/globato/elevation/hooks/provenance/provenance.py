#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.elevation.hooks.provenance.provenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generate bitmap data mask

:copyright: (c) 2016 - 2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

from __future__ import annotations

import os
import logging
import threading
import json
from pathlib import Path

import rasterio
from rasterio.windows import Window

from fetchez.hooks import FetchHook
from fetchez.utils import str2bool

from globato.utils import parse_increment
from globato.elevation.fusion import FusionGrid, PointPixels
from globato.elevation.provenance.storage import (
    MaskSet,
    source_token as source_token,
    or_bitmask,
)
from globato.elevation.provenance.metadata import module_details, source_id, source_tags
from globato.elevation.provenance.coverage import (
    fusion_coverage,
    side_stack_blocks,
    _horizontal_crs as _horizontal_crs,
)

logger = logging.getLogger(__name__)


class ProvenanceHook(FetchHook):
    """Generates a 'Provenance' mask raster.
    Each module is assigned a Bit ID. Pixel value = Bitmask of contributing modules.

    Usage:
      fetchez ... --hook provenance:res=1s,output=mask.tif

    With ``source_artifact`` (e.g. ``side-stack``), it runs at the collection
    stage and reads each entry's FusionState artifact instead of its point
    stream, so it works with side_stack + stack_combine and reflects any
    collection-stage filtering. ``res`` must match the side-stack resolution.
    ``group_by=instance_id`` assigns one bit to each named YAML declaration;
    ``module_id`` groups by Fetchez configuration instead of provider name.
    Both instance modes write an embedded and JSON bit legend.
    """

    name = "provenance"
    meta_stage = "stream"
    meta_category = "metadata"
    meta_desc = "Generate a dataset mask raster using Bit IDs."

    def __init__(
        self,
        res="1s",
        output="provenance.tif",
        source_artifact=None,
        group_by="module",
        **kwargs,
    ):
        super().__init__(**collection_stage(source_artifact, kwargs))
        self.res = parse_increment(res)
        self.output = output
        self.source_artifact = source_artifact
        self.group_by = str(group_by)
        if self.group_by not in {"module", "module_id", "instance_id"}:
            raise ValueError(
                "provenance group_by must be module, module_id or instance_id"
            )
        if self.group_by != "module" and source_artifact is None:
            raise ValueError(
                "Instance provenance requires collection-stage source_artifact"
            )
        self.groups = {}
        self._initialized = False
        self.lock = threading.Lock()

        # { 'srtm': 1, 'multibeam': 2, ... }
        self.module_bits = {}
        self.next_bit = 0

    def _init_raster(self, region):
        """Create the zero-filled UInt32 raster."""

        if self._initialized:
            return

        x_inc, y_inc = self.res, self.res
        self.xcount, self.ycount, self.dst_gt = region.geo_transform(
            x_inc=x_inc, y_inc=y_inc, node="grid"
        )
        self.transform = rasterio.Affine.from_gdal(*self.dst_gt)
        crs_val = getattr(region, "srs", "EPSG:4326") or "EPSG:4326"
        self.pixel_binner = PointPixels(
            FusionGrid(self.xcount, self.ycount, self.transform, crs_val)
        )
        self.crs = crs_val

        profile = {
            "driver": "GTiff",
            "dtype": "uint32",  # Supports up to 32 modules
            "count": 1,
            "width": self.xcount,
            "height": self.ycount,
            "crs": crs_val,
            "transform": self.transform,
            "compress": "lzw",
            "nodata": 0,
        }

        with rasterio.open(self.output, "w", **profile) as dst:
            dst.set_band_description(
                1,
                "Module_Instance_Bitmask"
                if self.group_by != "module"
                else "Module_Bitmask",
            )

        self.profile = profile
        self._initialized = True
        logger.debug(f"Initialized Provenance Mask: {self.output}")

    def _get_module_bit(self, mod_name):
        """Assign a unique bit (power of 2) to this module."""

        with self.lock:
            if mod_name not in self.module_bits:
                if self.next_bit > 31:
                    logger.warning("Provenance: >32 modules! Mask overflow.")
                    return 0

                bit_val = 1 << self.next_bit
                self.module_bits[mod_name] = bit_val
                self.next_bit += 1

                logger.info(
                    f"Provenance Map: {mod_name} -> Bit {self.next_bit} (Val {bit_val})"
                )

            return self.module_bits[mod_name]

    def _group_key(self, mod):
        if self.group_by == "module":
            return mod.name
        if self.group_by == "module_id":
            return mod.module_id()
        identity = getattr(mod, "instance_id", None)
        if identity is None:
            raise ValueError(
                "instance_id provenance needs modules compiled by a recipe with entry IDs"
            )
        return identity

    def run(self, entries):
        if self.group_by != "module":
            for mod, _ in entries:
                identity = self._group_key(mod)
                details = module_details(mod)
                self.groups[identity] = details
            if len(self.groups) > 32:
                raise ValueError(
                    "Instance provenance supports at most 32 module instances; use source_masks for more"
                )
            for identity in sorted(self.groups):
                self._get_module_bit(identity)
        if not self._initialized and entries:
            region = next(
                (mod.region for mod, _ in entries if getattr(mod, "region", None)), None
            )
            if region:
                self._init_raster(region)

        if self.source_artifact is not None:
            return self._run_side_stacks(entries)

        for mod, entry in entries:
            fusion = (
                self.is_raster_stream(entry)
                and entry.get("data_type") == "fusion-state"
            )
            if self.is_point_stream(entry) or fusion:
                stream = entry.get("stream")
                bit_val = self._get_module_bit(mod.name)
                entry["stream"] = self._intercept(stream, bit_val, fusion=fusion)

                entry.setdefault("artifacts", {})[self.name] = os.path.abspath(
                    self.output
                )

        return entries

    def _run_side_stacks(self, entries):
        """Collection stage: OR each module's bit where its side-stack has data."""

        if not self._initialized:
            return entries
        output = os.path.abspath(self.output)
        for mod, entry, path in side_stack_artifacts(entries, self.source_artifact):
            bit_val = self._get_module_bit(self._group_key(mod))
            for window, count, _ in side_stack_blocks(
                path,
                width=self.xcount,
                height=self.ycount,
                transform=self.transform,
                crs=self.crs,
            ):
                self._or_window(window, count > 0, bit_val)
            entry.setdefault("artifacts", {})[self.name] = output
            if self.group_by != "module":
                entry["artifacts"]["provenance_groups"] = output + ".json"
        return entries

    def _or_window(self, window, has_data, bit_val):
        with self.lock:
            or_bitmask(self.output, window, has_data, bit_val)

    def _intercept(self, stream, bit_val, *, fusion=False):
        """Pass-through stream to update mask."""
        if fusion:
            for chunk, window, coverage in fusion_coverage(stream, self.profile):
                if coverage is not None:
                    self._or_window(window, coverage, bit_val)
                yield chunk
            return
        for chunk in stream:
            self._update_mask(chunk, bit_val)
            yield chunk

    def _update_mask(self, points, bit_val):
        """Bin points and OR the bitmask into the raster."""

        if not self._initialized or len(points) == 0:
            return

        has_data, sub_win = self.pixel_binner.coverage(points)

        if has_data is None:
            return
        col_off, row_off, w, h = sub_win
        window = Window(col_off, row_off, w, h)

        # Bitwise OR to add this module's presence
        self._or_window(window, has_data, bit_val)

    def teardown(self):
        """Write the legend to metadata on exit."""

        if self._initialized:
            with rasterio.open(self.output, "r+") as dst:
                tags = {
                    f"MOD_{name}": str(bit) for name, bit in self.module_bits.items()
                }
                dst.update_tags(bidx=1, **tags)
                if self.group_by != "module":
                    legend = dict(
                        schema="globato_module_provenance/1",
                        group_by=self.group_by,
                        groups=[
                            dict(self.groups[key], bit=bit)
                            for key, bit in self.module_bits.items()
                        ],
                    )
                    dst.update_tags(bidx=1, GROUPS=json.dumps(legend, sort_keys=True))
            if self.group_by != "module":
                Path(str(self.output) + ".json").write_text(
                    json.dumps(legend, indent=2) + "\n"
                )
            logger.debug("Finalized Provenance Mask.")


# -- collection-stage inputs ----------------------------------------------
#
# With ``source_artifact`` set, the provenance hooks run at the collection
# stage and read each entry's FusionState raster (a side-stack, or a QC-adjusted
# one) instead of its stream. Coverage then reflects whatever collection-stage
# filtering produced that artifact, and the hooks work in side_stack +
# stack_combine recipes, where no point stream reaches them.


def collection_stage(source_artifact, kwargs):
    """Run at the collection stage when reading a side-stack artifact."""

    if source_artifact is None:
        return kwargs
    stage = kwargs.get("stage")
    if stage is not None and str(stage).lower() not in {"collection", "post"}:
        raise ValueError(
            "source_artifact reads side-stacks at the collection stage; "
            f"stage={stage!r} is not supported with it"
        )
    return dict(kwargs, stage="collection")


def side_stack_artifacts(entries, artifact):
    """(module, entry, path) for each entry's FusionState artifact, once each."""

    seen = set()
    missing = 0
    for mod, entry in entries:
        path = (entry.get("artifacts") or {}).get(artifact)
        if path is None:
            missing += 1
            continue
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"{artifact!r} artifact must be one raster filename")
        canonical = str(Path(path).resolve())
        key = (source_id(entry), canonical)
        if key in seen:
            continue
        seen.add(key)
        yield mod, entry, canonical
    if missing:
        logger.debug("%d entries have no %r artifact", missing, artifact)


class SourceMasks(FetchHook):
    """Record all valid source coverage observed before stack reduction.

    With ``source_artifact`` (e.g. ``side-stack``), it runs at the collection
    stage and records each entry's FusionState artifact coverage instead of its
    point stream, so it works with side_stack + stack_combine and reflects any
    collection-stage filtering. ``res`` must match the side-stack resolution.
    """

    name = "source-masks"
    meta_stage = "stream"
    meta_category = "metadata"
    meta_desc = "Record observed source coverage."
    meta_aliases = ["source_masks"]

    def __init__(
        self,
        res="1s",
        output_dir=None,
        output="source_masks.vrt",
        vector_output=None,
        resume=True,
        vector_max_size=2048,
        vector_simplify=0.0,
        qgis_style=True,
        qgis_style_field="SOURCE_ID",
        group_by=None,
        source_artifact=None,
        **kwargs,
    ):
        super().__init__(**collection_stage(source_artifact, kwargs))

        self.res = parse_increment(res)
        self.output = output
        self.source_artifact = source_artifact
        self.output_dir = output_dir
        self.vector_output = vector_output
        self.resume = str2bool(resume)
        self.vector_max_size = int(vector_max_size)
        self.vector_simplify = max(0.0, float(vector_simplify))
        self.qgis_style = str2bool(qgis_style)
        self.qgis_style_field = str(qgis_style_field)
        self.group_by = group_by

        self._masks = None

    def _init_masks(self, region):
        if self._masks:
            return

        self._masks = MaskSet(
            region,
            self.res,
            self.output,
            output_dir=self.output_dir,
            vector_output=self.vector_output,
            mask_type="SOURCE_MASK",
            resume=self.resume,
            vector_max_size=self.vector_max_size,
            vector_simplify=self.vector_simplify,
            qgis_style=self.qgis_style,
            qgis_style_field=self.qgis_style_field,
            group_by=self.group_by,
        )

    def run(self, entries):
        if not self._masks and entries:
            region = next(
                (mod.region for mod, _ in entries if getattr(mod, "region", None)),
                None,
            )

            if region:
                self._init_masks(region)

        if not self._masks:
            return entries

        if self.source_artifact is not None:
            return self._run_side_stacks(entries)

        for mod, entry in entries:
            fusion = (
                self.is_raster_stream(entry)
                and entry.get("data_type") == "fusion-state"
            )
            if not self.is_point_stream(entry) and not fusion:
                continue

            path = self._register(mod, entry)

            stream = entry.get("stream")
            entry["stream"] = self._intercept(
                stream,
                path,
                mod.region,
                fusion=fusion,
            )

            entry.setdefault("artifacts", {})[self.name] = path

        return entries

    def _register(self, mod, entry):
        dataset_id = source_id(entry)
        if entry.get("contribution_id"):
            from fetchez.entry import dataset_id as contribution_dataset_id

            dataset_id = contribution_dataset_id(entry)
        src_name = os.path.basename(entry.get("dst_fn", dataset_id))
        description = os.path.splitext(src_name)[0]
        if getattr(mod, "instance_id", None) is not None:
            description = f"{mod.instance_id}: {description}"
        return self._masks.register(
            dataset_id,
            description=description,
            tags=source_tags(mod, entry),
        )

    def _run_side_stacks(self, entries):
        """Collection stage: record where each entry's side-stack has data."""

        masks = self._masks
        for mod, entry, side_stack in side_stack_artifacts(
            entries, self.source_artifact
        ):
            path = self._register(mod, entry)
            for window, count, _ in side_stack_blocks(
                side_stack,
                width=masks.xcount,
                height=masks.ycount,
                transform=masks.transform,
                crs=masks.profile["crs"],
            ):
                MaskSet.update(path, window, count > 0)
            entry.setdefault("artifacts", {})[self.name] = path
        return entries

    def _intercept(self, stream, path, region, *, fusion=False):
        if fusion:
            for chunk, window, coverage in fusion_coverage(stream, self._masks.profile):
                if coverage is not None:
                    MaskSet.update(path, window, coverage)
                yield chunk
            return
        pixel_binner = PointPixels(FusionGrid.from_profile(self._masks.profile))

        for chunk in stream:
            has_data, sub_win = pixel_binner.coverage(chunk)

            if has_data is not None:
                col, row, width, height = sub_win
                window = Window(col, row, width, height)

                MaskSet.update(path, window, has_data)

            yield chunk

    def teardown(self):
        if self._masks:
            self._masks.finalize()
