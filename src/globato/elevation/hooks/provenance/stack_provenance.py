#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Post-stack source provenance with interchangeable tier-state storage.

* ``source_masks`` records where a source produced valid parsed observations.
* ``multi_stack`` performs numerical FusionState reduction only.
* ``stack_provenance`` records enough per-source state to determine which
  sources are represented in the final stack, then materializes final masks at
  teardown.

For the ``mixed`` strategy the only per-source state required is the highest
weight tier seen at each pixel. Equal-tier inputs merge, and higher tiers
replace lower tiers, so a source survives exactly where its recorded tier
matches the final winning tier. State codes are UInt8; 0 means "source absent"
and tier N is stored as N+1.

Two storage backends are available:

* ``disk`` (default) persists one compact UInt8 tier raster per source dataset.
  Memory usage stays bounded, at the cost of temporary raster I/O.
* ``memory`` keeps one dense UInt8 tier grid per source in RAM. It avoids state
  raster I/O and is intended for high-throughput systems with ample memory.

Both backends implement the same tier semantics and share the same final mask
materialization path.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import rasterio
from rasterio.windows import Window

from fetchez.hooks import FetchHook
from fetchez.spatial import Region
from fetchez.utils import str2bool

from globato.elevation.fusion import FusionGrid, PointPixels, FUSION_BANDS
from .provenance import (
    MaskSet,
    collection_stage,
    side_stack_artifacts,
    side_stack_blocks,
    source_id,
    source_tags,
)
from globato.elevation.provenance.tiers import (
    DiskStackTierState,
    MemoryStackTierState,
    materialize_tier_masks,
)

logger = logging.getLogger(__name__)


class StackProvenance(FetchHook):
    """Materialize source masks representing data that survived ``multi_stack``.

    Place this hook immediately after ``multi_stack``. It observes the same
    pass-through stream and records UInt8 per-source tier state. ``storage=disk``
    persists that state in temporary rasters with bounded memory use;
    ``storage=memory`` keeps dense source grids in RAM for maximum throughput.
    Final masks are derived at teardown from the completed FusionState.

    ``mixed`` is the primary strategy. ``mean`` and ``weighted_mean`` are also
    supported because every valid source contribution survives those reducers.
    ``supercede`` is intentionally unsupported until reducer decisions can be
    emitted directly by ``multi_stack``; equal-weight replacement is order
    sensitive and cannot be reconstructed from tier state alone.

    With ``source_artifact`` (e.g. ``side-stack``), it runs at the collection
    stage after ``stack_combine`` and reads each entry's FusionState artifact
    instead of its stream, against ``stack_combine``'s ``fusion-state``. List it
    after ``stack_combine``, with the same ``source_artifact``.
    """

    name = "stack_provenance"
    meta_aliases = ["stack-provenance", "stack_masks", "stack-masks"]
    meta_stage = "stream"
    meta_category = "metadata"
    meta_desc = "Record sources represented in the final MultiStack."

    def __init__(
        self,
        output="stack_sources.vrt",
        output_dir=None,
        state_dir=None,
        vector_output=None,
        resume=True,
        compress_state=True,
        storage="disk",
        vector_max_size=2048,
        vector_simplify=0.0,
        qgis_style=True,
        qgis_style_field="SOURCE_ID",
        group_by=None,
        source_artifact=None,
        **kwargs,
    ):
        super().__init__(**collection_stage(source_artifact, kwargs))
        self.source_artifact = source_artifact
        self.output = output
        self.output_dir = output_dir
        self.state_dir = state_dir
        self.vector_output = vector_output
        self.resume = str2bool(resume)
        self.compress_state = str2bool(compress_state)
        self.storage = str(storage).strip().lower()
        if self.storage not in {"disk", "memory"}:
            raise ValueError("stack_provenance storage must be 'disk' or 'memory'")
        self.vector_max_size = int(vector_max_size)
        self.vector_simplify = max(0.0, float(vector_simplify))
        self.qgis_style = str2bool(qgis_style)
        self.qgis_style_field = str(qgis_style_field)
        self.group_by = group_by

        self._tier_state = None
        self._final_masks = None
        self._fusion_state = None
        self._binner = None
        self._region = None
        self._grid = None

    def _init(self, fusion_state):
        if self._tier_state is not None:
            if os.path.abspath(fusion_state) != self._fusion_state:
                raise ValueError("stack_provenance received multiple FusionState grids")
            return

        self._fusion_state = os.path.abspath(fusion_state)

        with rasterio.open(self._fusion_state) as src:
            bounds = src.bounds
            self._region = Region(bounds.left, bounds.right, bounds.bottom, bounds.top)
            if src.crs:
                self._region.srs = src.crs.to_string()
            width, height = src.width, src.height
            transform = src.transform
            self._grid = dict(
                width=width, height=height, transform=transform, crs=src.crs
            )

        base = os.path.splitext(self.output)[0]
        state_dir = self.state_dir or f"{base}_state"

        if self.storage == "memory":
            self._tier_state = MemoryStackTierState(self._fusion_state)
        else:
            self._tier_state = DiskStackTierState(
                self._fusion_state,
                state_dir,
                resume=self.resume,
                compress=self.compress_state,
            )

        if self._tier_state.strategy == "supercede":
            logger.warning(
                "[%s] supercede cannot be reconstructed from tier state; "
                "no stack-provenance masks will be generated",
                self.name,
            )
        elif self._tier_state.strategy not in {"mixed", "mean", "weighted_mean"}:
            logger.warning(
                "[%s] unsupported stack strategy %r",
                self.name,
                self._tier_state.strategy,
            )

        self._final_masks = MaskSet.from_grid(
            FusionGrid.from_profile(self._grid),
            self.output,
            output_dir=self.output_dir,
            vector_output=self.vector_output,
            mask_type="STACK_MASK",
            resume=False,
            vector_max_size=self.vector_max_size,
            vector_simplify=self.vector_simplify,
            qgis_style=self.qgis_style,
            qgis_style_field=self.qgis_style_field,
            group_by=self.group_by,
        )

        self._binner = PointPixels(FusionGrid.from_profile(self._grid))

    def _register(self, mod, entry):
        dataset_id = source_id(entry)
        src_name = os.path.basename(entry.get("dst_fn", dataset_id))
        state_handle = self._tier_state.register(
            dataset_id,
            description=os.path.splitext(src_name)[0],
            tags=source_tags(mod, entry, resolution=False),
        )
        if self.storage == "disk":
            entry.setdefault("artifacts", {})["stack-provenance-state"] = state_handle
        return state_handle

    def _run_side_stacks(self, entries):
        """Collection stage: record each side-stack's tiers against the final stack."""

        for mod, entry, path in side_stack_artifacts(entries, self.source_artifact):
            fusion_state = entry.get("artifacts", {}).get("fusion-state")
            if not fusion_state:
                raise ValueError(
                    f"{self.name} with source_artifact needs stack_combine's "
                    "fusion-state; list it after stack_combine"
                )
            self._init(fusion_state)
            if self._tier_state.strategy == "supercede":
                continue
            state_handle = self._register(mod, entry)
            for window, count, weight_sum in side_stack_blocks(path, **self._grid):
                self._record_state(
                    state_handle, dict(count=count, weight_sum=weight_sum), window
                )
        return entries

    def run(self, entries):
        if self.source_artifact is not None:
            return self._run_side_stacks(entries)

        for mod, entry in entries:
            fusion_state = entry.get("artifacts", {}).get("fusion-state")
            stream = entry.get("stream")
            if not fusion_state or stream is None:
                continue

            self._init(fusion_state)
            if self._tier_state.strategy == "supercede":
                continue

            state_handle = self._register(mod, entry)
            entry["stream"] = self._intercept(stream, state_handle)

        return entries

    def _record_state(self, path, state, window):
        count = np.asarray(state["count"])
        weight_sum = np.asarray(state["weight_sum"])
        codes = self._tier_state.encode(count, weight_sum)
        self._tier_state.update(path, window, codes)

    def _intercept(self, stream, state_path):
        for chunk in stream:
            if (
                isinstance(chunk, np.ndarray)
                and chunk.dtype.names
                and "z" in chunk.dtype.names
            ):
                state, sub_win = self._binner.accumulate(chunk)
                if sub_win is not None and state["count"] is not None:
                    col, row, width, height = sub_win
                    self._record_state(
                        state_path,
                        state,
                        Window(col, row, width, height),
                    )

            elif (
                isinstance(chunk, tuple)
                and len(chunk) >= 3
                and isinstance(chunk[2], np.ndarray)
                and chunk[2].ndim == 3
                and chunk[2].shape[0] == len(FUSION_BANDS)
            ):
                data = chunk[2]
                state = {name: data[index] for index, name in enumerate(FUSION_BANDS)}
                self._record_state(state_path, state, chunk[0])

            yield chunk

    def _materialize_masks(self, winner_path):
        return materialize_tier_masks(self._tier_state, self._final_masks, winner_path)

    def teardown(self):
        if self._tier_state is None or len(self._tier_state) == 0:
            return

        if self._tier_state.strategy == "supercede":
            return

        base = os.path.splitext(self.output)[0]
        state_dir = self.state_dir or f"{base}_state"
        winner_path = self._tier_state.build_winner_state(
            state_dir,
            compress=self.compress_state,
        )
        self._materialize_masks(winner_path)
        self._final_masks.finalize()

        logger.info(
            "[%s] finalized %d stack-provenance source states (%s storage) -> %s",
            self.name,
            len(self._tier_state),
            self.storage,
            self.output,
        )

        if self.storage == "memory":
            logger.info(
                "[%s] memory provenance state used %.1f MiB",
                self.name,
                self._tier_state.bytes_used / (1024 * 1024),
            )
