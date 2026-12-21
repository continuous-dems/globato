"""
globato.elevation.provenance.tiers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Legacy tier-state backends (not authoritative for supercede).
"""

from __future__ import annotations

import os
import logging
import json
import threading

import numpy as np
import rasterio
from rasterio.windows import Window

from globato.elevation.fusion.schema import FUSION_BAND_MAP
from .storage import source_token

logger = logging.getLogger(__name__)


class StackTierStateBase:
    """Common stack-provenance tier semantics aligned to a FusionState grid.

    Disk storage uses one uint8 provenance-state raster per source.
    Pixel values encode the source’s highest stack weight tier at that location;
    they do not encode source identity. 0 means the source is absent,
    and positive values encode weight tiers. Because the state uses uint8,
    mixed stack provenance supports at most 254 configured weight thresholds
    (255 tier codes including the base tier).
    """

    TYPE_TAG = "GLOBATO_DATATYPE"
    STATE_TYPE = "STACK_PROVENANCE_STATE"
    SOURCE_TAG = "GLOBATO_SOURCE_ID"

    def __init__(self, fusion_state):
        self.fusion_state = os.path.abspath(fusion_state)

        with rasterio.open(self.fusion_state) as src:
            self.width = src.width
            self.height = src.height
            self.transform = src.transform
            self.crs = src.crs
            tags = src.tags()

        self.strategy = tags.get("GLOBATO_STACK_STRATEGY", "").lower()
        try:
            self.weight_tiers = np.sort(
                np.asarray(json.loads(tags["GLOBATO_WEIGHT_TIERS"]), dtype=np.float64)
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self.weight_tiers = np.asarray([], dtype=np.float64)

        if self.strategy == "mixed" and self.weight_tiers.size >= 255:
            raise ValueError(
                "stack_provenance supports at most 254 mixed weight thresholds "
                "when using uint8 tier state"
            )

    def encode(self, count, weight_sum):
        return tier_codes(count, weight_sum, self.strategy, self.weight_tiers)

    def build_winner_state(self, output_dir, *, compress=True):
        """Build a one-band UInt8 raster containing the final winning tier."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "_winning_tier.tif")

        profile = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": 0,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "bigtiff": "YES",
        }
        if compress:
            profile["compress"] = "lzw"

        with (
            rasterio.open(self.fusion_state) as src,
            rasterio.open(path, "w", **profile) as dst,
        ):
            dst.set_band_description(1, "Winning stack tier")
            dst.update_tags(
                **{
                    self.TYPE_TAG: "STACK_WINNING_TIER",
                    "GLOBATO_STACK_STRATEGY": self.strategy,
                    "GLOBATO_WEIGHT_TIERS": json.dumps(self.weight_tiers.tolist()),
                }
            )

            count_idx = FUSION_BAND_MAP["count"]
            weight_idx = FUSION_BAND_MAP["weight_sum"]

            for _, window in src.block_windows(count_idx):
                count = src.read(count_idx, window=window)
                weight_sum = src.read(weight_idx, window=window)
                dst.write(self.encode(count, weight_sum), 1, window=window)

        return path

    def register(self, dataset_id, *, description=None, tags=None):
        raise NotImplementedError

    def update(self, handle, window, codes):
        raise NotImplementedError

    def iter_sources(self):
        """Yield ``(dataset_id, description, tags, source)`` records."""
        raise NotImplementedError

    def iter_blocks(self, source):
        """Yield ``(window, source_code)`` for one registered source."""
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class DiskStackTierState(StackTierStateBase):
    """Persistent per-source UInt8 tier rasters with bounded memory use."""

    def __init__(self, fusion_state, output_dir, *, resume=True, compress=True):
        super().__init__(fusion_state)
        self.output_dir = os.path.abspath(output_dir)
        self.resume = bool(resume)
        self.compress = bool(compress)
        self.lock = threading.Lock()
        self.states = {}  # dataset_id -> path
        os.makedirs(self.output_dir, exist_ok=True)

        self.profile = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": 0,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "bigtiff": "YES",
        }
        if self.compress:
            self.profile["compress"] = "lzw"

        self._discover_existing()

    def _path(self, dataset_id):
        return os.path.join(
            self.output_dir,
            f"{source_token(dataset_id)}_stack_state.tif",
        )

    def _valid_existing(self, path, dataset_id):
        if not os.path.exists(path):
            return False

        with rasterio.open(path) as src:
            tags = src.tags()

            try:
                stored_tiers = np.asarray(
                    json.loads(tags.get("GLOBATO_WEIGHT_TIERS", "[]")),
                    dtype=np.float64,
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                return False

            return (
                src.width == self.width
                and src.height == self.height
                and src.transform == self.transform
                and src.crs == self.crs
                and src.count == 1
                and src.dtypes[0] == "uint8"
                and tags.get(self.TYPE_TAG) == self.STATE_TYPE
                and tags.get(self.SOURCE_TAG) == dataset_id
                and tags.get("GLOBATO_STACK_STRATEGY", "").lower() == self.strategy
                # and tags.get("GLOBATO_STORAGE") == "disk"
                and np.array_equal(stored_tiers, self.weight_tiers)
            )

    def _discover_existing(self):
        if not self.resume:
            return

        for name in os.listdir(self.output_dir):
            if not name.endswith("_stack_state.tif"):
                continue

            path = os.path.join(self.output_dir, name)

            try:
                with rasterio.open(path) as src:
                    tags = src.tags()
                    dataset_id = tags.get(self.SOURCE_TAG)

                if dataset_id and self._valid_existing(path, dataset_id):
                    self.states[dataset_id] = path

            except Exception as exc:
                logger.debug(
                    "[stack_provenance] ignoring invalid state %s: %s",
                    path,
                    exc,
                )

    def register(self, dataset_id, *, description=None, tags=None):
        path = self._path(dataset_id)

        if not (self.resume and self._valid_existing(path, dataset_id)):
            with rasterio.open(path, "w", **self.profile) as dst:
                if description:
                    dst.set_band_description(1, description)
                metadata = {
                    self.TYPE_TAG: self.STATE_TYPE,
                    self.SOURCE_TAG: dataset_id,
                    "GLOBATO_STACK_STRATEGY": self.strategy,
                    "GLOBATO_WEIGHT_TIERS": json.dumps(self.weight_tiers.tolist()),
                    "GLOBATO_STORAGE": "disk",
                }
                if tags:
                    metadata.update(
                        {
                            str(k): str(v)
                            for k, v in tags.items()
                            if v not in (None, "", "None", "Unknown")
                        }
                    )
                dst.update_tags(**metadata)

        self.states[dataset_id] = path
        return path

    def update(self, path, window, codes):
        if codes is None or not np.any(codes):
            return

        with self.lock:
            with rasterio.open(path, "r+") as dst:
                current = dst.read(1, window=window)
                np.maximum(current, codes, out=current)
                dst.write(current, 1, window=window)

    def iter_sources(self):
        for dataset_id, path in self.states.items():
            if not os.path.exists(path):
                continue

            with rasterio.open(path) as src:
                yield dataset_id, src.descriptions[0], src.tags(), path

    def iter_blocks(self, path):
        with rasterio.open(path) as src:
            for _, window in src.block_windows(1):
                yield window, src.read(1, window=window)

    def __len__(self):
        return len(self.states)


class MemoryStackTierState(StackTierStateBase):
    """Dense per-source UInt8 tier grids optimized for high-RAM systems."""

    def __init__(self, fusion_state):
        super().__init__(fusion_state)
        self.lock = threading.Lock()
        self.states = {}  # dataset_id -> {data, description, tags}

    def register(self, dataset_id, *, description=None, tags=None):
        if dataset_id not in self.states:
            metadata = {
                self.TYPE_TAG: self.STATE_TYPE,
                self.SOURCE_TAG: dataset_id,
                "GLOBATO_STACK_STRATEGY": self.strategy,
                "GLOBATO_WEIGHT_TIERS": json.dumps(self.weight_tiers.tolist()),
                "GLOBATO_STORAGE": "memory",
            }
            if tags:
                metadata.update(
                    {
                        str(k): str(v)
                        for k, v in tags.items()
                        if v not in (None, "", "None", "Unknown")
                    }
                )
            self.states[dataset_id] = {
                "data": np.zeros((self.height, self.width), dtype=np.uint8),
                "description": description,
                "tags": metadata,
            }
        return dataset_id

    def update(self, dataset_id, window, codes):
        if codes is None or not np.any(codes):
            return

        row0 = int(window.row_off)
        col0 = int(window.col_off)
        row1 = row0 + int(window.height)
        col1 = col0 + int(window.width)

        with self.lock:
            current = self.states[dataset_id]["data"][row0:row1, col0:col1]
            np.maximum(current, codes, out=current)

    def iter_sources(self):
        for dataset_id, state in self.states.items():
            yield dataset_id, state["description"], state["tags"], state["data"]

    def iter_blocks(self, data):
        block = 256
        for row0 in range(0, self.height, block):
            height = min(block, self.height - row0)
            for col0 in range(0, self.width, block):
                width = min(block, self.width - col0)
                window = Window(col0, row0, width, height)
                yield window, data[row0 : row0 + height, col0 : col0 + width]

    def __len__(self):
        return len(self.states)

    @property
    def bytes_used(self):
        return sum(state["data"].nbytes for state in self.states.values())


def tier_codes(count, weight_sum, strategy, tiers):
    valid = count > 0
    out = np.zeros(count.shape, dtype=np.uint8)
    if strategy in {"mean", "weighted_mean"}:
        out[valid] = 1
    elif strategy == "mixed":
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_weight = np.divide(
                weight_sum,
                count,
                out=np.zeros_like(weight_sum, dtype=np.float64),
                where=valid,
            )
        out[valid] = np.digitize(mean_weight[valid], tiers).astype(np.uint8) + 1
    return out


def surviving_tiers(source_code, winning_code, strategy):
    if strategy in {"mean", "weighted_mean"}:
        return source_code > 0

    return (source_code > 0) & (source_code == winning_code)


def materialize_tier_masks(tier_state, masks, winner_path):
    with rasterio.open(winner_path) as winners:
        for (
            dataset_id,
            description,
            tags,
            source,
        ) in tier_state.iter_sources():
            final_tags = {
                key: value
                for key, value in tags.items()
                if key not in {"GLOBATO_STORAGE"}
            }
            final_path = masks.register(
                dataset_id,
                description=description,
                tags=final_tags,
            )

            any_valid = False
            with rasterio.open(final_path, "r+") as dst:
                for window, source_code in tier_state.iter_blocks(source):
                    winning_code = winners.read(1, window=window)

                    keep = surviving_tiers(
                        source_code, winning_code, tier_state.strategy
                    )

                    if np.any(keep):
                        dst.write(keep.astype(np.uint8), 1, window=window)
                        any_valid = True

            if not any_valid and os.path.exists(final_path):
                os.remove(final_path)
