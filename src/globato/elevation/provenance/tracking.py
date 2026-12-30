"""
globato.elevation.provenance.tracking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Authoritative spatial membership from ordered reduction decisions.

A generation changes only on replacement. Old memberships are invalidated
without clearing every source raster. A tracker is single-build, not resumable.
"""

from pathlib import Path

import numpy as np
import rasterio

from .storage import source_token


class GenerationTracker:
    def __init__(self, grid, directory, *, storage="disk"):
        if storage not in ("disk", "memory"):
            raise ValueError("storage must be disk or memory")
        self.grid = grid
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise ValueError("Tracker requires an empty workspace")
        self.storage = storage
        self.sources = {}
        self.generation = self._create("generation.tif")
        self.failed = False

    def _create(self, name):
        if self.storage == "memory":
            return np.zeros(self.grid.shape, dtype=np.uint32)

        path = self.directory / name
        profile = self.grid.to_profile()
        profile.update(
            count=1,
            dtype="uint32",
            nodata=None,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            sparse_ok=True,
            compress="lzw",
            bigtiff="YES",
        )
        with rasterio.open(path, "w", **profile):
            pass

        return path

    @staticmethod
    def _read(handle, window):
        if isinstance(handle, np.ndarray):
            r, c = int(window.row_off), int(window.col_off)
            return handle[r : r + int(window.height), c : c + int(window.width)].copy()

        with rasterio.open(handle) as src:
            return src.read(1, window=window)

    @staticmethod
    def _write(handle, window, data):
        if isinstance(handle, np.ndarray):
            r, c = int(window.row_off), int(window.col_off)
            handle[r : r + int(window.height), c : c + int(window.width)] = data
        else:
            with rasterio.open(handle, "r+") as dst:
                dst.write(data, 1, window=window)

    def __call__(self, event):
        if self.failed:
            raise RuntimeError("Tracker failed; discard working state and tracker")

        try:
            self._apply(event)
        except BaseException:
            self.failed = True
            raise

    def _apply(self, event):
        from globato.elevation.fusion.storage import checked_window

        key = event.contribution_id
        if not isinstance(key, str) or not key:
            raise ValueError("Reduction event requires contribution identity")

        w = checked_window(self.grid, event.window)
        accepted, replaced = np.asarray(event.accepted), np.asarray(event.replaced)
        if (
            accepted.shape != (int(w.height), int(w.width))
            or replaced.shape != accepted.shape
            or accepted.dtype != bool
            or replaced.dtype != bool
            or np.any(replaced & ~accepted)
        ):
            raise ValueError("Invalid reduction masks")

        if not accepted.any():
            return

        generation = self._read(self.generation, w)
        advance = replaced | (accepted & (generation == 0))
        if np.any(generation[advance] == np.iinfo(np.uint32).max):
            raise OverflowError("Provenance generation exhausted")

        generation[advance] += 1
        if key not in self.sources:
            self.sources[key] = self._create(source_token(key, 32) + "_generation.tif")

        handle = self.sources[key]
        membership = self._read(handle, w)
        membership[accepted] = generation[accepted]
        if advance.any():
            self._write(self.generation, w, generation)

        self._write(handle, w, membership)

    def validate_target(self, target):
        """Check that every observed target cell has a recorded generation."""
        from globato.elevation.fusion import FusionStore

        if self.failed:
            raise RuntimeError("Cannot publish failed tracker")

        with FusionStore.open(target, grid=self.grid) as src:
            for window in src.windows():
                if not np.array_equal(
                    self._read(self.generation, window) > 0,
                    src.read(window).observation_mask(),
                ):
                    raise ValueError("Tracker coverage differs from target FusionState")

    def materialize(self, masks, *, metadata=None):
        if self.failed:
            raise RuntimeError("Cannot publish failed tracker")

        from globato.elevation.fusion import FusionGrid

        if self.grid.compatibility_errors(FusionGrid.from_profile(masks.profile)):
            raise ValueError("Mask grid differs from tracker")

        if masks.resume:
            raise ValueError("Materialization requires fresh masks (resume=False)")

        metadata = metadata or {}
        for key, handle in self.sources.items():
            details = metadata.get(key, {})
            path = masks.register(
                key, description=details.get("description"), tags=details.get("tags")
            )
            with rasterio.open(path, "r+") as dst:
                for _, window in dst.block_windows(1):
                    member = self._read(handle, window)
                    generation = self._read(self.generation, window)
                    keep = (member != 0) & (member == generation)
                    if keep.any():
                        dst.write(keep.astype("uint8"), 1, window=window)
        return masks
