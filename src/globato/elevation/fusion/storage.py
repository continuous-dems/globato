"""
globato.elevation.fusion.storage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Windowed GeoTIFF storage for the existing FusionState v1 format.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import os
import tempfile

import rasterio
from rasterio.windows import Window

from .grid import FusionGrid
from .schema import FUSION_STATE_BAND_MAP, FUSION_STATE_DATATYPE, FUSION_STATE_VERSION
from .state import FusionState
from .validation import validate_fusion_state


def checked_window(grid, window):
    if window is None:
        return Window(0, 0, grid.width, grid.height)

    x, y, w, h = window.flatten()
    if (
        any(int(v) != v for v in (x, y, w, h))
        or min(x, y) < 0
        or min(w, h) <= 0
        or x + w > grid.width
        or y + h > grid.height
    ):
        raise ValueError("Window must contain whole cells within grid")

    return window


class FusionStore:
    def __init__(self, dataset):
        self.dataset = dataset
        self.grid = FusionGrid.from_dataset(dataset)
        from .lineage import lineage_path

        self._lineage_attached = (
            bool(dataset.tags().get("GLOBATO_ARTIFACT_ID"))
            or lineage_path(Path(dataset.name).resolve()).exists()
        )
        from .recovery import checkpoint_path

        self._checkpoint = checkpoint_path(dataset.name)
        self._checkpoint_attached = self._checkpoint.exists()

    @classmethod
    def open(cls, path, mode="r", *, grid=None):
        if mode not in ("r", "r+"):
            raise ValueError("Expected r or r+ mode")

        src = rasterio.open(path, mode)
        try:
            validate_fusion_state(src, grid=grid)
            return cls(src)
        except BaseException:
            src.close()
            raise

    @classmethod
    def create(
        cls,
        path,
        grid,
        *,
        sparse=True,
        compress="lzw",
        block_size=256,
        tags=None,
        overwrite=False,
    ):
        from .recovery import invalidate_checkpoint
        from .lineage import IDENTITY_TAGS, lineage_path

        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(path)

        if block_size <= 0 or block_size % 16:
            raise ValueError("GeoTIFF block size must be a positive multiple of 16")

        profile = grid.to_profile()
        profile.update(
            tiled=True,
            blockxsize=block_size,
            blockysize=block_size,
            bigtiff="YES",
            interleave="band",
            sparse_ok=sparse,
        )
        if compress:
            profile.update(compress=compress)
            if compress.lower() in ("lzw", "deflate", "zstd"):
                profile.update(predictor=3)

        invalidate_checkpoint(path)
        with rasterio.open(path, "w", **profile) as dst:
            for name, index in FUSION_STATE_BAND_MAP.items():
                dst.set_band_description(index, name)

            dst.update_tags(
                **{
                    key: value
                    for key, value in (tags or {}).items()
                    if key not in IDENTITY_TAGS
                }
            )
            dst.update_tags(
                GLOBATO_DATATYPE=FUSION_STATE_DATATYPE,
                GLOBATO_FUSION_VERSION=str(FUSION_STATE_VERSION),
            )
            if not sparse:
                for _, window in dst.block_windows(1):
                    dst.write(
                        FusionState.zeros((int(window.height), int(window.width))).data,
                        window=window,
                    )

        lineage_path(path.resolve()).unlink(missing_ok=True)
        return cls.open(path, "r+")

    @property
    def tags(self):
        return self.dataset.tags()

    def windows(self):
        for _, window in self.dataset.block_windows(1):
            yield window

    def _window(self, window):
        return checked_window(self.grid, window)

    def read(self, window=None):
        return FusionState(self.dataset.read(window=self._window(window)))

    def write(self, state, window=None):
        window = self._window(window)
        if state.shape != (int(window.height), int(window.width)):
            raise ValueError("State shape must match write window")

        self._invalidate_checkpoint()
        if self._lineage_attached:
            from .lineage import IDENTITY_TAGS, lineage_path

            self.dataset.update_tags(**{key: "" for key in IDENTITY_TAGS})
            lineage_path(Path(self.dataset.name).resolve()).unlink(missing_ok=True)
            self._lineage_attached = False

        self.dataset.write(state.data, window=window)

    def _invalidate_checkpoint(self):
        if self._checkpoint_attached:
            from .recovery import invalidate_checkpoint

            invalidate_checkpoint(self.dataset.name)
            self._checkpoint_attached = False

    def update_tags(self, **tags):
        if {"GLOBATO_DATATYPE", "GLOBATO_FUSION_VERSION"} & tags.keys():
            raise ValueError("Schema tags are reserved")
        self._invalidate_checkpoint()
        self.dataset.update_tags(**tags)

    def close(self):
        self.dataset.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@contextmanager
def staged_output(path, *, overwrite=False):
    """Publish only after the writer closes; stage on the destination filesystem."""
    from .lineage import lineage_path, publish_lineage
    from .recovery import forget_checkpoint

    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)

    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tif", dir=path.parent)
    os.close(fd)
    try:
        yield Path(tmp)
        if overwrite:
            os.replace(tmp, path)
        else:
            # Atomic no-clobber publication on the same filesystem.
            os.link(tmp, path)

        publish_lineage(tmp, path)
        forget_checkpoint(path)
    finally:
        Path(tmp).unlink(missing_ok=True)
        lineage_path(tmp).unlink(missing_ok=True)
