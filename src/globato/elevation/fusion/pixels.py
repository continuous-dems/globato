"""
globato.elevation.fusion.pixels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Point-to-pixel additive accumulation on a fixed FusionGrid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fetchez.utils import float_or

from .grid import FusionGrid
from .state import FusionState


@dataclass(slots=True)
class PreparedPoints:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    w: np.ndarray
    u: np.ndarray

    pixel_x: np.ndarray
    pixel_y: np.ndarray

    local_x: np.ndarray
    local_y: np.ndarray
    flat_indices: np.ndarray

    window: tuple[int, int, int, int]
    shape: tuple[int, int]

    @property
    def count(self) -> int:
        return self.z.size

    @property
    def size(self) -> int:
        return self.z.size

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]

    @property
    def raster_size(self) -> int:
        return self.rows * self.cols


class PointPixels:
    """Reduce elevation points into an additive per-pixel FusionState.

    Incoming data must provide ``x``, ``y`` and ``z``. ``w`` and ``u`` are
    optional and default to 1 and 0 respectively.

    The returned FusionState contains sufficient statistics. They are *not* finalized
    raster values. Every field is additive, making this state associative and
    therefore safe for chunking, caching, and later merging, within floating-point tolerance.
    Each result covers the bounding pixel window of the input chunk; widely
    scattered points may span the entire grid.
    """

    def __init__(self, grid: FusionGrid):
        if not isinstance(grid, FusionGrid):
            raise TypeError("Expected a FusionGrid")

        self.grid = grid
        self._inverse = ~grid.transform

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

    def prepare(self, points) -> PreparedPoints | None:
        """Filter and index structured point records on the fixed grid."""
        if points is None or len(points) == 0:
            return None

        if hasattr(points, "to_records"):
            points = points.to_records(index=False)

        x = np.asarray(points["x"], dtype=np.float64)
        y = np.asarray(points["y"], dtype=np.float64)
        z = np.asarray(points["z"], dtype=np.float64)

        w = (
            np.asarray(points["w"], dtype=np.float64)
            if "w" in points.dtype.names
            else np.ones_like(z)
        )
        u = (
            np.asarray(points["u"], dtype=np.float64)
            if "u" in points.dtype.names
            else np.zeros_like(z)
        )

        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

        if not np.any(valid):
            return None

        x = x[valid]
        y = y[valid]
        z = z[valid]
        w = w[valid]
        u = u[valid]

        w[~np.isfinite(w)] = 1.0
        u[~np.isfinite(u)] = 0.0

        with np.errstate(over="ignore", invalid="ignore"):
            pixel_x_f, pixel_y_f = self._inverse * (x, y)

        inside = (
            (pixel_x_f >= 0)
            & (pixel_x_f < self.grid.width)
            & (pixel_y_f >= 0)
            & (pixel_y_f < self.grid.height)
        )

        if not np.any(inside):
            return None

        x = x[inside]
        y = y[inside]
        z = z[inside]
        w = w[inside]
        u = u[inside]
        pixel_x = np.floor(pixel_x_f[inside]).astype(np.int64)
        pixel_y = np.floor(pixel_y_f[inside]).astype(np.int64)

        min_x = int(pixel_x.min())
        max_x = int(pixel_x.max())
        min_y = int(pixel_y.min())
        max_y = int(pixel_y.max())

        cols = max_x - min_x + 1
        rows = max_y - min_y + 1

        local_x = pixel_x - min_x
        local_y = pixel_y - min_y

        flat_indices = local_y * cols + local_x

        return PreparedPoints(
            x=x,
            y=y,
            z=z,
            w=w,
            u=u,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            local_x=local_x,
            local_y=local_y,
            flat_indices=flat_indices,
            window=(min_x, min_y, cols, rows),
            shape=(rows, cols),
        )

    def count(self, points):
        """Return integer counts and their enclosing window, or (None, None)."""
        prepared = self.prepare(points)
        if prepared is None:
            return None, None

        rows, cols = prepared.shape

        count = np.bincount(
            prepared.flat_indices,
            minlength=rows * cols,
        ).reshape(prepared.shape)

        return count, prepared.window

    def coverage(self, points):
        """Return observed coverage and its enclosing window."""
        count, window = self.count(points)

        if count is None:
            return None, None

        return count > 0, window

    def accumulate(
        self,
        points,
        source_weight=1.0,
        source_uncertainty=0.0,
    ):
        """Return (FusionState, window), or (None, None) for no in-grid points.

        Window is (column offset, row offset, width, height) on self.grid.
        Inputs must already be expressed in the grid CRS.
        """
        prepared = self.prepare(points)
        if prepared is None:
            return None, None

        out = FusionState.zeros(prepared.shape)
        source_weight = float_or(source_weight, 1.0)
        source_uncertainty = float_or(source_uncertainty, 0.0)

        effective_w = prepared.w * source_weight
        effective_u2 = np.square(prepared.u) + source_uncertainty**2

        # Every statistic below is additive. Do not finalize here.
        out["count"][:] = (
            np.bincount(prepared.flat_indices, minlength=prepared.raster_size)
            .reshape(prepared.shape)
            .astype(np.float64)
        )
        out["weight_sum"][:] = np.bincount(
            prepared.flat_indices, weights=effective_w, minlength=prepared.raster_size
        ).reshape(prepared.shape)
        out["z_weighted_sum"][:] = np.bincount(
            prepared.flat_indices,
            weights=prepared.z * effective_w,
            minlength=prepared.raster_size,
        ).reshape(prepared.shape)
        out["z2_weighted_sum"][:] = np.bincount(
            prepared.flat_indices,
            weights=np.square(prepared.z) * effective_w,
            minlength=prepared.raster_size,
        ).reshape(prepared.shape)

        # For a weighted mean mu=sum(w_i*z_i)/sum(w_i), independent input
        # standard uncertainties propagate as:
        #     u(mu)^2 = sum((w_i*u_i)^2) / sum(w_i)^2
        # Store only the additive numerator here.
        out["weighted_uncertainty_sq"][:] = np.bincount(
            prepared.flat_indices,
            weights=np.square(effective_w) * effective_u2,
            minlength=prepared.raster_size,
        ).reshape(prepared.shape)

        out["x_weighted_sum"][:] = np.bincount(
            prepared.flat_indices,
            weights=prepared.x * effective_w,
            minlength=prepared.raster_size,
        ).reshape(prepared.shape)
        out["y_weighted_sum"][:] = np.bincount(
            prepared.flat_indices,
            weights=prepared.y * effective_w,
            minlength=prepared.raster_size,
        ).reshape(prepared.shape)

        return out, prepared.window

    def dump(self, points, *, source_weight=1.0, source_uncertainty=0.0, weight="mean"):
        """Yield representative points for this chunk only (lossy)."""
        state, _ = self.accumulate(points, source_weight, source_uncertainty)
        if state is not None:
            yield from state.finalize().dump(weight=weight)
