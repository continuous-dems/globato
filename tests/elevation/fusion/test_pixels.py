"""Regression tests for the observation-to-FusionState boundary."""

import numpy as np
import pytest
from rasterio import Affine
from rasterio.windows import Window

from globato.elevation.fusion import FusionGrid, FusionState, PointPixels, FusionStore


def points(rows, names="x y z w u"):
    return np.array(rows, dtype=[(name, "f8") for name in names.split()])


@pytest.fixture
def grid():
    return FusionGrid(8, 6, Affine(2, 0, 0, 0, -1, 0), "EPSG:26910")


def test_weighted_statistics(grid):
    p = points([(2.5, -1.25, 10, 2, 3), (3.5, -1.75, 20, 1, 4)])
    original = p.copy()
    state, window = PointPixels(grid)(p, source_weight=2, source_uncertainty=4)
    assert isinstance(state, FusionState)
    assert window == (1, 1, 1, 1)
    assert state.data.dtype == np.float64
    np.testing.assert_array_equal(state.data[:, 0, 0], [80, 2, 6, 1200, 528, 17, -8.5])
    stats = state.finalize()
    np.testing.assert_allclose(stats.z, 80 / 6)
    np.testing.assert_allclose(stats.uncertainty, np.sqrt(528) / 6)
    np.testing.assert_array_equal(p, original)


def test_defaults_and_invalid_points(grid):
    p = points(
        [
            (2.5, -1.25, 10, np.nan, np.inf),
            (2.5, -1.25, 20, 0, 2),
            (np.nan, -1, 3, 1, 0),
            (2, -1, np.inf, 1, 0),
            (1e300, -1, 3, 1, 0),
        ]
    )
    state, window = PointPixels(grid).accumulate(p)
    assert window == (1, 1, 1, 1)
    np.testing.assert_array_equal(state.data[:, 0, 0], [10, 2, 1, 100, 0, 2.5, -1.25])
    assert np.isnan(p["w"][0])
    state, _ = PointPixels(grid).accumulate(points([(2.5, -1.25, 10)], "x y z"))
    assert state["weight_sum"][0, 0] == 1
    assert state["weighted_uncertainty_sq"][0, 0] == 0


@pytest.mark.parametrize(
    "p",
    [
        None,
        points([], "x y z"),
        points([(-1, -1, 0)], "x y z"),
        points([(0, 0, np.nan)], "x y z"),
    ],
)
def test_empty(grid, p):
    binner = PointPixels(grid)
    assert binner.prepare(p) is None
    assert binner.accumulate(p) == (None, None)
    assert binner.count(p) == (None, None)
    assert binner.coverage(p) == (None, None)


def test_boundaries(grid):
    p = points(
        [
            (0, 0, 1),
            (2, -1, 1),
            (np.nextafter(2.0, 0.0), np.nextafter(-1.0, 0.0), 1),
            (np.nextafter(2.0, np.inf), np.nextafter(-1.0, -np.inf), 1),
            (16, -1, 1),
            (2, -6, 1),
            (-1, 0, 1),
        ],
        "x y z",
    )
    binner = PointPixels(grid)
    prepared = binner.prepare(p)
    np.testing.assert_array_equal(prepared.pixel_x, [0, 1, 0, 1])
    np.testing.assert_array_equal(prepared.pixel_y, [0, 1, 0, 1])
    count, window = binner.count(p)
    assert window == (0, 0, 2, 2)
    np.testing.assert_array_equal(count, [[2, 0], [0, 2]])
    mask, mask_window = binner.coverage(p)
    assert mask_window == window
    np.testing.assert_array_equal(mask, count > 0)


def test_chunked_storage(tmp_path, grid):
    p = points(
        [
            (2.5, -1.25, 10, 2, 3),
            (8.5, -3.75, -20, 1, 4),
            (2.5, -1.25, 40, 5, 2),
            (4.5, -2.25, 1, 0, 1),
        ]
    )
    binner = PointPixels(grid)
    full, bounds = binner.accumulate(p)
    path = tmp_path / "points.tif"
    with FusionStore.create(path, grid) as dst:
        for chunk in (p[:2], p[2:]):
            state, bounds_chunk = binner.accumulate(chunk)
            window = Window(*bounds_chunk)
            dst.write(dst.read(window).add(state), window)
        np.testing.assert_array_equal(dst.read(Window(*bounds)).data, full.data)
        assert dst.read().shape == grid.shape


def test_grid_is_fixed(grid):
    binner = PointPixels(grid)
    _, a = binner.accumulate(points([(0.5, -0.25, 1)], "x y z"))
    _, b = binner.accumulate(points([(10.5, -4.25, 1)], "x y z"))
    assert a == (0, 0, 1, 1)
    assert b == (5, 4, 1, 1)
    assert binner.grid is grid
