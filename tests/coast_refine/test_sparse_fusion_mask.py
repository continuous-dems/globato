"""Sparse FusionState masking preserves strict native cell-centre retention."""

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import transform

from globato.coast_refine.grid_native_fusion import mask_fusion_state
from globato.coast_refine.selection import centre_selection

BANDS = (
    "z_weighted_sum",
    "count",
    "weight_sum",
    "z2_weighted_sum",
    "weighted_uncertainty_sq",
    "x_weighted_sum",
    "y_weighted_sum",
)


def _write_state(path, data, crs, affine):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=len(BANDS),
        dtype="float64",
        crs=crs,
        transform=affine,
        tiled=True,
        blockxsize=16,
        blockysize=16,
    ) as dst:
        dst.write(data)
        dst.descriptions = BANDS
        dst.update_tags(
            GLOBATO_DATATYPE="FUSION_STATE",
            COAST_MASK_GRID_ROLE="source_unfilled",
        )


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:32610"])
@pytest.mark.parametrize("population", ["sparse", "dense", "empty"])
def test_mask_tests_only_populated_centres(tmp_path, monkeypatch, crs, population):
    shape = (32, 32)
    # The sparse source has whole empty blocks, interior points, and edge ties.
    valid = np.zeros(shape, dtype=bool)
    valid[[0, 1, 3, 5, 7, 17, 19], [0, 1, 3, 5, 7, 1, 8]] = True
    if population == "dense":
        valid[:] = True
    elif population == "empty":
        valid[:] = False
    state = np.zeros((len(BANDS), *shape), dtype="float64")
    for index in range(len(BANDS)):
        state[index, valid] = index + 1 + np.arange(valid.sum()) / 8
    # Hole boundaries and an additional disjoint polygon exercise strict contains.
    keep = MultiPolygon(
        [
            Polygon(
                box(0.5, 16.5, 12.5, 31.5).exterior.coords,
                [box(3.5, 24.5, 7.5, 28.5).exterior.coords],
            ),
            box(0.25, 10, 12, 16),
        ]
    )
    affine = from_origin(0, 32, 1, 1)
    if crs == "EPSG:32610":
        affine = from_origin(500000, 4650000, 2, 2)
        keep = transform(
            lambda x, y: (500000 + 2 * np.asarray(x), 4649936 + 2 * np.asarray(y)),
            keep,
        )
        keep = transform(
            Transformer.from_crs(crs, 4326, always_xy=True).transform, keep
        )
    source, output = tmp_path / "source.tif", tmp_path / "masked.tif"
    _write_state(source, state, crs, affine)
    source_bytes = source.read_bytes()
    # Existing full-window selection is the reference, with a separate geometry
    # so that it cannot prepare the candidate's input ahead of time.
    expected = state.copy()
    with rasterio.open(source) as src:
        for _, window in src.block_windows(1):
            rows, cols = window.toslices()
            inside = centre_selection(src, shapely.from_wkb(keep.wkb), window)
            expected[:, rows, cols][:, ~inside] = 0
    if crs == "EPSG:4326" and population == "sparse":
        assert expected[1, 0, 0] == 0  # exterior boundary
        assert expected[1, 1, 1] > 0
        assert expected[1, 3, 3] == 0  # hole boundary
        assert expected[1, 5, 5] == 0  # hole interior
        assert expected[1, 17, 1] > 0  # second polygon

    calls = []
    original = shapely.contains_xy

    def observe(geometry, x, y):
        calls.append((np.size(x), shapely.is_prepared(geometry)))
        return original(geometry, x, y)

    monkeypatch.setattr(shapely, "contains_xy", observe)
    receipt = mask_fusion_state(source, output, keep, 4326, expected_bands=BANDS)
    with rasterio.open(output) as dst:
        actual = dst.read()
        np.testing.assert_array_equal(actual, expected)
        retained = expected[1] > 0
        assert actual[:, retained].tobytes() == expected[:, retained].tobytes()
        assert dst.transform == affine
        assert dst.crs.to_string() == crs
        assert dst.descriptions == BANDS
        assert dst.tags()["COAST_MASK_GRID_ROLE"] == "masked_fusion_state"
    assert source.read_bytes() == source_bytes
    assert receipt["counts"]["before_cells"] == int(valid.sum())
    assert receipt["counts"]["after_cells"] == int((expected[1] > 0).sum())
    assert receipt["counts"]["removed_cells"] == int(
        valid.sum() - (expected[1] > 0).sum()
    )
    assert receipt["counts"]["before_observations"] == float(state[1].sum())
    assert receipt["counts"]["after_observations"] == float(expected[1].sum())
    assert receipt["counts"]["removed_observations"] == float(
        state[1].sum() - expected[1].sum()
    )
    assert sum(size for size, _ in calls) == int(valid.sum())
    assert all(prepared for _, prepared in calls)
    assert len(calls) == sum(
        valid[y : y + 16, x : x + 16].any() for y in (0, 16) for x in (0, 16)
    )


def test_empty_cells_with_nonzero_statistics_are_still_rejected(tmp_path):
    state = np.zeros((len(BANDS), 16, 16), dtype="float64")
    state[0, 0, 0] = 1
    source, output = tmp_path / "source.tif", tmp_path / "masked.tif"
    _write_state(source, state, 4326, from_origin(0, 16, 1, 1))
    with pytest.raises(ValueError, match="Empty FusionState cells"):
        mask_fusion_state(source, output, box(0, 0, 16, 16), 4326, expected_bands=BANDS)
    assert not output.exists()
