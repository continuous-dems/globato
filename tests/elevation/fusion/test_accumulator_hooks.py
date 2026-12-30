"""Integration tests requiring the actual Fetchez/Globato runtime."""

import numpy as np
import pytest
from rasterio.windows import Window

pytest.importorskip("fetchez.hooks")
from fetchez.spatial import Region
from globato.elevation.fusion import (
    FusionGrid,
    FusionState,
    PointPixels,
    finalize_block,
)
from globato.elevation.hooks.fusion.multi_stack import MultiStackAccumulator
from globato.elevation.hooks.fusion.side_stack import (
    SideStackGenerate,
    validate_sidestack,
    _resolve_grid,
)


def test_legacy_accumulator_and_side_stack(tmp_path):
    region = Region.from_list([0, 2, 0, 2], srs="EPSG:4326")
    grid = FusionGrid.from_region(region, 1)
    x, y = grid.transform * (0.25, 0.25)
    points = np.array(
        [(x, y, 10.0, 1.0), (x, y, 20.0, 3.0)], dtype=[(n, "f8") for n in "xyzw"]
    )
    expected, win = PointPixels(grid).accumulate(points)
    state_path = tmp_path / "multi_state.tif"
    output = tmp_path / "multi.tif"
    a = MultiStackAccumulator(
        region, 1, 1, str(output), state_fn=str(state_path), resume=False
    )
    try:
        for chunk in (points[:1], points[1:]):
            result = a.update(chunk)
            assert result.accepted.any()
        np.testing.assert_array_equal(a.store.read(Window(*win)).data, expected.data)
        a.finalize(statistics=False)
    finally:
        a.close()
    import rasterio

    with rasterio.open(output) as src:
        np.testing.assert_array_equal(
            src.read(window=Window(*win)), finalize_block(expected)
        )
    # Exercise cache writer without depending on fetch/source registry.
    hook = SideStackGenerate(res=1)
    path = tmp_path / "side.tif"
    profile = grid.to_profile()
    records = []
    for chunk in (points[:1], points[1:]):
        local, local_win = PointPixels(grid).accumulate(chunk)
        window = Window(*local_win)
        records.append(
            (
                window,
                window,
                local.data,
                None,
                rasterio.windows.transform(window, grid.transform),
            )
        )
    identity_grid = _resolve_grid(region, 1, "EPSG:4326")
    entry = {"url": "https://example.com", "dst_fn": "example.xyz"}
    stream = hook._cache_stream(
        iter([profile, *records]),
        str(path),
        digest="test",
        grid=identity_grid,
        entry=entry,
    )
    next(stream)
    list(stream)
    assert validate_sidestack(str(path), identity_grid, "test")[0]
    np.testing.assert_array_equal(
        FusionState.from_dataset(path, Window(*win)).data, expected.data
    )
    # Abandoning a fresh writer must not publish a completed cache.
    partial = tmp_path / "partial.tif"
    stream = hook._cache_stream(
        iter([profile, *records]),
        str(partial),
        digest="test",
        grid=identity_grid,
        entry=entry,
    )
    next(stream)
    next(stream)
    stream.close()
    assert not partial.exists()
