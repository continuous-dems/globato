import numpy as np
import pytest
from rasterio.windows import Window, transform

pytest.importorskip("fetchez.hooks")
from fetchez.spatial import Region
from globato.elevation.fusion import FusionGrid, FusionState
from globato.elevation.fusion.pixels import PointPixels
from globato.elevation.hooks.fusion.point_pixels import (
    Point2PixelStream,
    PixelsToPoints,
    PointPixels as LegacyPointPixels,
)


def test_legacy_adapter_and_stream():
    region = Region.from_list([0, 2, 0, 2], srs="EPSG:4326")
    grid = FusionGrid.from_region(region, 1)
    x, y = grid.transform * (0.25, 0.25)
    points = np.array(
        [(x, y, 10, 1, 0), (x, y, 20, 3, 0)], dtype=[(n, "f8") for n in "xyzwu"]
    )
    expected, win = PointPixels(grid).accumulate(points)
    legacy = LegacyPointPixels(
        src_region=region, x_size=grid.width, y_size=grid.height, dst_gt=grid.transform
    )
    mapping, legacy_win, gt = legacy.accumulate(points)
    assert legacy_win == win
    assert gt == grid.transform.to_gdal()
    np.testing.assert_array_equal(FusionState.from_mapping(mapping).data, expected.data)
    hook = Point2PixelStream(x_inc=1, y_inc=1)
    stream = hook._stream_wrapper(
        iter([points[:0], points]),
        {"url": "http://noop", "src_srs": "EPSG:4326"},
        region,
    )
    profile = next(stream)
    assert FusionGrid.from_profile(profile) == grid
    window, buff, data, ndv, affine = next(stream)
    assert window == buff == Window(*win)
    assert affine == transform(window, grid.transform)
    assert ndv is None
    np.testing.assert_array_equal(data, expected.data)
    print(stream)
    assert list(stream) == []
    reverse = PixelsToPoints()
    result = list(
        reverse._raster_to_xyz(iter([profile, (window, buff, data, ndv, affine)]))
    )
    assert len(result) == 1
    np.testing.assert_allclose(result[0].z, [17.5])
    np.testing.assert_allclose(result[0].w, [4])
    with pytest.raises(ValueError, match="CRS"):
        list(hook._stream_wrapper(iter([points]), {"src_srs": "EPSG:3857"}, region))
    with pytest.raises(ValueError, match="FusionState"):
        list(reverse._raster_to_xyz(iter([{"GLOBATO_DATATYPE": "MULTI_STACK"}])))
