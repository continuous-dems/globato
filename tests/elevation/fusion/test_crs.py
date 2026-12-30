import pytest
from globato.elevation.fusion.grid import FusionGrid


@pytest.mark.parametrize(
    "target_crs",
    [
        "EPSG:32619",
        "EPSG:32619+5703",
        "EPSG:32619+3855",
    ],
)
def test_horizontal_region_with_explicit_grid_crs(target_crs):
    from fetchez.spatial import Region
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    region = Region(
        325000,
        325020,
        4745000,
        4745020,
        srs="EPSG:32619",
    )

    grid = FusionGrid.from_region(
        region,
        10,
        10,
        crs=target_crs,
    )

    assert grid.crs == CRS.from_user_input(target_crs)
    assert grid.width == 2
    assert grid.height == 2
    assert grid.transform == from_origin(325000, 4745020, 10, 10)

    # The original Region must remain unchanged.
    assert CRS.from_user_input(region.srs) == CRS.from_epsg(32619)

    # Serialized grids must preserve the complete spatial contract.
    assert FusionGrid.from_dict(grid.to_dict()) == grid
