"""Automatic River domain eligibility from classified local topology."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from globato.bathy.science.river.science.source_preparation.domain_masks import (
    _write_osm_water,
)
from globato.coast_refine.water_domain import topology_water_grids


@pytest.mark.parametrize("ocean_connected", [True, False])
def test_osm_water_selects_channel_components(tmp_path, ocean_connected):
    # Left river segment is isolated by an unknown gap; a land polygon
    # overlaps part of the right segment. Detached ocean does not establish
    # a coastal connection. In inland mode both NHD-supported wet components
    # remain distinct, without filling the gap.
    topology = tmp_path / "topology.geojson"
    geometries = [
        box(-71.008, 42, -71.006, 42.002),
        box(-71.005, 42, -71.002, 42.002),
        box(-71.004, 42, -71.003, 42.002),
        box(-71.002 if ocean_connected else -71.001, 42, -71, 42.002),
    ]
    gpd.GeoDataFrame(
        {"class": ["river", "river", "land", "ocean"]},
        geometry=geometries,
        crs=4269,
    ).to_file(topology)
    polygons = gpd.GeoDataFrame(geometry=[box(-71.008, 42, -71.0021, 42.002)], crs=4269)
    connected, marine = tmp_path / "connected.tif", tmp_path / "marine.tif"
    _write_osm_water(
        topology,
        "-71.008/-71.0/42.0/42.002",
        0.001,
        0,
        polygons=polygons,
        connected=connected,
        marine=marine,
    )
    expected = [0, 0, 0, 0, 0, 1, 1, 1] if ocean_connected else [1, 1, 0, 1, 0, 1, 0, 0]
    # Right segment occupies column 5; land veto removes column 4.
    with rasterio.open(connected) as ds:
        np.testing.assert_array_equal(ds.read(1), [expected] * 2)
    with rasterio.open(marine) as ds:
        np.testing.assert_array_equal(
            ds.read(1), [[0, 0, 0, 0, 0, 0, 1, 1] if ocean_connected else [0] * 8] * 2
        )
    # Existing Coast Mask users retain strict overlap rejection.
    with pytest.raises(ValueError, match="Overlapping water and land"):
        topology_water_grids(
            topology,
            (2, 8),
            from_origin(-71.008, 42.002, 0.001, 0.001),
            rasterio.crs.CRS.from_epsg(4269),
        )


def test_osm_water_requires_explicit_classification(tmp_path):
    topology = tmp_path / "unclassified.geojson"
    polygons = gpd.GeoDataFrame(geometry=[box(-71.008, 42, -71, 42.002)], crs=4269)
    polygons.to_file(topology)
    with pytest.raises(ValueError, match="classed"):
        _write_osm_water(
            topology,
            "-71.008/-71.0/42.0/42.002",
            0.001,
            0,
            polygons=polygons,
            connected=tmp_path / "connected.tif",
            marine=tmp_path / "marine.tif",
        )
