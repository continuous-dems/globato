"""Preparation and application must agree on transformed raster edges."""

from types import SimpleNamespace

import geopandas as gpd
import pytest
from shapely.geometry import box, MultiPolygon

from fetchez.spatial import Region
from globato.coast_refine.artifact import MaskArtifact, _covers_without_roundoff
from globato.coast_refine.geometry_crs import transform_bounds_polygon
from globato.coast_refine.provenance import preparation_scope_with_tier_support


def test_prepared_support_covers_densified_projected_region():
    # A projected rectangle has curved edges in geographic coordinates.
    # Use a local UTM fixture so this does not depend on optional datum grids.
    crs = "EPSG:32611"
    bounds = (350000, 3700000, 351000, 3701000)
    native = box(*bounds)
    declared = gpd.GeoSeries([native], crs=crs).to_crs(4326).iloc[0]
    region = Region(bounds[0], bounds[2], bounds[1], bounds[3], srs=crs)
    artifact = MaskArtifact.__new__(MaskArtifact)
    requested = artifact.scope_for(SimpleNamespace(region=region))
    artifact.aoi = preparation_scope_with_tier_support(declared, bounds, crs)
    # A padded classification grid already covers the request; only the
    # prepared geographic AOI was deficient before the fix.
    artifact._coverage_crs = crs
    artifact._native_coverage = native.buffer(10, join_style=2)
    artifact._classes = {
        "retention_marine_water": MultiPolygon(),
        "structures": MultiPolygon(),
    }
    assert artifact._coverage_covers(requested)
    assert _covers_without_roundoff(artifact.aoi, requested)
    assert artifact.keep_geometry("ocean_connected", requested).equals(requested)

    # Keep both independent coverage gates: native grid and prepared AOI.
    outside = artifact.scope_for(
        SimpleNamespace(region=Region(350000, 351005, 3700000, 3701000, srs=crs))
    )
    assert artifact._coverage_covers(outside)
    with pytest.raises(ValueError, match="exceeds prepared AOI"):
        artifact.keep_geometry("ocean_connected", outside)
    artifact._native_coverage = box(350000, 3700000, 350900, 3701000)
    with pytest.raises(ValueError, match="validated classification coverage"):
        artifact.keep_geometry("ocean_connected", requested)


def test_preparation_contains_socal_region_and_compound_grid_support():
    # Actual buffered SoCal bounds and padded classification extent from the
    # field failure. The local PROJ environment may select a different NAD83
    # transformation, so the independent projected fixture above is the
    # deterministic before/after regression.
    region = Region(
        -118.76249999875,
        -118.48750000125,
        33.98750000125,
        34.26249999875,
        srs="EPSG:4269",
    )
    bounds = (region.xmin, region.ymin, region.xmax, region.ymax)
    grid_bounds = (
        -118.76253086294444,
        33.98743829786111,
        -118.48743829786112,
        34.262530862944445,
    )
    artifact = MaskArtifact.__new__(MaskArtifact)
    requested = artifact.scope_for(SimpleNamespace(region=region))
    declared = transform_bounds_polygon(bounds, region.srs)
    support = transform_bounds_polygon(grid_bounds, "EPSG:5498")
    artifact.aoi = preparation_scope_with_tier_support(
        declared, grid_bounds, "EPSG:5498"
    )
    assert artifact.aoi.covers(requested)
    assert artifact.aoi.covers(support)
    assert support.equals(transform_bounds_polygon(grid_bounds, "EPSG:4269"))
