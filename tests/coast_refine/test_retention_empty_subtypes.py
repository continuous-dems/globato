"""Empty declared water subtypes must not require a GEOS overlay."""

from types import SimpleNamespace

import pyogrio
import pytest
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from globato.coast_refine import application, retention
from globato.coast_refine._science import raster_science
from globato.coast_refine._science.coastline_classify import polygon_water


@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_overlap_is_polygonal(empty_first):
    water = GeometryCollection([box(0, 0, 5, 5), LineString([(0, 0), (1, 1)])])
    empty = GeometryCollection()
    operands = (empty, water) if empty_first else (water, empty)
    result = retention._classified_water_overlap(*operands)
    assert isinstance(result, MultiPolygon)
    assert result.is_empty and result.is_valid


def test_nonempty_overlap_preserves_existing_intersection():
    ocean = box(-1, -1, 3, 3)
    water = GeometryCollection([box(1, 1, 4, 4), LineString([(1, 1), (2, 2)])])
    expected = polygon_water(ocean.intersection(water))
    result = retention._classified_water_overlap(ocean, water)
    assert result.equals(expected)
    assert result.is_valid and not result.is_empty


def test_publish_retention_without_declared_inland_water(monkeypatch, tmp_path):
    bounds = box(0, 0, 10, 10)
    water = box(0, 0, 5, 5)
    empty = GeometryCollection()
    for name, geometry in (
        ("coverage.gpkg", bounds),
        ("original_water.gpkg", water),
        ("science_vectors/refined_water.gpkg", water),
        ("anchor.gpkg", water),
    ):
        retention.write_polygon(tmp_path / name, geometry)

    monkeypatch.setattr(
        application, "declared_water_subtypes", lambda baseline: (water, empty)
    )
    monkeypatch.setattr(
        raster_science,
        "regional_water_components",
        lambda *args, **kwargs: (
            {"marine": water, "inland": MultiPolygon(), "unresolved": MultiPolygon()},
            {},
            None,
        ),
    )
    # Reproduce the unsafe operation independently of the installed GEOS version.
    intersection = BaseGeometry.intersection

    def reject_empty_subtype(self, other):
        assert self is not empty, "Empty subtype must not require a GEOS overlay"
        return intersection(self, other)

    monkeypatch.setattr(BaseGeometry, "intersection", reject_empty_subtype)
    baseline = SimpleNamespace(paths={"ocean_anchor": tmp_path / "anchor.gpkg"})
    retention.publish_retention(tmp_path, baseline, terrain=Polygon())

    inland = tmp_path / "retention_classified_inland_water.gpkg"
    info = pyogrio.read_info(inland, layer="mask")
    assert info["geometry_type"] == "MultiPolygon"
    assert info["features"] == 0
    assert retention.read_polygon(inland).is_empty
    assert retention.read_polygon(tmp_path / "retention_classified_ocean.gpkg").equals(
        water
    )
