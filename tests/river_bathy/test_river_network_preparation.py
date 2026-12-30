"""Tests for preparing a River network from local NHD layers."""

import geopandas as gpd
import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, box

from globato.bathy.science.river.science.source_preparation.river_network import (
    _projected_crs_for,
    _remove_tiny_retraces,
    nhd_network_layers,
)
from globato.bathy.science.shared.spatial import aoi_geometry


def test_nhd_polygon_support_keeps_topology_only_edges():
    flowlines = gpd.GeoDataFrame(
        {
            "NHDPlusID": [10, 20],
            "FromNode": [1, 2],
            "ToNode": [2, 3],
            "StreamOrde": [2, 2],
            "TerminalFl": [0, 1],
        },
        geometry=[
            LineString([(-71.04, 42.78), (-71.02, 42.78)]),
            LineString([(-71.02, 42.78), (-71.00, 42.78)]),
        ],
        crs=4326,
    )
    areas = gpd.GeoDataFrame(
        {" FType ": ["460", "445"]},
        geometry=[
            box(-71.045, 42.778, -71.021, 42.782),
            box(-71.019, 42.775, -70.997, 42.785),
        ],
        crs=4326,
    )
    layers = dict(
        nhd_network_layers(
            raw_flowlines=flowlines,
            raw_areas=areas,
            network_aoi="-71.05/-70.99/42.77/42.79",
            snap_m=30,
        )
    )
    edges = layers["graph_edges"]
    assert edges["nhdarea_supported"].tolist() == [True, False]
    assert edges["component_id"].nunique() == 1
    assert layers["nhdarea_clip"]["ftype"].tolist() == ["460"]
    assert layers["nhdarea_aoi"]["ftype"].tolist() == ["460", "445"]


def test_curved_network_preserves_nhd_junction():
    flowlines = gpd.GeoDataFrame(
        {
            "NHDPlusID": [10, 20, 30],
            "FromNode": [1, 3, 2],
            "ToNode": [2, 2, 4],
            "StreamOrde": [2, 1, 3],
            "TerminalFl": [0, 0, 1],
        },
        geometry=[
            LineString([(-71.045, 42.78), (-71.035, 42.782), (-71.025, 42.78)]),
            LineString([(-71.025, 42.79), (-71.025, 42.78)]),
            LineString([(-71.025, 42.78), (-71.005, 42.78)]),
        ],
        crs=4326,
    )
    areas = gpd.GeoDataFrame(
        {"FType": [460]},
        geometry=[flowlines.geometry.union_all().buffer(0.0006)],
        crs=4326,
    )
    edges = dict(
        nhd_network_layers(
            raw_flowlines=flowlines,
            raw_areas=areas,
            network_aoi="-71.05/-71.00/42.77/42.80",
            snap_m=30,
        )
    )["graph_edges"]
    assert edges["component_id"].nunique() == 1
    assert edges["nhdarea_supported"].all()
    assert set(zip(edges["from_node"], edges["to_node"], strict=True)) == {
        (1, 2),
        (3, 2),
        (2, 4),
    }
    assert edges["network_direction_valid"].all()


def test_clipped_reach_has_distinct_boundary_nodes(tmp_path):
    # A reach leaves the north side of the AOI and re-enters it. Its two
    # local pieces must not share the two original NHD node identifiers.
    line = LineString(
        [(-71.04, 42.78), (-71.04, 42.81), (-71.02, 42.81), (-71.02, 42.78)]
    )
    flowlines = gpd.GeoDataFrame(
        {"NHDPlusID": [10], "FromNode": [1], "ToNode": [2], "TerminalFl": [1]},
        geometry=[line],
        crs=4326,
    )
    areas = gpd.GeoDataFrame({"FType": [460]}, geometry=[line.buffer(0.0006)], crs=4326)
    edges = dict(
        nhd_network_layers(
            raw_flowlines=flowlines,
            raw_areas=areas,
            network_aoi="-71.05/-71.00/42.77/42.80",
            snap_m=30,
        )
    )["graph_edges"]
    assert len(edges) == 2
    assert edges["reach_id"].tolist() == [10, 10]
    assert edges["component_id"].nunique() == 2
    first = edges.loc[edges["from_node"] == 1].iloc[0]
    last = edges.loc[edges["to_node"] == 2].iloc[0]
    assert first["to_node"] < 0 and last["from_node"] < 0
    assert first["to_node"] != last["from_node"]
    assert not first["source_to_node_present"]
    assert not last["source_from_node_present"]
    assert first["terminal_flag"] == 0 and last["terminal_flag"] == 1
    assert edges["network_direction_valid"].all()
    # Preserve exact integer IDs across the actual prepared network format.
    path = tmp_path / "network.gpkg"
    edges.to_file(path, layer="graph_edges", driver="GPKG")
    written = gpd.read_file(path, layer="graph_edges")
    assert written["from_node"].tolist() == edges["from_node"].tolist()
    assert written["to_node"].tolist() == edges["to_node"].tolist()


def test_multipart_source_requires_unambiguous_direction():
    line = MultiLineString(
        [
            [(-71.04, 42.78), (-71.03, 42.78)],
            [(-71.03, 42.78), (-71.02, 42.78)],
        ]
    )
    flowlines = gpd.GeoDataFrame(
        {"NHDPlusID": [10], "FromNode": [1], "ToNode": [2]},
        geometry=[line],
        crs=4326,
    )
    areas = gpd.GeoDataFrame(
        {"FType": [460]},
        geometry=[box(-71.045, 42.777, -71.015, 42.783)],
        crs=4326,
    )
    options = dict(
        raw_flowlines=flowlines,
        raw_areas=areas,
        network_aoi="-71.05/-71.00/42.77/42.80",
        snap_m=30,
    )
    edges = dict(nhd_network_layers(**options))["graph_edges"]
    assert len(edges) == 1
    assert edges["from_node"].tolist() == [1]
    assert edges["to_node"].tolist() == [2]
    flowlines.loc[0, "geometry"] = MultiLineString(
        [
            [(-71.04, 42.78), (-71.035, 42.78)],
            [(-71.025, 42.78), (-71.02, 42.78)],
        ]
    )
    with pytest.raises(ValueError, match="unambiguous directed line"):
        nhd_network_layers(**options)


def test_network_projection_and_aoi_geometry():
    # The centre (not the southern bound) selects the hemisphere, including
    # equator crossings, UTM zone boundaries, and the eastern world edge.
    for aoi, expected in (
        ("-71.05/-71.00/42.77/42.80", "EPSG:32619"),
        ("-1/1/-2/4", "EPSG:32631"),
        ("-1/1/-4/2", "EPSG:32731"),
        ("179/180/-2/-1", "EPSG:32760"),
        ("-180/-179/1/2", "EPSG:32601"),
    ):
        assert _projected_crs_for(aoi) == expected

    aoi = "-71.05/-71.00/42.77/42.80"
    bounds = box(-71.05, 42.77, -71.00, 42.80)
    assert aoi_geometry(aoi, None).equals_exact(bounds, 0)
    assert aoi_geometry(aoi, "EPSG:4326").equals_exact(bounds, 0)
    assert aoi_geometry(aoi, "OGC:CRS84").equals_exact(bounds, 0)
    assert aoi_geometry(aoi, "EPSG:4269", src_crs="EPSG:4269").equals_exact(bounds, 0)
    expected = gpd.GeoSeries([bounds], crs=4326).to_crs(32619).iloc[0]
    assert aoi_geometry(aoi, "EPSG:32619").equals_exact(expected, 0)
    with pytest.raises(ValueError, match="Cannot parse AOI"):
        aoi_geometry("-71/-71/42/43", "EPSG:32619")


def test_missing_node_ids_use_unambiguous_endpoint_bins():
    flowlines = gpd.GeoDataFrame(
        {"FromNode": [1, None], "ToNode": [2, 3], "TerminalFl": [0, 1]},
        geometry=[
            LineString([(-71.04, 42.78), (-71.03, 42.78)]),
            LineString([(-71.03, 42.78), (-71.02, 42.78)]),
        ],
        crs=4326,
    )
    areas = gpd.GeoDataFrame(
        {"FType": [460]},
        geometry=[box(-71.045, 42.777, -71.015, 42.783)],
        crs=4326,
    )
    options = dict(
        raw_flowlines=flowlines,
        raw_areas=areas,
        network_aoi="-71.05/-71.00/42.77/42.80",
        snap_m=30,
    )
    edges = dict(nhd_network_layers(**options))["graph_edges"]
    assert edges["component_id"].nunique() == 1
    assert edges["from_node"].tolist() == [1, 2]
    assert edges["to_node"].tolist() == [2, 3]
    assert edges["source_from_node_present"].tolist() == [True, False]

    # A wholly geometric network still connects, without inventing source IDs.
    options["raw_flowlines"] = flowlines.drop(columns=["FromNode", "ToNode"])
    edges = dict(nhd_network_layers(**options))["graph_edges"]
    assert edges["component_id"].nunique() == 1
    assert edges["to_node"].iloc[0] == edges["from_node"].iloc[1]
    assert (edges["from_node"] < 0).all() and (edges["to_node"] < 0).all()

    # Two distinct authoritative IDs at the same junction are not merged.
    third = gpd.GeoDataFrame(
        {"FromNode": [4], "ToNode": [5], "TerminalFl": [0]},
        geometry=[LineString([(-71.03, 42.779), (-71.03, 42.78)])],
        crs=4326,
    )
    options["raw_flowlines"] = pd.concat([flowlines, third], ignore_index=True)
    with pytest.raises(ValueError, match="Ambiguous NHD endpoint"):
        nhd_network_layers(**options)


def test_self_intersecting_flowline_is_rejected_before_clipping():
    line = LineString(
        [(-71.04, 42.78), (-71.02, 42.79), (-71.04, 42.79), (-71.02, 42.78)]
    )
    flowlines = gpd.GeoDataFrame(
        {"FromNode": [1], "ToNode": [2]}, geometry=[line], crs=4326
    )
    areas = gpd.GeoDataFrame({"FType": [460]}, geometry=[line.buffer(0.0006)], crs=4326)
    with pytest.raises(ValueError, match="must not self-intersect"):
        nhd_network_layers(
            raw_flowlines=flowlines,
            raw_areas=areas,
            network_aoi="-71.05/-71.00/42.77/42.80",
            snap_m=30,
        )


def test_tiny_exact_retrace_preserves_reach_endpoints_and_connectivity():
    a, b = (-71.04, 42.78), (-71.04, 42.7800008)
    c, d = (-71.03, 42.78), (-71.02, 42.78)
    line = LineString([a, b, a, c])
    flowlines = gpd.GeoDataFrame(
        {"NHDPlusID": [10, 20], "FromNode": [1, 2], "ToNode": [2, 3]},
        geometry=[line, LineString([c, d])],
        crs=4326,
    )
    areas = gpd.GeoDataFrame(
        {"FType": [460]}, geometry=[box(-71.045, 42.777, -71.015, 42.783)], crs=4326
    )
    options = dict(
        raw_flowlines=flowlines,
        raw_areas=areas,
        network_aoi="-71.05/-71.00/42.77/42.80",
        snap_m=30,
    )
    actual = dict(nhd_network_layers(**options))["graph_edges"]
    assert not flowlines.geometry.iloc[0].is_simple
    flowlines.loc[0, "geometry"] = LineString([a, c])
    expected = dict(nhd_network_layers(**options))["graph_edges"]
    assert actual["from_node"].tolist() == [1, 2]
    assert actual["to_node"].tolist() == [2, 3]
    assert actual["component_id"].nunique() == 1
    pd.testing.assert_frame_equal(actual, expected)
    # A long out-and-back is not an innocuous coordinate spike.
    flowlines.loc[0, "geometry"] = LineString([a, (-71.04, 42.781), a, c])
    with pytest.raises(ValueError, match="must not self-intersect"):
        nhd_network_layers(**options)


@pytest.mark.parametrize("spike_m, repaired", [(0.5, True), (0.75, False)])
def test_tiny_retraces_respect_total_length_limit(spike_m, repaired):
    a, c, d = (400000, 4700000), (400002, 4700000), (400004, 4700000)
    b = (a[0], a[1] + spike_m)
    e = (c[0], c[1] + spike_m)
    line = LineString([a, b, a, c, e, c, d])
    transformer = Transformer.from_crs(32619, 32619, always_xy=True)
    result = _remove_tiny_retraces(line, transformer)
    expected = [a, c, d] if repaired else list(line.coords)
    assert list(result.coords) == expected
