"""The local estuary cut requires a real marine outlet, not non-ocean cells."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from globato.bathy.science.river.science.estuary import (
    _outlet_side_estuary_mask,
    automatic_estuary_masks,
)


def test_automatic_estuary_requires_nearby_ocean(tmp_path):
    west, south = 325000, 4745000
    y = south + 405
    line = LineString([(west + 105, y), (west + 4695, y)])
    polygon = box(west + 95, y - 40, west + 4705, y + 40).union(
        box(west + 3000, y - 200, west + 4705, y + 200)
    )
    network = tmp_path / "network.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "edge_id": "1",
                "reach_id": "1",
                "profile_group_id": "1",
                "component_id": "1",
                "distance_to_outlet_from_m": line.length,
                "distance_to_outlet_to_m": 0.0,
                "nhdarea_supported": True,
            }
        ],
        geometry=[line],
        crs=32619,
    ).to_file(network, layer="linear_flows")
    gpd.GeoDataFrame(geometry=[polygon], crs=32619).to_file(
        network, layer="linear_polygons"
    )
    profile = dict(
        width=480,
        height=80,
        transform=from_origin(west, south + 800, 10, 10),
        crs="EPSG:32619",
    )
    channel = rasterize(
        [polygon],
        out_shape=(80, 480),
        transform=profile["transform"],
        all_touched=True,
    )
    for name, ocean_columns in (("near", slice(450, None)), ("far", slice(0, 10))):
        marine = np.zeros(channel.shape, dtype=bool)
        marine[:, ocean_columns] = True
        original = channel.astype(bool)
        cut, transition = automatic_estuary_masks(
            original,
            network,
            transform=profile["transform"],
            target_crs=profile["crs"],
            outlet_seed=marine,
        )
        if name == "near":
            assert cut.any()
            assert cut[39, 440] and not cut[39, 100]
            assert transition.any()
        else:
            assert not cut.any()
            assert not transition.any()
        assert not np.any(cut & transition)
        assert not np.any((cut | transition) & ~original)
        assert np.array_equal(original, channel.astype(bool))


@pytest.mark.parametrize("bypass", [False, True])
def test_estuary_cut_must_split_original_outlet_component(bypass):
    # A disconnected island cannot count as an upstream component. A side
    # channel around the cut must cause an error, not a nearly complete clip.
    channel = np.zeros((20, 40), dtype=bool)
    channel[8:13, 2:38] = True
    channel[16:19, 3:6] = True
    if bypass:
        channel[2:5, 5:35] = True
        channel[4:9, 5:8] = True
        channel[4:9, 32:35] = True
    flows = gpd.GeoDataFrame(
        {"edge_id": ["1"]},
        geometry=[LineString([(25, 95), (375, 95)])],
        crs=32619,
    )
    options = dict(
        channel=channel,
        transform=from_origin(0, 200, 10, 10),
        flows=flows,
        outlet_pixel=(10, 36),
        detection={"edge_id": "1", "x": 205.0, "y": 95.0},
        pixel_size_x_m=10.0,
        pixel_size_y_m=10.0,
    )
    if bypass:
        with pytest.raises(RuntimeError, match="failed_to_partition_channel"):
            _outlet_side_estuary_mask(**options)
    else:
        estuary = _outlet_side_estuary_mask(**options)
        assert estuary[10, 36] and not estuary[10, 5]
        assert not estuary[17, 4]


@pytest.mark.parametrize("kind", ["confined", "broad", "all_tidal", "short", "mixed"])
def test_mapped_tidal_channel_requires_confined_morphology(tmp_path, kind):
    """A tidal label is evidence, not a cut; broad and ambiguous areas stay out."""
    transform = from_origin(0, 800, 10, 10)
    line = LineString([(105, 405), (4695, 405)])
    channel_geom = box(95, 365, 4705, 445)
    if kind in ("broad", "mixed"):
        channel_geom = channel_geom.union(box(3000, 205, 4705, 605))
    channel = rasterize(
        [channel_geom], out_shape=(80, 480), transform=transform
    ).astype(bool)
    start = {"all_tidal": 0, "short": 4400, "mixed": 1800, "broad": 3000}.get(
        kind, 2400
    )
    mapped = channel & rasterize(
        [box(start, 0, 4800, 800)], out_shape=channel.shape, transform=transform
    ).astype(bool)
    network = tmp_path / "network.gpkg"
    gpd.GeoDataFrame(
        [
            {
                "edge_id": "1",
                "reach_id": "1",
                "profile_group_id": "1",
                "component_id": "1",
                "distance_to_outlet_from_m": line.length,
                "distance_to_outlet_to_m": 0.0,
                "nhdarea_supported": True,
            }
        ],
        geometry=[line],
        crs=32619,
    ).to_file(network, layer="linear_flows")
    clip, transition = automatic_estuary_masks(
        channel,
        network,
        transform=transform,
        target_crs="EPSG:32619",
        outlet_seed=np.zeros_like(channel),
        mapped_estuary=mapped,
    )
    assert not np.any(clip & ~channel)
    assert not np.any(clip & transition)
    if kind == "confined":
        assert not clip.any()
    elif kind == "mixed":
        assert clip[39, 450]
        assert not clip[39, 220]
    else:
        assert np.all(clip[mapped])
