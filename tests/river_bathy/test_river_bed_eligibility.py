import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from globato.bathy.science.river.science.source_preparation.authoritative_support import (
    materialize_prepared_authoritative_measurements,
)
from globato.bathy.science.shared.prepared import run_prepared
from test_prepared_river_source import _write_reach_inputs


@pytest.mark.parametrize("use_topology", [False, True], ids=["prepared", "osm"])
def test_bed_donors_are_screened_before_alignment(tmp_path, use_topology):
    source, domain, target = (
        tmp_path / f"{name}.tif" for name in ("source", "domain", "target")
    )
    profile = dict(
        driver="GTiff",
        crs="EPSG:32619",
        width=3,
        height=1,
        transform=from_origin(325000, 4745010, 10, 10),
    )
    with rasterio.open(
        source, "w", **profile, dtype="float32", count=2, nodata=-9999
    ) as ds:
        ds.write(np.array([[[6, 2, -9999]], [[9, 0.5, -9999]]], dtype="float32"))
        ds.set_band_description(2, "model_weight")
    with rasterio.open(domain, "w", **profile, dtype="uint8", count=1) as ds:
        ds.write(np.array([[int(use_topology), 1, 1]], dtype="uint8"), 1)
    topology = None
    if use_topology:
        # The coarse domain admits the first donor. Only the vector water
        # boundary distinguishes the dry and wet donors on the input grid.
        topology = tmp_path / "topology.geojson"
        gpd.GeoDataFrame(
            {"class": ["river"]},
            geometry=[box(325010, 4745000, 325034, 4745010)],
            crs=profile["crs"],
        ).to_crs("EPSG:4326").to_file(topology)
    # A shifted target cell may be eligible even when its nearest input
    # donor is dry. Keep the dry donor available to the bank measurement view.
    with rasterio.open(
        target,
        "w",
        **dict(
            profile,
            transform=from_origin(325004, 4745010, 10, 10),
        ),
        dtype="float32",
        count=1,
    ):
        pass
    all_obs, bed = (tmp_path / f"{name}.tif" for name in ("all", "bed"))
    materialize_prepared_authoritative_measurements(
        measured_values=source,
        template_path=target,
        authoritative_out_path=all_obs,
        support_mask_out_path=tmp_path / "support.tif",
        bed_output=bed,
        bed_domain_mask=domain,
        bed_osm_topology=topology,
    )
    with rasterio.open(bed) as ds:
        assert ds.read(1, masked=True).compressed().tolist() == [2.0]
        assert ds.read(2, masked=True).compressed().tolist() == [0.5]
    with rasterio.open(all_obs) as ds:
        assert ds.read(1, masked=True).compressed().tolist() == [6.0, 2.0]
        assert ds.read(2, masked=True).compressed().tolist() == [9.0, 0.5]


def test_bank_only_prepared_run_declines(tmp_path):
    request = _write_reach_inputs(tmp_path)
    source = tmp_path / "measured.tif"
    with rasterio.open(source, "r+") as ds:
        samples = ds.read()
        yy = ds.transform.f + (np.arange(ds.height) + 0.5) * ds.transform.e
        distance = np.abs(yy - 4745405)
        samples[:, distance < 20, :] = -9999
        samples[0, yy == 4745425, 12:148] = 6.0
        samples[1, yy == 4745425, 12:148] = 3.5
        ds.write(samples)
    before = source.read_bytes()
    with rasterio.open(tmp_path / "measured_mask.tif", "r+") as ds:
        ds.write((samples[0] != -9999).astype("uint8"), 1)
    with rasterio.open(tmp_path / "river.tif", "r+") as ds:
        wet = ds.read(1)
        wet[distance >= 15, :] = 0
        ds.write(wet, 1)
    result = run_prepared(
        inputs_file=request, out_dir=tmp_path / "result", cache_root=tmp_path / "cache"
    )
    assert result["status"] == "not_applicable"
    assert result["details"]["reason"] == "no_measured_river_bed_support"
    assert source.read_bytes() == before


def test_prepared_raster_requires_unscaled_values(tmp_path):
    request = _write_reach_inputs(tmp_path)
    with rasterio.open(tmp_path / "measured.tif", "r+") as ds:
        ds.scales = (0.5, 1.0)
    with pytest.raises(ValueError, match="must be unscaled"):
        run_prepared(
            inputs_file=request, out_dir=tmp_path / "out", cache_root=tmp_path / "cache"
        )


def test_science_cache_tracks_network_and_weight_roles(tmp_path):
    request = _write_reach_inputs(tmp_path)
    network = tmp_path / "network.gpkg"
    cache = tmp_path / "cache"
    for name in ("original", "network_changed", "weight_changed"):
        if name == "network_changed":
            edges = gpd.read_file(network, layer="graph_edges")
            for field in ("station_downstream_from_m", "station_downstream_to_m"):
                edges[field] += 500
            edges.to_file(network, layer="graph_edges")
        if name == "weight_changed":
            with rasterio.open(tmp_path / "measured.tif", "r+") as ds:
                ds.set_band_description(2, "unrelated")
        result = run_prepared(
            inputs_file=request, out_dir=tmp_path / name, cache_root=cache
        )
        assert (
            result["details"]["metrics"]["cache_stages"]["scientific_products"]
            == "BUILT"
        )
        if name == "weight_changed":
            science = result["details"]["metrics"]["scientific_outputs"][
                "river_science"
            ]
            bed = gpd.read_file(science, layer="measured_bed")
            assert set(bed["bed_model_weight"]) == {1.0}
