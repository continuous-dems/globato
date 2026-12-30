import json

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


def test_bank_only_prepared_depth_modes(tmp_path):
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
    config = json.loads(request.read_text())
    config["river"] = {"depth_mode": "measured"}
    request.write_text(json.dumps(config))
    result = run_prepared(
        inputs_file=request, out_dir=tmp_path / "result", cache_root=tmp_path / "cache"
    )
    assert result["status"] == "not_applicable"
    assert result["details"]["reason"] == "no_measured_river_bed_support"
    assert source.read_bytes() == before

    cache = tmp_path / "cache"
    for name, depth in (
        ("prior", 1.0),
        ("repeat", 1.0),
        ("different_prior", 2.0),
        ("fixed", 2.0),
    ):
        config.pop("river", None)
        if name == "different_prior":
            config["river"] = {"depth": depth}
        elif name == "fixed":
            config["river"] = {"depth": depth, "depth_mode": "fixed"}
        request.write_text(json.dumps(config))
        result = run_prepared(
            inputs_file=request, out_dir=tmp_path / name, cache_root=cache
        )
        assert result["status"] == "ready", result
        assert result["accepted_source"]["pixel_count"] > 0
        metrics = result["details"]["metrics"]
        assert metrics["measured_bed"]["finite_bed_count"] == 0
        assert metrics["observed_offsets"]["finite_count"] == 0
        assert metrics["modeled_offsets"]["global_observed_median_offset_m"] is None
        assert metrics["modeled_offsets"]["configured_depth_prior_used_m"] == depth
        assert metrics["modeled_offsets"]["depth_mode"] == (
            "fixed" if name == "fixed" else "auto"
        )
        assert metrics["cache_stages"]["scientific_products"] == (
            "HIT" if name == "repeat" else "BUILT"
        )
        science = metrics["scientific_outputs"]["river_science"]
        frame = gpd.read_file(science, layer="centerline_solution")
        assert set(frame["offset_source"]) == {
            "hydraulic_geometry_configured_prior_scaffold"
        }
        assert frame["observed_offset_m"].isna().all()
        np.testing.assert_allclose(frame["offset_modeled_m"], depth)
        np.testing.assert_allclose(
            frame["bed_backbone_raw_z_m"], frame["wse_proxy_z_m"] - depth
        )
        assert frame["river_surface_uncertainty_m"].isna().all()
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


def test_prepared_fixed_depth_ignores_measured_anchors(tmp_path):
    request = _write_reach_inputs(tmp_path)
    config = json.loads(request.read_text())
    source = tmp_path / "measured.tif"
    before = source.read_bytes()
    reports = {}
    for name, settings in (
        ("auto", {}),
        ("measured", {"depth_mode": "measured"}),
        ("fixed", {"depth": 3.0, "depth_mode": "fixed"}),
    ):
        config["river"] = settings
        request.write_text(json.dumps(config))
        report = run_prepared(
            inputs_file=request, out_dir=tmp_path / name, cache_root=tmp_path / "cache"
        )
        assert report["status"] == "ready", report
        metrics = report["details"]["metrics"]
        assert metrics["observed_offsets"]["finite_count"] > 0
        frame = gpd.read_file(
            metrics["scientific_outputs"]["river_science"], layer="centerline_solution"
        )
        if name == "fixed":
            assert metrics["modeled_offsets"]["configured_depth_prior_used_m"] == 3.0
            assert frame["observed_offset_m"].isna().all()
            assert frame["river_surface_uncertainty_m"].isna().all()
            np.testing.assert_allclose(frame["offset_modeled_m"], 3.0)
            np.testing.assert_allclose(
                frame["bed_backbone_raw_z_m"], frame["wse_proxy_z_m"] - 3.0
            )
        else:
            assert metrics["modeled_offsets"]["configured_depth_prior_used_m"] is None
            assert frame["observed_offset_m"].notna().any()
        reports[name] = report
        assert source.read_bytes() == before
    from globato.bathy.science.shared.identity import stable_raster_data_identity

    assert stable_raster_data_identity(
        reports["auto"]["accepted_source"]["elevation"]
    ) == stable_raster_data_identity(
        reports["measured"]["accepted_source"]["elevation"]
    )


def test_tidal_bed_donors_follow_domain_not_estuary_label(tmp_path):
    profile = dict(
        driver="GTiff",
        crs="EPSG:32619",
        width=4,
        height=1,
        transform=from_origin(325000, 4745010, 10, 10),
    )
    source, domain, target = (
        tmp_path / f"{name}.tif" for name in ("source", "domain", "target")
    )
    with rasterio.open(
        source, "w", **profile, dtype="float32", count=1, nodata=-9999
    ) as ds:
        ds.write(np.array([[1.0, 2.0, 3.0, 4.0]], dtype="float32"), 1)
    with rasterio.open(domain, "w", **profile, dtype="uint8", count=1) as ds:
        ds.write(np.array([[1, 0, 1, 1]], dtype="uint8"), 1)
    with rasterio.open(target, "w", **profile, dtype="float32", count=1):
        pass
    topology = tmp_path / "topology.geojson"
    gpd.GeoDataFrame(
        {"class": ["estuary", "ocean", "land"]},
        geometry=[
            box(325000, 4745000, 325020, 4745010),
            box(325020, 4745000, 325030, 4745010),
            box(325030, 4745000, 325040, 4745010),
        ],
        crs=32619,
    ).to_crs(4326).to_file(topology)
    bed = tmp_path / "bed.tif"
    materialize_prepared_authoritative_measurements(
        measured_values=source,
        template_path=target,
        authoritative_out_path=tmp_path / "all.tif",
        support_mask_out_path=tmp_path / "support.tif",
        bed_output=bed,
        bed_domain_mask=domain,
        bed_osm_topology=topology,
    )
    with rasterio.open(bed) as ds:
        assert ds.read(1, masked=True).compressed().tolist() == [1.0]
