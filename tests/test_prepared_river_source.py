import json

import geopandas as gpd
import numpy as np
import pytest
from pyproj import Transformer
import rasterio
from shapely.geometry import LineString, box

from click.testing import CliRunner

from globato.bathy.science.shared.identity import stable_raster_data_identity
from globato.cli import cli


def _write_reach_inputs(root):
    west, south = 325000, 4745000
    width, height = 160, 80
    crs = "EPSG:32619"
    dx = 10
    y = south + 405
    line = LineString([(west + 105, y), (west + 1495, y)])
    length = line.length
    fields = dict(
        component_id="1",
        edge_id="1",
        reach_id="1",
        levelpath_id="1",
        nhdarea_supported=True,
        upstream_node_id="1",
        downstream_node_id="2",
        network_direction_method="nhd_flow_direction",
        network_direction_valid=True,
        network_direction_trusted=True,
        station_downstream_from_m=0.0,
        station_downstream_to_m=length,
        distance_to_outlet_from_m=length,
        distance_to_outlet_to_m=0.0,
        branch_order=1,
        source_levelpath_id="1",
        profile_group_id="1",
        parent_profile_group_id="",
        from_node=1,
        to_node=2,
        length_m=length,
        stream_order=2,
        width_m=80.0,
    )
    network = root / "network.gpkg"
    gpd.GeoDataFrame([fields], geometry=[line], crs=crs).to_file(
        network, layer="graph_edges"
    )
    channel = box(west + 95, y - 40, west + 1505, y + 40)
    for layer in ("nhdarea_clip", "nhdarea_aoi"):
        gpd.GeoDataFrame([{"ftype": 460}], geometry=[channel], crs=crs).to_file(
            network, layer=layer
        )

    rows, cols = np.indices((height, width))
    ys = south + height * dx - (rows + 0.5) * dx
    xs = west + (cols + 0.5) * dx
    river = (np.abs(ys - y) < 40) & (xs >= west + 95) & (xs <= west + 1505)
    wse = 12 - (xs - west) * 0.002
    terrain = wse + 1.0 + np.maximum(np.abs(ys - y) - 42, 0) * 0.018
    terrain[river] = wse[river] - 2.0
    terrain[river & (xs > west + 350) & (xs < west + 1280)] = -9999
    profile = dict(
        driver="GTiff",
        width=width,
        height=height,
        crs=crs,
        transform=rasterio.transform.from_origin(west, south + height * dx, dx, dx),
    )
    with rasterio.open(
        root / "measured.tif", "w", **profile, count=2, nodata=-9999, dtype="float32"
    ) as ds:
        ds.write(terrain.astype("float32"), 1)
        weights = np.where(cols < width // 2, 0.5, 1.5)
        ds.write(np.where(terrain != -9999, weights, -9999).astype("float32"), 2)
        ds.set_band_description(2, "model_weight")
        ds.update_tags(
            VALUE_TYPE="elevation",
            UNITS="meters",
            SIGN_CONVENTION="relative_to_datum",
            VERTICAL_SEMANTICS="absolute_elevation",
            VERTICAL_DATUM="NAVD88",
            VERTICAL_DATUM_EPSG=5703,
            VERTICAL_REFERENCE_CONTRACT="RasterVerticalReference/v1",
        )
    for name, mask in (("measured_mask.tif", terrain != -9999), ("river.tif", river)):
        with rasterio.open(
            root / name, "w", **profile, count=1, nodata=0, dtype="uint8"
        ) as ds:
            ds.write(mask.astype("uint8"), 1)
    bounds = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform_bounds(
        west + 30, south + 200, west + 1570, south + 600
    )
    aoi = "/".join(f"{bounds[i]:.10f}" for i in (0, 2, 1, 3))
    request = dict(
        schema="BathyPreparedInputs/v1",
        provider="river",
        aoi=aoi,
        source_aoi=aoi,
        solve_domain=aoi,
        working_crs=crs,
        resolution_m=10,
        vertical_epsg=5703,
        network="network.gpkg",
        measured_values="measured.tif",
        protected_mask="measured_mask.tif",
        river_domain_mask="river.tif",
        permission_mask="river.tif",
        connected_water_mask="river.tif",
        exclude_measured_from_source=False,
    )
    (root / "request.json").write_text(json.dumps(request))
    return root / "request.json"


def test_prepared_river_source_and_settings_cache(tmp_path):
    inputs = _write_reach_inputs(tmp_path)
    runner = CliRunner()
    cache_root = tmp_path / "cache"
    runs = []
    for name in ("first", "repeat", "different_settings"):
        if name == "repeat":
            # Older prepared requests contain settings for data already acquired.
            config = json.loads(inputs.read_text())
            config["river"] = {"network_halo_km": 9.0, "dem": None}
            inputs.write_text(json.dumps(config))
        if name == "different_settings":
            config = json.loads(inputs.read_text())
            config["river"] = {"anchor_density_radius_m": 400.0}
            inputs.write_text(json.dumps(config))
        out = tmp_path / name
        result = runner.invoke(
            cli,
            [
                "river-source",
                str(inputs),
                "--out-dir",
                str(out),
                "--cache-root",
                str(cache_root),
            ],
        )
        assert result.exit_code == 0, result.output
        report = json.loads((out / "prepared_run.json").read_text())
        assert report["status"] == "ready"
        runs.append(report)

    first, repeat, changed = runs
    assert first["details"]["metrics"]["cache_stages"]["scientific_products"] == "BUILT"
    assert repeat["details"]["metrics"]["cache_stages"]["scientific_products"] == "HIT"
    assert (
        changed["details"]["metrics"]["cache_stages"]["scientific_products"] == "BUILT"
    )
    source = first["accepted_source"]
    assert source["pixel_count"] > 0
    assert stable_raster_data_identity(
        source["elevation"]
    ) == stable_raster_data_identity(repeat["accepted_source"]["elevation"])
    assert stable_raster_data_identity(
        source["support"]
    ) == stable_raster_data_identity(repeat["accepted_source"]["support"])
    assert first["accepted_source"]["identity"] == repeat["accepted_source"]["identity"]
    with (
        rasterio.open(source["elevation"]) as elevation,
        rasterio.open(source["support"]) as support,
    ):
        assert elevation.tags()["VERTICAL_DATUM_EPSG"] == "5703"
        np.testing.assert_array_equal(elevation.read_masks(1) > 0, support.read(1) == 1)


def test_prepared_river_resume_checks_versions_and_receipts(tmp_path, monkeypatch):
    from dataclasses import replace

    from globato.bathy.science.shared import identity, prepared

    options = {
        "inputs_file": _write_reach_inputs(tmp_path),
        "out_dir": tmp_path / "out",
        "cache_root": tmp_path / "cache",
    }
    first = prepared.run_prepared(**options)
    assert first["status"] == "ready"
    assert prepared.run_prepared(**options, resume=True) == first

    for name in ("RIVER_CANONICAL_DOMAIN", "RIVER_SCIENTIFIC_PRODUCTS"):
        with monkeypatch.context() as patch:
            patch.setattr(
                identity, name, replace(getattr(identity, name), version="changed")
            )
            with pytest.raises(ValueError, match="use a new output directory"):
                prepared.run_prepared(**options, resume=True)

    report_path = options["out_dir"] / "prepared_run.json"
    incomplete_receipts = first["output_receipts"].copy()
    del incomplete_receipts["support"]
    for receipts in ({}, incomplete_receipts):
        report_path.write_text(json.dumps({**first, "output_receipts": receipts}))
        with pytest.raises(ValueError, match="missing output receipts"):
            prepared.run_prepared(**options, resume=True)


def test_prepared_river_rejects_incompatible_vertical_datum(tmp_path):
    inputs = _write_reach_inputs(tmp_path)
    config = json.loads(inputs.read_text())
    config["vertical_epsg"] = 5714
    inputs.write_text(json.dumps(config))
    out = tmp_path / "invalid"
    result = CliRunner().invoke(
        cli,
        [
            "river-source",
            str(inputs),
            "--out-dir",
            str(out),
            "--cache-root",
            str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 1
    assert "different vertical datum" in result.output
    assert not out.exists()


def test_finalized_multistack_matches_prepared_measurements(tmp_path):
    request = _write_reach_inputs(tmp_path)
    xyz = tmp_path / "measured.xyz"
    with rasterio.open(tmp_path / "measured.tif") as prepared:
        z, weight = prepared.read()
        rows, cols = np.nonzero(z != prepared.nodata)
        x, y = rasterio.transform.xy(prepared.transform, rows, cols)
        np.savetxt(xyz, np.column_stack((x, y, z[rows, cols], weight[rows, cols])))
        west, south, east, north = prepared.bounds

    stack_dir = tmp_path / "stack"
    recipe = tmp_path / "stack.json"
    recipe.write_text(
        json.dumps(
            {
                "project": {"name": "Weighted measurements"},
                "region": [west, east, south, north],
                "region_srs": "EPSG:32619",
                "modules": [
                    {
                        "module": "local_fs",
                        "args": {"path": str(xyz)},
                        "hooks": [
                            {
                                "name": "stream-init",
                                "args": {"data_type": "xyz", "wpos": 3},
                            },
                        ],
                    },
                ],
                "global_hooks": [
                    {
                        "name": "multi_stack",
                        "args": {
                            "res": 10,
                            "crs": "EPSG:32619+5703",
                            "resume": False,
                            "output": "measured.tif",
                        },
                    },
                ],
            }
        )
    )
    result = CliRunner().invoke(cli, ["run", str(recipe), "--outdir", str(stack_dir)])
    assert result.exit_code == 0, result.output
    stacks = list(stack_dir.glob("measured_*.tif"))
    assert len(stacks) == 1, result.output
    (stack,) = stacks
    with rasterio.open(stack) as ds:
        assert set(ds.read(3, masked=True).compressed()) == {0.5, 1.5}

    config = json.loads(request.read_text())
    original_stack = stack.read_bytes()
    comparisons = []
    for name in ("prepared", "native"):
        if name == "native":
            config["measured_values"] = str(stack)
            del config["protected_mask"]
            request.write_text(json.dumps(config))
        out = tmp_path / name
        cache = tmp_path / f"cache-{name}"
        result = CliRunner().invoke(
            cli,
            [
                "river-source",
                str(request),
                "--out-dir",
                str(out),
                "--cache-root",
                str(cache),
            ],
        )
        assert result.exit_code == 0, result.output
        report = json.loads((out / "prepared_run.json").read_text())
        assert report["status"] == "ready"
        source = report["accepted_source"]
        (aligned,) = cache.rglob("canonical_solve_authoritative_measured_only.tif")
        with rasterio.open(aligned) as ds:
            assert ds.descriptions[1] == "model_weight"
            assert set(ds.read(2, masked=True).compressed()) == {0.5, 1.5}
        comparisons.append(
            [
                stable_raster_data_identity(path)
                for path in (aligned, source["elevation"], source["support"])
            ]
        )
    assert comparisons[0] == comparisons[1]
    assert stack.read_bytes() == original_stack


def test_local_nhd_runs_like_its_prepared_network(tmp_path):
    inputs = _write_reach_inputs(tmp_path)
    config = json.loads(inputs.read_text())
    network = tmp_path / config.pop("network")
    flowlines = gpd.read_file(network, layer="graph_edges")
    flowlines[["from_node", "to_node", "stream_order", "geometry"]].to_file(
        tmp_path / "flowlines.geojson"
    )
    gpd.read_file(network, layer="nhdarea_clip").to_file(tmp_path / "areas.geojson")
    config.update(
        nhd_flowlines="flowlines.geojson",
        nhd_areas="areas.geojson",
        nhd_aoi=config["source_aoi"],
    )
    local_config = config.copy()
    runner = CliRunner()
    args = ["river-source", str(inputs)]
    before = (tmp_path / "measured.tif").read_bytes()
    reports = []
    for route in ("local-nhd", "prepared-network"):
        if route == "prepared-network":
            for key in ("nhd_flowlines", "nhd_areas", "nhd_aoi"):
                del config[key]
            config["network"] = "local-nhd/network.gpkg"
        inputs.write_text(json.dumps(config))
        out = tmp_path / route
        result = runner.invoke(
            cli,
            [
                *args,
                "--out-dir",
                str(out),
                "--cache-root",
                str(tmp_path / f"cache-{route}"),
            ],
        )
        assert result.exit_code == 0, result.output
        report = json.loads((out / "prepared_run.json").read_text())
        assert report["status"] == "ready"
        reports.append(report)
    assert (tmp_path / "measured.tif").read_bytes() == before
    local, prepared = reports
    from globato.bathy.science.shared.coastal_domain import read_aligned_mask

    with rasterio.open(local["accepted_source"]["support"]) as support:
        measured = read_aligned_mask(tmp_path / "measured_mask.tif", support) == 1
        assert np.any((support.read(1) == 1) & measured)
    assert {"nhd_flowlines", "nhd_areas"} <= local["inputs"].keys()
    assert local["output_receipts"]["network"]["path"] == str(
        tmp_path / "local-nhd/network.gpkg"
    )
    for name in ("elevation", "support"):
        assert stable_raster_data_identity(
            local["accepted_source"][name]
        ) == stable_raster_data_identity(prepared["accepted_source"][name])

    # The generated network is a real output, not an untracked scratch file.
    from globato.bathy.science.shared.prepared import run_prepared

    inputs.write_text(json.dumps(local_config))
    local_dir = tmp_path / "local-nhd"
    report_path = local_dir / "prepared_run.json"
    options = dict(
        inputs_file=inputs,
        out_dir=local_dir,
        cache_root=tmp_path / "cache-local-nhd",
        resume=True,
    )
    assert run_prepared(**options) == local
    receipts = local["output_receipts"].copy()
    del receipts["network"]
    report_path.write_text(json.dumps({**local, "output_receipts": receipts}))
    with pytest.raises(ValueError, match="missing network receipt"):
        run_prepared(**options)
    report_path.write_text(json.dumps(local))
    generated = local_dir / "network.gpkg"
    original = generated.read_bytes()
    try:
        generated.write_bytes(network.read_bytes())
        with pytest.raises(ValueError, match="prepared_resume_output_changed:network"):
            run_prepared(**options)
    finally:
        generated.write_bytes(original)


def test_local_nhd_requires_prepared_masks_and_unambiguous_inputs(tmp_path):
    inputs = _write_reach_inputs(tmp_path)
    config = json.loads(inputs.read_text())
    from globato.bathy.science.shared.prepared import run_prepared

    options = dict(
        inputs_file=inputs, out_dir=tmp_path / "out", cache_root=tmp_path / "cache"
    )
    config["nhd_flowlines"] = "flowlines.geojson"
    inputs.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Choose either"):
        run_prepared(**options)
    del config["network"]
    inputs.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Provide network or all"):
        run_prepared(**options)
    config.update(nhd_areas="areas.geojson", nhd_aoi=config["source_aoi"])
    del config["permission_mask"]
    inputs.write_text(json.dumps(config))
    with pytest.raises(
        ValueError, match="Provide river_domain_mask and permission_mask"
    ):
        run_prepared(**options)
    assert not options["out_dir"].exists()


def test_local_nhd_not_applicable_resume(tmp_path):
    from globato.bathy.science.shared.prepared import run_prepared

    inputs = _write_reach_inputs(tmp_path)
    config = json.loads(inputs.read_text())
    network = tmp_path / config.pop("network")
    flowlines = gpd.read_file(network, layer="graph_edges")
    flowlines[["from_node", "to_node", "stream_order", "geometry"]].to_file(
        tmp_path / "flowlines.geojson"
    )
    areas = gpd.read_file(network, layer="nhdarea_clip")
    areas.to_file(tmp_path / "areas.geojson")
    config.update(
        nhd_flowlines="flowlines.geojson",
        nhd_areas="areas.geojson",
        nhd_aoi=config["source_aoi"],
    )
    # Export a dry-bank strip inside the larger source AOI. Network
    # preparation succeeds, but no supported reach intersects the export.
    west, east, south, north = map(float, config["source_aoi"].split("/"))
    config["aoi"] = f"{west}/{east}/{south + 0.8 * (north - south)}/{north}"
    inputs.write_text(json.dumps(config))
    options = dict(
        inputs_file=inputs, out_dir=tmp_path / "dry-bank", cache_root=tmp_path / "cache"
    )
    report = run_prepared(**options)
    assert report["status"] == "not_applicable"
    assert "network" in report["output_receipts"]
    assert run_prepared(**options, resume=True) == report
    receipt_path = options["out_dir"] / "prepared_run.json"
    receipt_path.write_text(json.dumps({**report, "output_receipts": {}}))
    with pytest.raises(ValueError, match="missing network receipt"):
        run_prepared(**options, resume=True)
    receipt_path.write_text(json.dumps(report))
    (options["out_dir"] / "network.gpkg").unlink()
    with pytest.raises(FileNotFoundError, match="publication_input_missing"):
        run_prepared(**options, resume=True)

    # A non-river area is not applicable before a network can be generated.
    areas["ftype"] = 445
    areas.to_file(tmp_path / "nonriver.geojson")
    config["nhd_areas"] = "nonriver.geojson"
    inputs.write_text(json.dumps(config))
    options["out_dir"] = tmp_path / "no-network"
    report = run_prepared(**options)
    assert report["status"] == "not_applicable"
    assert "network" not in report["output_receipts"]
    assert not (options["out_dir"] / "network.gpkg").exists()
    assert run_prepared(**options, resume=True) == report
