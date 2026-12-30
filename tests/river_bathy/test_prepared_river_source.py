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
    from rasterio.shutil import copy as copy_raster

    from globato.bathy.science.shared import identity, prepared

    options = {
        "inputs_file": _write_reach_inputs(tmp_path),
        "out_dir": tmp_path / "out",
        "cache_root": tmp_path / "cache",
    }

    request = options["inputs_file"]
    config = json.loads(request.read_text())
    source = tmp_path / config["measured_values"]
    copy_raster(source, tmp_path / "measured.vrt", driver="VRT")
    config["measured_values"] = "measured.vrt"
    request.write_text(json.dumps(config))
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

    report_path.write_text(json.dumps(first))
    with rasterio.open(source, "r+") as ds:
        ds.write(ds.read(1) + 1, 1)
    with pytest.raises(ValueError, match="use a new output directory"):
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


def _sample_binary_mask(path, target):
    """Check standard nearest-neighbor alignment against cell-center geometry.

    GDAL uses an approximate transformer (0.125 source pixels by default).
    At a source pixel edge, either adjacent classification can be legitimate.
    Compare every aligned value with the classifications reachable within that
    tolerance, rather than requiring exact coordinate transforms at edges.
    """
    from pyproj import Transformer
    from rasterio.warp import Resampling, reproject

    with rasterio.open(path) as source:
        values = source.read(1)
        assert np.isin(values, [0, 1]).all()
        rows, cols = np.indices(target.shape, dtype=float)
        x, y = target.transform * (cols + 0.5, rows + 0.5)
        x, y = Transformer.from_crs(target.crs, source.crs, always_xy=True).transform(
            x, y
        )
        col, row = ~source.transform * (x, y)

        def sample(c, r):
            valid = (c >= 0) & (c < source.width) & (r >= 0) & (r < source.height)
            result = np.zeros(target.shape, dtype=bool)
            result[valid] = values[r[valid].astype(int), c[valid].astype(int)] == 1
            return result

        exact = sample(col, row)
        if source.crs == target.crs:
            return exact

        # Use an array, not a dataset band: explicit zeros remain dry cells.
        aligned = np.zeros(target.shape, dtype="uint8")
        reproject(
            values,
            aligned,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target.transform,
            dst_crs=target.crs,
            resampling=Resampling.nearest,
        )
        assert np.isin(aligned, [0, 1]).all()
        wet = aligned == 1
        # An approximate sample may only disagree if a reachable neighboring
        # source pixel has the opposite class. Outside-source samples are dry.
        possible_wet = exact.copy()
        possible_dry = ~exact
        tolerance = 0.125 + 1e-8  # GDAL default plus floating-point roundoff
        for dx in (-tolerance, tolerance):
            for dy in (-tolerance, tolerance):
                neighbor = sample(col + dx, row + dy)
                possible_wet |= neighbor
                possible_dry |= ~neighbor
        assert not np.any(wet & ~possible_wet)
        assert not np.any(~wet & ~possible_dry)
        return wet


@pytest.mark.parametrize("mixed", [False, True])
def test_binary_water_alignment(tmp_path, mixed, monkeypatch):
    """Explicit zero is not NoData; outside the source is not water."""
    from globato.bathy.science.shared.coastal_domain import read_water_domain
    from rasterio.transform import from_origin

    values = np.zeros((4, 4), dtype="uint8")
    if mixed:
        values[1:3, 1:3] = 1
    source = tmp_path / "binary.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 0.04, 0.01, 0.01),
    ) as ds:
        ds.write(values, 1)
    # At the equator these projected centers map to the original cells,
    # with one additional column outside the source on each side.
    step = 1113.1949079327358
    expected = np.zeros((4, 6), dtype=bool)
    expected[:, 1:5] = values == 1
    target = tmp_path / "target.tif"
    with rasterio.open(
        target,
        "w",
        driver="GTiff",
        width=6,
        height=4,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(-step, 4 * step, step, step),
    ) as ds:
        ds.write(np.ones((4, 6), dtype="uint8"), 1)
    with rasterio.open(target) as ds:
        np.testing.assert_array_equal(_sample_binary_mask(source, ds), expected)
        np.testing.assert_array_equal(read_water_domain(source, ds), expected)
        # A spurious interior wet cell cannot be excused as edge uncertainty.
        from rasterio import warp

        def wrong_warp(src, destination, **kwargs):
            destination[:] = expected
            destination[0, 2] = 1

        with monkeypatch.context() as context:
            context.setattr(warp, "reproject", wrong_warp)
            with pytest.raises(AssertionError):
                _sample_binary_mask(source, ds)


@pytest.mark.parametrize(
    "coastal,local_nhd", [(False, False), (True, False), (False, True), (True, True)]
)
def test_automatic_domain_and_resume(tmp_path, coastal, local_nhd):
    from globato.bathy.science.shared.prepared import run_prepared

    inputs = _write_reach_inputs(tmp_path)
    config = json.loads(inputs.read_text())
    network = tmp_path / config["network"]
    channel = gpd.read_file(network, layer="nhdarea_clip")
    if local_nhd:
        gpd.read_file(network, layer="graph_edges")[
            ["from_node", "to_node", "stream_order", "geometry"]
        ].to_file(tmp_path / "flowlines.geojson")
        channel.to_file(tmp_path / "areas.geojson")
        del config["network"]
        config.update(
            nhd_flowlines="flowlines.geojson",
            nhd_areas="areas.geojson",
            nhd_aoi=config["source_aoi"],
        )
    channel["class"] = "river"
    if coastal:
        # A narrow river ending at ocean water, with no sustained widening.
        # The final 100 m of the NHD channel overlaps explicit marine water.
        west, south, east, north = channel.total_bounds
        ocean = gpd.GeoDataFrame(
            {"class": ["ocean"]},
            geometry=[box(east - 100, south, east + 50, north)],
            crs=channel.crs,
        )
        import pandas as pd

        mapped_estuary = gpd.GeoDataFrame(
            {"class": ["estuary"]},
            geometry=[box(east - 240, south, east - 100, north)],
            crs=channel.crs,
        )
        channel = gpd.GeoDataFrame(
            pd.concat([channel, ocean, mapped_estuary], ignore_index=True),
            crs=channel.crs,
        )
    channel = channel.to_crs(4326 if coastal else 4269)
    topology = "refined_topology.gpkg" if coastal and local_nhd else "osm.geojson"
    channel.to_file(tmp_path / topology)
    config.update(osm_topology=topology, osm_resolution=0.00005, osm_margin_cells=2)
    options = dict(
        inputs_file=inputs, out_dir=tmp_path / "auto", cache_root=tmp_path / "cache"
    )
    inputs.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Choose either prepared domain masks"):
        run_prepared(**options)
    for key in ("river_domain_mask", "permission_mask", "connected_water_mask"):
        del config[key]
    inputs.write_text(json.dumps(config))
    result = CliRunner().invoke(
        cli,
        [
            "river-source",
            str(inputs),
            "--out-dir",
            str(options["out_dir"]),
            "--cache-root",
            str(options["cache_root"]),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((options["out_dir"] / "prepared_run.json").read_text())
    assert report["status"] == "ready"
    receipts = report["output_receipts"]
    with rasterio.open(receipts["estuary_clip_mask"]["path"]) as ds:
        assert bool(ds.read(1).any()) == coastal
    with rasterio.open(receipts["estuary_transition_mask"]["path"]) as ds:
        assert not ds.read(1).any()
    with rasterio.open(receipts["marine_water_mask"]["path"]) as ds:
        assert bool(ds.read(1).any()) == coastal
    with rasterio.open(receipts["river_domain_mask"]["path"]) as domain_ds:
        eligible = domain_ds.read(1) == 1
        connected = _sample_binary_mask(
            receipts["connected_water_mask"]["path"], domain_ds
        )
        assert not np.any(eligible & ~connected)
        marine = _sample_binary_mask(receipts["marine_water_mask"]["path"], domain_ds)
        assert bool(marine.any()) == coastal
        assert not np.any(eligible & marine)
    with rasterio.open(receipts["support"]["path"]) as support:
        published = support.read(1) == 1
        assert published.any()
        domain = _sample_binary_mask(receipts["river_domain_mask"]["path"], support)
        connected = _sample_binary_mask(
            receipts["connected_water_mask"]["path"], support
        )
        marine = _sample_binary_mask(receipts["marine_water_mask"]["path"], support)
        assert bool(marine.any()) == coastal
        assert not np.any(published & ~domain)
        assert not np.any(published & ~connected)
        assert not np.any(published & marine)
        assert not np.any(
            published
            & _sample_binary_mask(receipts["estuary_clip_mask"]["path"], support)
        )
    assert run_prepared(**options, resume=True) == report
    receipt_path = options["out_dir"] / "prepared_run.json"
    missing = {
        key: value for key, value in receipts.items() if key != "marine_water_mask"
    }
    receipt_path.write_text(json.dumps({**report, "output_receipts": missing}))
    with pytest.raises(ValueError, match="missing domain receipts"):
        run_prepared(**options, resume=True)
    receipt_path.write_text(json.dumps(report))
    (options["out_dir"] / "domain" / "marine_water.tif").unlink()
    with pytest.raises(FileNotFoundError, match="publication_input_missing"):
        run_prepared(**options, resume=True)


def test_coastal_channel_requires_boundary(tmp_path):
    from globato.bathy.science.shared.prepared import run_prepared

    request = _write_reach_inputs(tmp_path)
    config = json.loads(request.read_text())
    channel = gpd.read_file(tmp_path / "network.gpkg", layer="nhdarea_clip")
    west, south, east, north = channel.total_bounds
    topology = gpd.GeoDataFrame(
        {"class": ["river", "ocean"]},
        geometry=[channel.geometry.iloc[0], box(east - 100, south, east + 50, north)],
        crs=channel.crs,
    )
    topology.to_crs(4326).to_file(tmp_path / "osm.geojson")
    for field in ("river_domain_mask", "permission_mask", "connected_water_mask"):
        del config[field]
    config.update(
        osm_topology="osm.geojson", osm_resolution=0.00005, osm_margin_cells=3
    )
    request.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="no confirmed inland boundary"):
        run_prepared(
            inputs_file=request, out_dir=tmp_path / "out", cache_root=tmp_path / "cache"
        )


def test_successful_estuary_cut_excludes_all_explicit_ocean(tmp_path):
    from globato.bathy.science.shared.coastal_domain import read_water_domain
    from globato.bathy.science.shared.prepared import run_prepared

    request = _write_reach_inputs(tmp_path)
    config = json.loads(request.read_text())
    network = tmp_path / "network.gpkg"
    flows = gpd.read_file(network, layer="graph_edges")
    west, south = 325000, 4745000
    y = south + 405
    flows.geometry = [LineString([(west + 105, y), (west + 4695, y)])]
    for field in ("station_downstream_to_m", "distance_to_outlet_from_m", "length_m"):
        flows[field] = float(flows.length.iloc[0])
    flows.to_file(network, layer="graph_edges")
    channel = box(west + 95, y - 40, west + 4705, y + 40).union(
        box(west + 3000, y - 200, west + 4705, y + 200)
    )
    polygons = gpd.GeoDataFrame({"ftype": [460]}, geometry=[channel], crs=32619)
    for layer in ("nhdarea_clip", "nhdarea_aoi"):
        polygons.to_file(network, layer=layer)
    # Open-water tags occur both above the width transition and near the outlet.
    geometry = [
        channel,
        box(west + 400, y - 38, west + 630, y + 38),
        box(west + 4500, y - 200, west + 4750, y + 200),
    ]
    gpd.GeoDataFrame(
        {"class": ["river", "ocean", "ocean"]}, geometry=geometry, crs=32619
    ).to_crs(4326).to_file(tmp_path / "osm.geojson")
    bounds = Transformer.from_crs(32619, 4326, always_xy=True).transform_bounds(
        west + 30, south + 180, west + 4770, south + 630
    )
    aoi = "/".join(f"{bounds[i]:.10f}" for i in (0, 2, 1, 3))
    for field in ("river_domain_mask", "permission_mask", "connected_water_mask"):
        del config[field]
    config.update(
        aoi=aoi,
        source_aoi=aoi,
        solve_domain=aoi,
        osm_topology="osm.geojson",
        osm_resolution=0.00005,
        osm_margin_cells=5,
    )
    request.write_text(json.dumps(config))
    result = run_prepared(
        inputs_file=request, out_dir=tmp_path / "out", cache_root=tmp_path / "cache"
    )
    assert result["status"] == "ready"
    receipts = result["output_receipts"]
    with rasterio.open(receipts["estuary_clip_mask"]["path"]) as clip:
        assert np.count_nonzero(clip.read(1)) > 1000
    with rasterio.open(receipts["support"]["path"]) as support:
        marine = read_water_domain(receipts["marine_water_mask"]["path"], support)
        assert marine.any()
        assert not np.any((support.read(1) == 1) & marine)


def _mock_river_acquisition(requests_mock, monkeypatch, local, channel):
    from pathlib import Path

    from globato.bathy.hooks.river_source import NHD_SERVICE
    from globato.elevation.modules import osm_landmask as om

    for role, layer in (("nhd_flowlines", 3), ("nhd_areas", 8)):
        payload = json.loads(Path(local[role]).read_text())

        def query(request, context, features=payload):
            if "returnidsonly" in request.qs:
                return {"objectIdFieldName": "OBJECTID", "objectIds": [1]}
            assert request.qs["objectids"] == ["1"]
            return features

        requests_mock.get(f"{NHD_SERVICE}/{layer}/query", json=query)

    monkeypatch.setattr(om, "gmrt_fetch_point", lambda **kwargs: "50")
    requests_mock.get(
        om.OSM_API,
        json={
            "elements": [
                {
                    "type": "way",
                    "id": 1,
                    "tags": {"natural": "water", "water": "river"},
                    "geometry": [
                        {"lon": x, "lat": y}
                        for x, y in channel.geometry.iloc[0].exterior.coords
                    ],
                }
            ]
        },
    )


@pytest.mark.parametrize(
    "mode", ["local", "acquired", "no_support", "disabled", "zero"]
)
def test_river_recipe_publication(tmp_path, requests_mock, monkeypatch, mode):
    from copy import deepcopy
    from pathlib import Path

    from fetchez.core import FetchContext
    from fetchez.recipe import Recipe, RecipeContext
    from fetchez.spatial import Region

    from globato.bathy.science.shared.prepared import run_prepared
    from globato.elevation.hooks.fusion.multi_stack import MULTISTACK_BANDS

    request = _write_reach_inputs(tmp_path)
    config = json.loads(request.read_text())
    network = tmp_path / config["network"]
    flowlines = gpd.read_file(network, layer="graph_edges")[
        ["from_node", "to_node", "stream_order", "geometry"]
    ]
    areas = gpd.read_file(network, layer="nhdarea_clip")
    if mode == "no_support":
        areas["ftype"] = 445
    local = {}
    for role, frame in (("nhd_flowlines", flowlines), ("nhd_areas", areas)):
        path = tmp_path / f"{role}.geojson"
        frame.to_crs(4326).assign(OBJECTID=1).to_file(path)
        local[role] = str(path)

    topology = tmp_path / "topology.geojson"
    channel = areas.to_crs(4326).assign(**{"class": "river"})
    channel.to_crs(4269).to_file(topology)
    local["osm_topology"] = str(topology)
    if mode == "acquired":
        _mock_river_acquisition(requests_mock, monkeypatch, local, channel)

    stack = tmp_path / "stack.tif"
    with rasterio.open(tmp_path / config["measured_values"]) as src:
        z, w = src.read()
        with rasterio.open(
            stack, "w", **{**src.profile, "count": len(MULTISTACK_BANDS)}
        ) as dst:
            dst.descriptions = MULTISTACK_BANDS
            dst.write(z, 1)
            dst.write(np.where(z != src.nodata, 1, src.nodata).astype("float32"), 2)
            dst.write(w, 3)
            dst.update_tags(**src.tags())
            if mode == "acquired":
                # A horizontal-only stack may carry an explicit vertical contract.
                dst.update_tags(VERTICAL_DATUM="MSL", VERTICAL_DATUM_EPSG="5714")
    original = stack.read_bytes()
    output = tmp_path / "river-model"
    args = {
        "working_crs": config["working_crs"],
        "source_aoi": config["source_aoi"],
        "nhd_aoi": config["source_aoi"],
        "solve_domain": config["solve_domain"],
        "resolution_m": 10,
        "osm_resolution": 0.00005,
        "osm_margin_cells": 2,
        "output": str(output),
    }
    if mode == "acquired":
        for key in (
            "working_crs",
            "resolution_m",
            "osm_resolution",
            "osm_margin_cells",
        ):
            del args[key]
    if mode == "no_support":
        args["weight"] = 0.5
    elif mode == "zero":
        args = {"weight": 0}
    if mode not in {"acquired", "zero"}:
        args.update(local)
    recipe_spec = {
        "region": config["aoi"],
        "modules": [{"module": "local_fs", "args": {"path": str(stack)}}],
        "global_hooks": (
            [] if mode == "disabled" else [{"name": "river_source", "args": args}]
        ),
    }
    recipe = Recipe.from_dict(deepcopy(recipe_spec))

    def execute():
        region = Region.from_list(list(map(float, config["aoi"].split("/"))))
        region.srs = "EPSG:4326"
        plan = recipe.compile(
            RecipeContext(
                region=region,
                outdir=tmp_path / "recipe",
                tile_dir=tmp_path / "recipe",
                shared_cache=tmp_path / "cache",
            )
        )
        context = FetchContext(plan=plan)
        entries = plan.execute(context=context)
        assert [Path(e["dst_fn"]) for _, e in entries] == [stack]
        assert stack.read_bytes() == original
        return context

    context = execute()
    if mode in {"disabled", "zero"}:
        assert not output.exists()
        assert requests_mock.call_count == 0
        return
    report = json.loads((output / "prepared_run.json").read_text())
    assert Path(context.artifacts.get("river_run").path).is_file()
    if mode == "no_support":
        assert report["status"] == "not_applicable"
        assert report["accepted_source"] is None
        assert set(context.artifacts.names()) == {"river_request", "river_run"}
        assert requests_mock.call_count == 0
        return
    assert report["status"] == "ready"
    assert report["accepted_source"]["pixel_count"] > 0
    for name in ("river_source", "river_support", "river_source_record"):
        assert Path(context.artifacts.get(name).path).is_file()
    prepared = run_prepared(
        inputs_file=Path(context.artifacts.get("river_request").path),
        out_dir=tmp_path / "standalone",
        cache_root=tmp_path / "standalone-cache",
    )
    for key in ("elevation", "support", "river_domain_mask", "marine_water_mask"):
        assert stable_raster_data_identity(
            prepared["output_receipts"][key]["path"]
        ) == stable_raster_data_identity(report["output_receipts"][key]["path"])
    if mode == "acquired":
        assert requests_mock.call_count == 5
        resolved = json.loads(
            Path(context.artifacts.get("river_request").path).read_text()
        )
        explicit = dict(
            working_crs=config["working_crs"],
            resolution_m=10.0,
            osm_resolution=0.00008983111749910169,
            osm_margin_cells=72,
            vertical_epsg=5714,
        )
        assert {key: resolved[key] for key in explicit} == explicit
        with rasterio.open(report["accepted_source"]["elevation"]) as src:
            assert src.tags()["VERTICAL_DATUM_EPSG"] == "5714"
        # The same explicit configuration must resolve to exactly the same request
        # and reuse the existing scientific products, without another acquisition.
        recipe_spec["global_hooks"][0]["args"].update(explicit)
        recipe = Recipe.from_dict(deepcopy(recipe_spec))
    else:
        assert requests_mock.call_count == 0
    hits = requests_mock.call_count
    repeat = execute()
    assert requests_mock.call_count == hits
    assert (
        repeat.artifacts.get("river_request").path
        == context.artifacts.get("river_request").path
    )
    assert json.loads((output / "prepared_run.json").read_text()) == report


def test_river_geospatial_defaults():
    from globato.bathy.science.river.science.source_preparation.river_network import (
        _projected_crs_for,
    )
    from globato.bathy.science.shared.spatial import require_projected_metre_crs
    from globato.bathy.hooks.river_source import RiverSourceHook

    hook = RiverSourceHook(weight=0.5)
    assert hook.working_crs is None
    assert hook.resolution_m == 10
    assert hook.osm_resolution == 0.00008983111749910169
    assert hook.osm_margin_cells == 72
    assert hook.vertical_epsg is None
    assert RiverSourceHook(vertical_epsg="5703").vertical_epsg == 5703
    with pytest.raises(ValueError, match="horizontal 2D"):
        RiverSourceHook(working_crs="EPSG:32619+5703")
    with pytest.raises(ValueError, match="integer EPSG"):
        RiverSourceHook(vertical_epsg=5703.5)
    assert RiverSourceHook(resolution_m=5).osm_resolution == hook.osm_resolution / 2
    override = RiverSourceHook("EPSG:32618", 20, 0.00005, 3)
    assert (override.working_crs, override.resolution_m) == ("EPSG:32618", 20)
    assert (override.osm_resolution, override.osm_margin_cells) == (0.00005, 3)
    for aoi, epsg in (
        ("-71.14/-70.77/42.73/42.86", 32619),
        ("-68.79/-68.68/44.785/44.85", 32619),
        ("-74.86/-74.735/40.185/40.275", 32618),
    ):
        assert require_projected_metre_crs(_projected_crs_for(aoi)) == f"EPSG:{epsg}"


@pytest.mark.parametrize(
    "crs,tag_epsg,expected,error",
    [
        ("EPSG:32619+5703", None, None, None),
        ("EPSG:32619+5714", None, 5714, None),
        ("EPSG:32619", 3855, None, None),
        ("EPSG:32619+5703", None, 5714, "conflicts with measured"),
        ("EPSG:32619+5703", 5714, None, "conflict with the CRS"),
        ("EPSG:32619", None, None, "vertical_reference_tags_missing"),
        ("EPSG:32619+6360", None, None, "metre-height"),
        ("EPSG:32619", 6360, None, "metre-height"),
        ("EPSG:32619", 5715, None, "metre-height"),
        ("EPSG:32619", 4326, None, "metre-height"),
        ("EPSG:32619", 999999, None, "Unrecognized measured vertical"),
        (None, 5703, None, "requires a horizontal CRS"),
        ("EPSG:4979", 5703, None, "2D or compound horizontal CRS"),
    ],
)
def test_river_measured_vertical_reference(tmp_path, crs, tag_epsg, expected, error):
    from globato.bathy.science.shared.raster.vertical_reference import (
        VerticalReferenceError,
        elevation_vertical_reference,
    )
    from globato.bathy.hooks.river_source import _measured_vertical_reference

    stack = tmp_path / "stack.tif"
    with rasterio.open(
        stack,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="float32",
        crs=crs,
        transform=rasterio.transform.from_origin(325000, 4745000, 10, 10),
    ) as dst:
        if tag_epsg is not None:
            reference = elevation_vertical_reference(
                datum=f"EPSG:{tag_epsg}", datum_epsg=tag_epsg
            )
            dst.update_tags(**reference.to_tags())
    original = stack.read_bytes()
    if error:
        with pytest.raises((ValueError, VerticalReferenceError), match=error):
            _measured_vertical_reference(stack, expected)
    else:
        reference = _measured_vertical_reference(stack, expected)
        assert reference.vertical_datum_epsg == str(
            tag_epsg if tag_epsg is not None else crs.split("+")[1]
        )
    assert stack.read_bytes() == original


def test_completed_stack_requires_one_valid_product(tmp_path):
    from globato.bathy.hooks.river_source import _completed_stack
    from globato.elevation.hooks.fusion.multi_stack import MULTISTACK_BANDS

    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    for path in (a, b):
        with rasterio.open(
            path,
            "w",
            width=1,
            height=1,
            count=len(MULTISTACK_BANDS),
            dtype="float32",
            transform=rasterio.transform.from_origin(1, 2, 1, 1),
        ) as dst:
            dst.descriptions = MULTISTACK_BANDS
    one = (None, {"artifacts": {"multi_stack": a}})
    assert _completed_stack([one, one]) == a
    with pytest.raises(ValueError, match="exactly one"):
        _completed_stack([one, (None, {"dst_fn": b})])
    b.unlink()
    with pytest.raises(ValueError, match="MultiStack"):
        _completed_stack([one, (None, {"artifacts": {"multi_stack": b}})])


@pytest.mark.parametrize(
    "target,ndv,gaps_only",
    [
        ("multi_stack", -9999, False),
        ("stack_combine", -9999, False),
        ("stack_combine", np.nan, True),
    ],
)
def test_weighted_river_recipe(
    tmp_path, monkeypatch, requests_mock, target, ndv, gaps_only
):
    """Run measured stacking, River and interpolation in a single recipe."""
    from pathlib import Path
    from globato.bathy.hooks.river_source import _measured_state

    monkeypatch.chdir(tmp_path)
    config = json.loads(_write_reach_inputs(tmp_path).read_text())
    network = tmp_path / config["network"]
    lines = gpd.read_file(network, layer="graph_edges")
    areas = gpd.read_file(network, layer="nhdarea_clip")
    lines[["from_node", "to_node", "stream_order", "geometry"]].to_crs(4326).to_file(
        "lines.geojson"
    )
    areas.to_crs(4326).to_file("areas.geojson")
    areas.assign(**{"class": "river"}).to_crs(4269).to_file("water.geojson")
    with rasterio.open(config["measured_values"]) as src:
        z, w = src.read()
        missing = z == src.nodata
        w[(w == 0.5) & (np.indices(w.shape)[1] % 2 == 0)] = 0.25
        rows, cols = np.nonzero(~missing)
        x, y = rasterio.transform.xy(src.transform, rows, cols)
        np.savetxt("survey.xyz", np.column_stack((x, y, z[rows, cols], w[rows, cols])))
        west, south, east, north = src.bounds
    # The minimal weighted recipe must also work outside NAVD88.
    vertical_epsg = 3855 if target == "multi_stack" else 5703
    crs = f"EPSG:32619+{vertical_epsg}"
    recipe = {
        "region": [west, east, south, north],
        "region_srs": "EPSG:32619",
        "modules": [
            {
                "module": "local_fs",
                "args": {"path": str(tmp_path / "survey.xyz")},
                "hooks": [
                    {"name": "stream-init", "args": {"data_type": "xyz", "wpos": 3}},
                    {"name": "set-entry", "args": {"key": "src_srs", "value": crs}},
                ],
            }
        ],
        "global_hooks": [
            {
                "name": target,
                "args": dict(
                    res=10,
                    crs=crs,
                    strategy="mixed",
                    weight_threshold="0.5/1/2",
                    output="survey.tif",
                ),
            },
            {
                "name": "river_source",
                "args": dict(
                    working_crs=config["working_crs"],
                    resolution_m=10,
                    osm_resolution=0.00005,
                    osm_margin_cells=2,
                    nhd_flowlines=str(tmp_path / "lines.geojson"),
                    nhd_areas=str(tmp_path / "areas.geojson"),
                    osm_topology=str(tmp_path / "water.geojson"),
                    weight=0.5,
                    exclude_measured_from_source=gaps_only,
                    output=str(tmp_path / "model"),
                ),
            },
            # {"name": "focus_sink", "args": {"target": target}},
            {"name": "focus_sink", "args": {"target": "river_stack"}},
            {"name": "raster_fill", "args": {"output": "dem.tif"}},
        ],
    }
    if target == "multi_stack":
        # Exercise the public weight-only interface with native acquisition mocked
        # at the HTTP boundary, not by substituting River or stacking hooks.
        for name in ("lines.geojson", "areas.geojson"):
            frame = gpd.read_file(name).assign(OBJECTID=1)
            frame.to_file(name)
        _mock_river_acquisition(
            requests_mock,
            monkeypatch,
            {"nhd_flowlines": "lines.geojson", "nhd_areas": "areas.geojson"},
            areas.to_crs(4326),
        )
        recipe["global_hooks"][1]["args"] = {"weight": 0.5}
    if target == "stack_combine":
        recipe["global_hooks"][0]["args"]["ndv"] = ndv
        recipe["modules"][0]["hooks"].append(
            {"name": "side_stack", "args": {"res": 10, "crs": crs, "fresh": True}}
        )
    Path("recipe.json").write_text(json.dumps(recipe))
    result = CliRunner().invoke(cli, ["run", "recipe.json", "--no-resume"])
    assert result.exit_code == 0, result.output
    (receipt,) = tmp_path.rglob("admission-*/admission.json")
    if target == "multi_stack":
        assert receipt.parent.parent.name == "river"
        assert requests_mock.call_count > 0
    products = json.loads(receipt.read_text())
    assert products["strategy"] == "mixed"
    (request_path,) = tmp_path.rglob("*-inputs/*.json")
    assert json.loads(request_path.read_text())["vertical_epsg"] == vertical_epsg
    assert products["exclude_measured_from_source"] is gaps_only
    assert products["side_stack_receipt"]["path"] == products["river_side_stack"]
    with rasterio.open(products["measured_stack"]) as src:
        measured = src.read()
        z[missing] = ndv
        w[missing] = ndv
        np.testing.assert_array_equal(measured[0], z)
        np.testing.assert_array_equal(measured[2], w)
    with rasterio.open(products["river_aligned"]) as src:
        river = src.read(1)
        valid = river != src.nodata
        assert src.tags()["AUTHORITATIVE"] == "false"
        assert src.tags()["VERTICAL_DATUM_EPSG"] == str(vertical_epsg)
    added = valid & missing
    replaced = valid & (w == 0.25)
    blended = valid & (w == 0.5)
    protected = valid & (w == 1.5)
    assert added.any()
    if gaps_only:
        assert not (valid & ~missing).any()
    else:
        assert replaced.any() and blended.any() and protected.any()
    with rasterio.open(products["river_stack"]) as src:
        combined = src.read()
        assert src.tags()["ROLE"] == "measured_and_modeled_stack"
        assert src.tags()["VERTICAL_DATUM_EPSG"] == str(vertical_epsg)
    unchanged = ~valid | protected
    np.testing.assert_array_equal(combined[:, unchanged], measured[:, unchanged])
    np.testing.assert_array_equal(
        combined[0, added | replaced], river[added | replaced]
    )
    np.testing.assert_array_equal(combined[2, added | replaced], 0.5)
    np.testing.assert_array_equal(combined[1, blended], 2)
    np.testing.assert_allclose(combined[0, blended], (z[blended] + river[blended]) / 2)
    with rasterio.open("dem.tif") as src:
        np.testing.assert_array_equal(src.read(1)[valid], combined[0, valid])

    # Even a structurally valid state from another stack must fail closed.
    wrong = {"artifacts": {"fusion-state": products["river_fusion_state"]}}
    with pytest.raises(ValueError, match="does not match"):
        _measured_state([(None, wrong)], products["measured_stack"])


def test_river_combine_preserves_measured_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fetchez.artifacts import ArtifactCatalog
    from globato.bathy.hooks import river_source

    measured = tmp_path / "measured.tif"
    state = tmp_path / "measured.fusion.tif"
    combined = tmp_path / "combined.tif"
    combined_state = tmp_path / "combined.fusion.tif"

    for path in (measured, state, combined, combined_state):
        path.touch()

    catalog = ArtifactCatalog()

    hook = river_source.RiverSourceHook(weight=0.5)
    hook.context = SimpleNamespace(artifacts=catalog)

    monkeypatch.setattr(
        river_source,
        "_measured_state",
        lambda entries, measured: str(state),
    )

    monkeypatch.setattr(
        hook,
        "_stack_river",
        lambda *args: {
            "measured_stack": str(measured),
            "measured_fusion_state": str(state),
            "river_stack": str(combined),
            "river_fusion_state": str(combined_state),
        },
    )

    monkeypatch.setattr(
        river_source,
        "read_lineage",
        lambda path: {
            "artifact_id": "test-artifact",
            "fusion_id": "test-fusion",
        },
    )

    original = {
        "multi_stack": str(measured),
        "stack_combine": str(measured),
        "fusion-state": str(state),
    }

    entry = {"artifacts": original.copy()}
    entries = [(SimpleNamespace(name="test"), entry)]

    result = hook._combine(entries, measured, {}, tmp_path)

    # River must not redirect the original products.
    assert result is entries
    assert entry["artifacts"] == original

    # Derived products remain independently discoverable.
    assert catalog.get("river_stack").path == str(combined)
    assert catalog.get("river_fusion_state").path == str(combined_state)


def test_native_channel_tracks_water_through_a_junction(tmp_path):
    from globato.bathy.science.shared.prepared import run_prepared
    from globato.bathy.science.river.science.artifact_validation import (
        RIVER_CANONICAL_FLOW_LAYER,
    )

    work = tmp_path
    inputs = _write_reach_inputs(work)
    cfg = json.loads(inputs.read_text())
    del cfg["network"]
    y = 4745405
    p = (325710, y)
    a = (325105, y)
    b = (326050, y)
    c = (326495, y)
    flows = gpd.GeoDataFrame(
        dict(
            from_node=[1, 2, 3, 5],
            to_node=[2, 3, 4, 2],
            levelpath_id=[100, 100, 100, 200],
            stream_order=[2, 2, 2, 1],
            terminal_flag=[0, 0, 1, 0],
        ),
        geometry=[
            LineString([a, p]),
            LineString([p, b]),
            LineString([b, c]),
            LineString([(325710, y + 185), p]),
        ],
        crs=cfg["working_crs"],
    )
    areas = gpd.GeoDataFrame(
        dict(ftype=[460]),
        geometry=[box(a[0] - 10, y - 12, b[0], y + 40)],
        crs=flows.crs,
    )

    flows.to_file(work / "flows.geojson")
    areas.to_file(work / "areas.geojson")
    cfg.update(
        nhd_flowlines="flows.geojson",
        nhd_areas="areas.geojson",
        nhd_aoi=cfg["source_aoi"],
    )
    inputs.write_text(json.dumps(cfg))
    with rasterio.open(work / "river.tif", "r+") as ds:
        mask = ds.read(1)
        mask[36:41, 55:87] = 0
        ds.write(mask, 1)
    out = work / "out"
    report = run_prepared(inputs_file=inputs, out_dir=out, cache_root=work / "cache")
    assert report["status"] == "ready"
    corrected = gpd.read_file(
        out / "wet_channel.gpkg", layer=RIVER_CANONICAL_FLOW_LAYER
    )
    edges = corrected.set_index("from_node")
    node = edges.geometry[1].coords[-1]
    assert node != p
    assert node == edges.geometry[2].coords[0] == edges.geometry[5].coords[-1]
    assert edges.loc[3, "nhdarea_supported"]
    assert np.allclose(edges.geometry.length, edges.length_m)


def test_channel_route_does_not_cross_a_dry_barrier():
    from globato.bathy.science.river.science.source_preparation.channel_geometry import (
        _wet_path,
    )

    water = np.ones((9, 12), dtype=bool)
    water[:, 5] = False
    assert _wet_path(water, (3, 2), (3, 9), (5, 5)) is None
    water[6, 5] = True
    path = _wet_path(water, (3, 2), (3, 9), (5, 5))
    assert water[tuple(path.T)].all()
    assert [6, 5] in path.tolist()


def test_channel_water_tiles_preserve_a_seam_and_an_island(
    tmp_path, monkeypatch, caplog
):
    from globato.bathy.science.river.science.source_preparation import (
        channel_geometry as channel,
    )

    with rasterio.open(
        tmp_path / "mask.tif",
        "w+",
        driver="GTiff",
        width=160,
        height=80,
        count=1,
        dtype="uint8",
        crs="EPSG:32619",
        transform=rasterio.transform.from_origin(325000, 4745800, 10, 10),
    ) as ds:
        mask = np.zeros(ds.shape, dtype="uint8")
        mask[35:45, 10:150] = 1
        mask[38:42, 76:84] = 0
        ds.write(mask, 1)
        line = LineString([(325105, 4745405), (326495, 4745405)])
        water = channel._WaterGrid(ds, ds.crs, line)
        original, edits = channel._route(line, water)
        assert edits
        (area,) = water.pieces(original)
        assert len(area.interiors) == 1
        monkeypatch.setattr(channel, "_TILE", 16)
        tiled, changes = channel._route(line, water)
        assert changes == edits and tiled.equals_exact(original, 0)
        (joined,) = water.pieces(tiled)
        assert joined.equals(area)
        monkeypatch.setattr(channel, "_MAX_WINDOW", 1)
        assert channel._route(line, water)[1] == []
        assert "exceed search budget" in caplog.text


def test_channel_edit_rejects_crossing_an_unrelated_branch():
    from globato.bathy.science.river.science.source_preparation.channel_geometry import (
        _move_reaches,
    )

    # The original reach misses the branch. Only the proposed detour crosses it.
    flows = gpd.GeoDataFrame(
        {"from_node": [1, 3], "to_node": [2, 4]},
        geometry=[LineString([(0, 0), (10, 0)]), LineString([(5, 1), (5, 3)])],
        index=[10, 20],
    )
    detour = LineString([(0, 0), (5, 2), (10, 0)])
    edits = [(0, 10, detour.length)]
    assert not _move_reaches(flows, [10], detour, edits, None)
    assert flows.geometry.at[10].length == 10
