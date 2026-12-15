import json

import numpy as np
import pytest
import rasterio
from click.testing import CliRunner
from rasterio import Affine
from rasterio.windows import Window

from globato.elevation import fusion as f
from globato.elevation.cli.fusion import fusion_group


@pytest.fixture
def grid():
    return f.FusionGrid(19, 17, Affine(0.01, 0, -118, 0, -0.02, 34), "EPSG:4326")


def observation(z, w, u, shape=(1, 1)):
    return f.FusionState(
        np.broadcast_to(
            np.array([z * w, 1, w, z * z * w, (w * u) ** 2, -118 * w, 34 * w])[
                :, None, None
            ],
            (7, *shape),
        ).copy()
    )


def test_state():
    a, b = observation(-100, 2, 3), observation(-200, 1, 4)
    c = a.add(b)
    stats = c.finalize()
    np.testing.assert_allclose(stats.z, -400 / 3)
    np.testing.assert_allclose(stats.mean_weight, 1.5)
    np.testing.assert_allclose(stats.uncertainty, np.sqrt(52) / 3)
    np.testing.assert_allclose(stats.stddev, np.sqrt(20000 / 9))
    np.testing.assert_array_equal(c.subtract(b).data, a.data)
    np.testing.assert_array_equal(a.add(f.FusionState.zeros(a.shape)).data, a.data)
    np.testing.assert_array_equal(
        c.reweight(0.5).data[:, 0, 0],
        c.data[:, 0, 0] * [0.5, 1, 0.5, 0.5, 0.25, 0.5, 0.5],
    )
    assert c.reweight(0).has_observations()
    assert not c.reweight(0).valid_mask().any()
    assert not c.reject(np.ones(c.shape, bool)).data.any()
    np.testing.assert_array_equal(f.merge_fusion_states(a.to_mapping(), b).data, c.data)
    with pytest.raises(ValueError):
        a.add(f.FusionState.zeros((2, 1)))
    with pytest.raises(ValueError):
        a.reweight(-1)


@pytest.mark.parametrize("sparse", [True, False])
def test_storage(tmp_path, grid, sparse):
    path = tmp_path / "state.tif"
    with f.FusionStore.create(path, grid, sparse=sparse, block_size=16) as store:
        assert not store.read().data.any()
        assert store.grid == grid
        assert f.FusionGrid.from_profile(store.dataset.profile) == grid
        store.write(observation(-100, 2, 3), Window(18, 16, 1, 1))
        with pytest.raises(ValueError):
            store.write(observation(-100, 2, 3), Window(0, 0, 2, 2))
        with pytest.raises(ValueError):
            store.read(Window(18, 16, 2, 2))
    f.validate([path], deep=True)
    assert f.inspect(path, stats=True)["statistics"]["observation_count"] == 1
    assert f.FusionState.from_dataset(path).shape == grid.shape
    assert f.inspect(path)["schema_errors"] == []


def test_operations_and_cli(tmp_path, grid):
    a, b, c, d = [tmp_path / (s + ".tif") for s in "abcd"]
    for path, z, w, u in [(a, -100, 2, 3), (b, -200, 1, 4)]:
        with f.FusionStore.create(path, grid, block_size=16) as store:
            store.write(observation(z, w, u), Window(18, 16, 1, 1))
    runner = CliRunner()

    def run(*args, code=0):
        result = runner.invoke(fusion_group, [str(v) for v in args])
        assert result.exit_code == code, (result.output, result.exception)
        return result.output

    run("combine", a, b, "-o", c)
    run("validate", a, b, c, "--deep")
    assert json.loads(run("compare", c, c))["equal"]
    run("compare", a, c, code=1)
    run("combine", a, a, "-o", d, code=1)
    assert not d.exists()
    run("finalize", c, "-o", d)
    with rasterio.open(d) as src:
        assert src.tags()["GLOBATO_DATATYPE"] == "MULTI_STACK"
        assert src.descriptions == f.MULTISTACK_BANDS
        np.testing.assert_allclose(
            src.read(window=Window(18, 16, 1, 1))[:, 0, 0],
            [-400 / 3, 2, 1.5, np.sqrt(52) / 3, np.sqrt(20000 / 9), -118, 34],
            rtol=1e-6,
        )
        assert np.all(src.read(window=Window(0, 0, 1, 1)) == -9999)
    run("validate", d, "--deep")
    empty = tmp_path / "empty.tif"
    run("init", "--like", a, "-o", empty)
    assert (
        json.loads(run("info", empty, "--stats", "--json"))["statistics"][
            "occupied_cells"
        ]
        == 0
    )
    run("init", "--like", a, "-o", empty, code=1)
    run("finalize", a, "-o", a, "--overwrite", code=1)


def test_incompatible(tmp_path, grid):
    a, b, c = [tmp_path / f"{s}.tif" for s in "abc"]
    f.initialize(a, grid)
    f.initialize(
        b,
        f.FusionGrid(
            grid.width, grid.height, grid.transform * Affine.translation(1, 0), grid.crs
        ),
    )
    with pytest.raises(ValueError, match="transform"):
        f.combine([a, b], c)
    assert not c.exists()


def test_grid_from_region():
    spatial = pytest.importorskip("fetchez.spatial")
    region = spatial.Region.from_list([-118, -117.75, 33, 33.25], srs="EPSG:4326")
    inc = spatial.parse_increment("1s", crs="EPSG:4326")
    w, h, gt = region.geo_transform(x_inc=inc, y_inc=inc, node="grid")
    grid = f.FusionGrid.from_region(region, "1s")
    assert grid.shape == (h, w)
    assert grid.transform == Affine.from_gdal(*gt)


def test_validation_errors(tmp_path, grid):
    path = tmp_path / "bad.tif"
    with f.FusionStore.create(path, grid) as store:
        state = f.FusionState.zeros((1, 1))
        state["count"][0, 0] = -1
        store.write(state, Window(0, 0, 1, 1))
    f.validate([path])
    with pytest.raises(ValueError, match="count"):
        f.validate([path], deep=True)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(GLOBATO_FUSION_VERSION="99")
    with pytest.raises(ValueError, match="version"):
        f.validate([path])


def test_failed_publication_preserves_existing(tmp_path):
    from globato.elevation.fusion.storage import staged_output

    path = tmp_path / "existing.tif"
    path.write_bytes(b"original")
    with pytest.raises(RuntimeError):
        with staged_output(path, overwrite=True) as work:
            work.write_bytes(b"incomplete")
            raise RuntimeError("interrupted")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_finalized_contract(tmp_path, grid):
    path, output = tmp_path / "state.tif", tmp_path / "final.tif"
    with f.FusionStore.create(path, grid) as store:
        state = f.FusionState.zeros(grid.shape)
        state.data[:, 0, 0] = observation(-100, 2, 3).data[:, 0, 0]
        state.data[:, 0, 1] = observation(-200, 1, 4).reweight(0).data[:, 0, 0]
        store.write(state)
        original = state.data.copy()
        expected = state.finalize().to_array()
        np.testing.assert_array_equal(f.finalize_block(state), expected)
        np.testing.assert_array_equal(f.finalize_block(state.data), expected)
        np.testing.assert_array_equal(state.to_multistack(), expected)
        np.testing.assert_array_equal(state.data, original)
        np.testing.assert_array_equal(
            f.FusionState.from_dataset(store.dataset).data, original
        )
        assert not store.dataset.closed
    f.finalize(path, output)
    with rasterio.open(output) as src:
        assert f.detect_fusion_datatype(src) == f.FINALIZED_FUSION_DATATYPE
        assert f.fusion_schema_errors(src) == []
        final = f.FinalizedFusion.from_dataset(src)
        assert not src.closed
        assert final.valid.sum() == 1
        assert final.weight[0, 0] == 2
        assert final.weight_sum[0, 0] == 2
        assert np.isnan(final.count[0, 1])
        np.testing.assert_array_equal(final.to_array(), expected)
        np.testing.assert_array_equal(final.copy().to_array(), expected)
        np.testing.assert_array_equal(src.read(), expected)
        with pytest.raises(ValueError):
            f.FusionState.from_dataset(src)
        assert not src.closed
    with rasterio.open(path) as src:
        with pytest.raises(ValueError):
            f.FinalizedFusion.from_dataset(src)
        assert not src.closed
    f.validate([path, output], deep=True)
    stats = f.inspect(output, stats=True)["statistics"]
    assert stats["occupied_cells"] is None
    assert stats["valid_cells"] == 1
    assert stats["observation_count"] == 1
    assert f.inspect(path, stats=True)["statistics"]["observation_count"] == 2
    result = CliRunner().invoke(
        fusion_group, ["info", str(output), "--stats", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["schema_errors"] == []
    with pytest.raises(ValueError):
        f.combine([output], tmp_path / "bad.tif")


def test_batch_order_and_cleanup(tmp_path, grid, monkeypatch):
    from contextlib import contextmanager

    paths = []
    # Cancellation-sensitive order: (1e16 + 1) + (-1e16) + 1 == 1.
    for i, z in enumerate([1e16, 1, -1e16, 1]):
        path = tmp_path / f"s{i}.tif"
        paths.append(path)
        with f.FusionStore.create(path, grid) as store:
            store.write(observation(z, 1, 1), Window(0, 0, 1, 1))
    original_open = f.FusionStore.open
    active = peak = 0

    @contextmanager
    def counted(path, mode="r", **kwargs):
        nonlocal active, peak
        with original_open(path, mode, **kwargs) as store:
            if mode == "r":
                active += 1
                peak = max(peak, active)
            try:
                yield store
            finally:
                if mode == "r":
                    active -= 1

    # Instrument only reader opens; create() requires a real writable store.
    def opened(path, mode="r", **kwargs):
        if mode == "r":
            return counted(path, mode, **kwargs)
        return original_open(path, mode, **kwargs)

    monkeypatch.setattr(f.FusionStore, "open", opened)
    outputs = []
    for n in (1, 2, 4):
        peak = 0
        output = tmp_path / f"out{n}.tif"
        f.combine(paths, output, max_open=n)
        assert active == 0 and peak <= n
        outputs.append(output)
    for output in outputs:
        with rasterio.open(output) as src:
            assert src.read(1)[0, 0] == 1
    assert f.compare(outputs[0], outputs[1])["equal"]
    assert f.compare(outputs[0], outputs[2])["equal"]
    # Failure in a late batch must not replace an existing output.
    bad = tmp_path / "incompatible.tif"
    f.initialize(bad, f.FusionGrid(1, 1, grid.transform, grid.crs))
    before = outputs[0].read_bytes()
    with pytest.raises(ValueError, match="dimensions"):
        f.combine([*paths, bad], outputs[0], max_open=1, overwrite=True)
    assert active == 0
    assert outputs[0].read_bytes() == before
    assert not list(tmp_path.glob(".out1-*"))


def test_reduced_descriptor_limit(tmp_path, grid):
    import os
    import subprocess
    import sys

    pytest.importorskip("resource")
    paths = []
    for i in range(45):
        path = tmp_path / f"{i}.tif"
        paths.append(str(path))
        f.initialize(path, grid)
    output = tmp_path / "combined.tif"
    code = """
import resource, sys
from globato.elevation import fusion as f
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (32, hard))
f.combine(sys.argv[2:], sys.argv[1])
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(output), *paths],
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    f.validate([output], deep=True)


@pytest.mark.parametrize(
    "crs",
    ["EPSG:4326", "EPSG:26910", "EPSG:4979", "EPSG:6349", "EPSG:26910+5703", None],
)
def test_crs_storage_roundtrip(tmp_path, crs):
    grid = f.FusionGrid(8, 6, Affine(2, 0, 500000, 0, -3, 4000000), crs)
    path = tmp_path / "state.tif"
    f.initialize(path, grid)
    assert f.FusionGrid.from_dataset(path) == grid
    assert f.FusionGrid.from_profile(grid.to_profile()) == grid


@pytest.mark.parametrize(
    "crs",
    ["EPSG:4326", "EPSG:26910", "EPSG:4979", "EPSG:6349", "EPSG:26910+5703", None],
)
def test_region_crs_roundtrip(crs):
    spatial = pytest.importorskip("fetchez.spatial")
    from rasterio.crs import CRS

    # Exactly representable increments avoid incidental rounding differences.
    bounds = (
        [500000, 500016, 4000000, 4000018]
        if crs and CRS.from_user_input(crs).is_projected
        else [-118, -117, 33, 34]
    )
    region = spatial.Region.from_list(bounds, srs=crs)
    grid = f.FusionGrid.from_region(region, 0.125, 0.25)
    assert grid.crs == (CRS.from_user_input(crs) if crs else None)
    restored = grid.region
    assert (CRS.from_user_input(restored.srs) if restored.srs else None) == grid.crs
    assert f.FusionGrid.from_region(restored, *grid.resolution) == grid


def test_finalized_schema_and_deep_validation(tmp_path, grid):
    path = tmp_path / "legacy.tif"
    profile = grid.to_profile()
    profile.update(dtype="float32", nodata=-9999)
    state = observation(-100, 2, 3, shape=grid.shape)
    with rasterio.open(path, "w", **profile) as dst:
        dst.update_tags(GLOBATO_DATATYPE="MULTI_STACK")  # legacy, no version tag
        for i, name in enumerate(f.FINALIZED_FUSION_BANDS, 1):
            dst.set_band_description(i, name)
        dst.write(f.finalize_block(state))
    f.validate([path], deep=True)
    with rasterio.open(path, "r+") as dst:
        dst.write(np.full(grid.shape, -1, dtype=np.float32), 4)
    with pytest.raises(ValueError, match="negative uncertainty"):
        f.validate([path], deep=True)
    with rasterio.open(path, "r+") as dst:
        dst.set_band_description(1, "wrong")
    assert f.inspect(path)["schema_errors"]
    with pytest.raises(ValueError, match="band schema"):
        f.validate([path])


def test_finalized_mapping_and_precision():
    final = observation(-123.456789, 2, 3).finalize()
    reconstructed = f.FinalizedFusion.from_mapping(
        final.to_mapping(), valid=final.valid
    )
    np.testing.assert_array_equal(
        reconstructed.to_array(dtype="float64"), final.to_array(dtype="float64")
    )
    assert final.to_array(dtype="float64").dtype == np.float64
    assert final.to_array().dtype == np.float32
    assert f.FINALIZED_FUSION_BANDS is f.MULTISTACK_BANDS
    assert f.FUSION_STATE_BANDS is f.FUSION_BANDS
    with pytest.raises(ValueError):
        final.to_array(dtype="int32")
    with pytest.raises(ValueError):
        f.FinalizedFusion.from_mapping(final.to_mapping(), valid=np.ones((2, 2), bool))


def test_combine_duplicate_hardlink(tmp_path, grid):
    import os

    path, alias = tmp_path / "a.tif", tmp_path / "alias.tif"
    f.initialize(path, grid)
    os.link(path, alias)
    with pytest.raises(ValueError, match="Duplicate"):
        f.combine([path, alias], tmp_path / "out.tif")
