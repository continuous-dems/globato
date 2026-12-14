import json

import numpy as np
import pytest
import rasterio
from click.testing import CliRunner
from rasterio import Affine
from rasterio.windows import Window

from globato.elevation import fusion as f
from globato.elevation.cli.fusion import fusion_group
from globato.elevation.fusion import (
    FusionState,
    finalize_block,
)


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
    run("validate", d, code=1)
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
    region = spatial.Region.from_list([-118, -117.75, 33, 33.25])
    inc = spatial.parse_increments("1s", crs="EPSG:4326")
    w, h, gt = region.geo_transform(x_inc=inc, y_inc=inc, node="grid")
    grid = f.FusionGrid.from_region(region, "1s", crs="EPSG:4326")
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


def test_finalize_block():
    state = FusionState.zeros((2, 2))

    state["count"][0, 0] = 2
    state["weight_sum"][0, 0] = 4
    state["z_weighted_sum"][0, 0] = 40
    state["z2_weighted_sum"][0, 0] = 416
    state["weighted_uncertainty_sq"][0, 0] = 4
    state["x_weighted_sum"][0, 0] = 8
    state["y_weighted_sum"][0, 0] = 12

    original = state.data.copy()

    result = finalize_block(state)

    assert result.shape == (7, 2, 2)
    assert result.dtype == np.float32

    np.testing.assert_allclose(
        result[:, 0, 0],
        [
            10,  # elevation
            2,  # count
            2,  # mean weight
            0.5,  # uncertainty
            2,  # stddev
            2,  # x
            3,  # y
        ],
    )

    assert np.all(result[:, 1, 1] == -9999)

    # Finalization must not modify the input.
    np.testing.assert_array_equal(state.data, original)


def test_finalize_block_interfaces():
    state = FusionState.zeros((2, 2))

    expected = finalize_block(state, ndv=-999)

    np.testing.assert_array_equal(
        finalize_block(state.data, ndv=-999),
        expected,
    )

    np.testing.assert_array_equal(
        state.to_multistack(ndv=-999),
        expected,
    )
