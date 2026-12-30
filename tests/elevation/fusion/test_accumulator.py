import numpy as np
import pytest
from rasterio import Affine
from rasterio.windows import Window
from click.testing import CliRunner
from globato.elevation import fusion as f
from globato.elevation.cli.fusion import fusion_group


def state(z, w):
    return f.FusionState(
        np.array([z * w, 1, w, z * z * w, w * w, 0.5 * w, 0.5 * w], dtype="f8")[
            :, None, None
        ]
    )


@pytest.mark.parametrize(
    "strategy,expected",
    [("mean", 17.5), ("weighted_mean", 17.5), ("mixed", 20), ("supercede", 20)],
)
def test_native_reduction(tmp_path, strategy, expected):
    grid = f.FusionGrid(1, 1, Affine(1, 0, 0, 0, -1, 1), None)
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(
        grid, path, strategy=strategy, weight_threshold="2", checkpoint=True
    ) as a:
        first = a.update_state(state(10, 1), Window(0, 0, 1, 1))
        second = a.update_state(state(20, 3), Window(0, 0, 1, 1))
        assert first.accepted.all() and second.accepted.all()
        assert bool(second.replaced.all()) == (strategy in {"mixed", "supercede"})
        np.testing.assert_allclose(a.store.read().finalize().z, expected)
        a.mark_registered("source")
        assert a.is_registered("source")
        a.seal_checkpoint()
    with f.FusionAccumulator(
        grid, path, strategy=strategy, weight_threshold="2", resume=True
    ) as a:
        assert a.is_registered("source")
        a.seal_checkpoint()
    with pytest.raises(ValueError, match="Resume"):
        f.FusionAccumulator(
            grid, path, strategy=strategy, weight_threshold="4", resume=True
        )


def test_ties_and_empty():
    a, b = state(10, 3), state(20, 3)
    for strategy in ("mixed", "supercede"):
        current = a.data.copy()
        result = f.FusionReduction(strategy).reduce(current, b.data)
        assert not result.replaced.any()
        assert bool(result.accepted.any()) == (strategy == "mixed")
        np.testing.assert_allclose(
            f.FusionState(current).finalize().z, 15 if strategy == "mixed" else 10
        )
        result = f.FusionReduction(strategy).reduce(current, np.zeros_like(current))
        assert not result.accepted.any()


def test_cli_and_batches(tmp_path):
    grid = f.FusionGrid(1, 1, Affine(1, 0, 0, 0, -1, 1), None)
    template = tmp_path / "grid.tif"
    f.initialize(template, grid)
    paths = []
    runner = CliRunner()
    for i, (z, w) in enumerate(((10, 1), (20, 3), (30, 3))):
        path = tmp_path / f"{i}.tif"
        result = runner.invoke(
            fusion_group,
            [
                "accumulate",
                "-",
                "--format",
                "xyzw",
                "--like",
                str(template),
                "-o",
                str(path),
                "--chunk-size",
                "1",
            ],
            input=f"0.5 0.5 {z} {w}\n",
        )
        assert result.exit_code == 0, result.output
        paths.append(path)
    one = tmp_path / "one.tif"
    many = tmp_path / "many.tif"
    f.reduce(paths, one, strategy="mixed", weight_threshold="2", max_open=1)
    result = runner.invoke(
        fusion_group,
        [
            "reduce",
            *map(str, paths),
            "--strategy",
            "mixed",
            "--weight-threshold",
            "2",
            "--max-open",
            "3",
            "-o",
            str(many),
        ],
    )
    assert result.exit_code == 0, result.output
    np.testing.assert_array_equal(
        f.FusionState.from_dataset(one).data, f.FusionState.from_dataset(many).data
    )
    np.testing.assert_allclose(f.FusionState.from_dataset(one).finalize().z, 25)
    final = tmp_path / "final.tif"
    f.finalize(one, final, statistics=True, tags={"VERSION": "test"})
    np.testing.assert_allclose(f.FinalizedFusion.from_dataset(final).z, 25)


def test_late_failure(tmp_path):
    grid = f.FusionGrid(1, 1, Affine(1, 0, 0, 0, -1, 1), None)
    a, b, out = (tmp_path / name for name in ("a.tif", "b.tif", "out.tif"))
    f.initialize(a, grid)
    f.initialize(b, f.FusionGrid(2, 1, grid.transform, None))
    f.initialize(out, grid)
    before = out.read_bytes()
    with pytest.raises(ValueError):
        f.reduce([a, b], out, max_open=1, overwrite=True)
    assert out.read_bytes() == before
