import numpy as np
from click.testing import CliRunner
from rasterio import Affine
from globato.elevation import fusion
from globato.elevation.cli.fusion import fusion_group
from globato.elevation.fusion.pixels import PointPixels


def test_dump_text_and_global_accumulation(tmp_path):
    grid = fusion.FusionGrid(2, 2, Affine(1, 0, 0, 0, -1, 2), "EPSG:4326")
    template = tmp_path / "template.tif"
    fusion.initialize(template, grid)
    text = "0.25 1.5 10 1 2\n0.75 1.5 20 3 4\n"
    runner = CliRunner()
    raw = runner.invoke(
        fusion_group,
        ["dump", "-", "--format", "xyzwu", "--chunk-size", "1"],
        input=text,
    )
    assert raw.exit_code == 0, raw.output
    assert len(raw.output.splitlines()) == 2
    merged = runner.invoke(
        fusion_group,
        [
            "dump",
            "-",
            "--format",
            "xyzwu",
            "--like",
            str(template),
            "--chunk-size",
            "1",
        ],
        input=text,
    )
    assert merged.exit_code == 0, merged.output
    vals = np.fromstring(merged.output, sep=" ")
    np.testing.assert_allclose(vals, [0.625, 1.5, 17.5, 2, np.sqrt(148) / 4])
    summed = runner.invoke(
        fusion_group,
        ["dump", "-", "--format", "xyzwu", "--like", str(template), "--weight", "sum"],
        input=text,
    )
    assert summed.exit_code == 0, summed.output
    assert np.fromstring(summed.output, sep=" ")[3] == 4


def test_dump_raster_contracts(tmp_path):
    grid = fusion.FusionGrid(2, 2, Affine(1, 0, 0, 0, -1, 2), "EPSG:4326")
    state_path, final_path = tmp_path / "state.tif", tmp_path / "final.tif"
    points = np.array([(0.5, 1.5, 10.0, 2.0, 0.5)], dtype=[(n, "f8") for n in "xyzwu"])
    state, _ = PointPixels(grid).accumulate(points)
    full = fusion.FusionState.zeros(grid.shape)
    full.data[:, :1, :1] = state.data
    with fusion.FusionStore.create(state_path, grid) as store:
        store.write(full)
    fusion.finalize(state_path, final_path)
    runner = CliRunner()
    for path in (state_path, final_path):
        result = runner.invoke(fusion_group, ["dump", str(path), "--format", "fusion"])
        assert result.exit_code == 0, result.output
        np.testing.assert_allclose(
            np.fromstring(result.output, sep=" "), [0.5, 1.5, 10, 2, 0.5]
        )
    assert list(PointPixels(grid).dump(points[:0])) == []


def test_dump_failure_does_not_publish(tmp_path):
    path = tmp_path / "out.xyz"
    result = CliRunner().invoke(
        fusion_group,
        ["dump", "-", "-o", str(path), "--chunk-size", "1"],
        input="1 2 3\ninvalid\n",
    )
    assert result.exit_code != 0
    assert not path.exists()
