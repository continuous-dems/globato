import json
from pathlib import Path
import numpy as np
import pytest
import rasterio
from rasterio import Affine
from rasterio.windows import Window
from click.testing import CliRunner
from globato.elevation import fusion as f
from globato.elevation.provenance import (
    GenerationTracker,
    MaskSet,
    build_provenance,
    render_manifest,
    read_manifest,
)
from globato.elevation.cli.fusion import fusion_group
from globato.elevation.cli.provenance import provenance_group


def grid():
    return f.FusionGrid(3, 2, Affine(1, 0, 0, 0, -1, 2), "EPSG:4326")


def state(weight, z=10):
    s = f.FusionState.zeros(grid().shape)
    s["count"][:] = 1
    s["weight_sum"][:] = weight
    s["z_weighted_sum"][:] = weight * z
    s["z2_weighted_sum"][:] = weight * z * z
    return s


def make(path, weight, key):
    with f.FusionStore.create(path, grid()) as store:
        store.write(state(weight))
    f.write_lineage(
        path,
        f.make_lineage(
            grid(),
            "side-stack",
            [{"role": "observations", "dataset_id": key}],
            contribution=key,
        ),
    )
    return path


@pytest.mark.parametrize("storage", ["memory", "disk"])
@pytest.mark.parametrize(
    "strategy,expected",
    [
        ("mean", {"a", "b", "c", "d"}),
        ("weighted_mean", {"a", "b", "c", "d"}),
        ("mixed", {"c", "d"}),
        ("supercede", {"c"}),
    ],
)
def test_generations(tmp_path, storage, strategy, expected):
    g = grid()
    win = Window(0, 0, 3, 2)
    tracker = GenerationTracker(g, tmp_path / "generations", storage=storage)
    with (
        f.FusionAccumulator(
            g,
            tmp_path / "tracked.tif",
            strategy=strategy,
            weight_threshold="1/10",
            observer=tracker,
        ) as a,
        f.FusionAccumulator(
            g, tmp_path / "plain.tif", strategy=strategy, weight_threshold="1/10"
        ) as b,
    ):
        for key, weight in [("a", 2), ("b", 3), ("c", 12), ("d", 12)]:
            a.update_state(state(weight), win, key)
            b.update_state(state(weight), win)
        np.testing.assert_array_equal(a.store.read().data, b.store.read().data)
    masks = MaskSet.from_grid(g, None, output_dir=tmp_path / "masks", resume=False)
    tracker.materialize(masks)
    actual = set()
    for key, path in masks.masks.items():
        with rasterio.open(path) as src:
            if src.read(1).any():
                actual.add(key)
    assert actual == expected


def test_replay_manifest_and_render(tmp_path):
    a = make(tmp_path / "a.tif", 2, "a")
    b = make(tmp_path / "b.tif", 12, "b")
    collection = f.FusionCollection([a, b])
    target = tmp_path / "target.tif"
    collection.reduce(target, strategy="supercede", max_open=1)
    directory = tmp_path / "provenance"
    record = build_provenance(
        collection, directory, stage="stack", target=target, max_open=1
    )
    assert record["method"] == "verified-ordered-replay"
    assert [r["contribution_id"] for r in record["masks"]] == ["a", "b"]
    # Renderer must not require any original numerical artifact.
    for path in (a, b, target):
        path.unlink()
        f.lineage_path(path).unlink()
    moved = tmp_path / "relocated"
    directory.rename(moved)
    vrt = tmp_path / "out.vrt"
    render_manifest(moved, output=vrt)
    with rasterio.open(vrt) as src:
        assert src.count == 1 and src.tags(1)["GLOBATO_SOURCE_ID"] == "b"
        assert np.all(src.read(1) == 1)
    mask = moved / record["masks"][0]["mask"]
    with rasterio.open(mask, "r+") as dst:
        dst.write(np.ones(grid().shape, dtype="uint8"), 1)
    with pytest.raises(ValueError, match="modified mask"):
        render_manifest(moved, output=tmp_path / "bad.vrt")


def test_replay_wrong_order_and_changed_state(tmp_path):
    a = make(tmp_path / "a.tif", 2, "a")
    b = make(tmp_path / "b.tif", 2, "b")
    target = tmp_path / "target.tif"
    f.FusionCollection([a, b]).reduce(target, strategy="supercede")
    with pytest.raises(ValueError, match="Ordered collection"):
        build_provenance(
            f.FusionCollection([b, a]), tmp_path / "wrong", stage="stack", target=target
        )
    assert not (tmp_path / "wrong").exists()
    with rasterio.open(target, "r+") as dst:
        dst.write(np.zeros(grid().shape), 1)
    with pytest.raises(ValueError, match="does not reproduce"):
        build_provenance(
            f.FusionCollection([a, b]),
            tmp_path / "changed",
            stage="stack",
            target=target,
        )
    assert not (tmp_path / "changed").exists()


def test_observer_failure_and_resume(tmp_path):
    def fail(event):
        raise RuntimeError("failed")

    path = tmp_path / "state.tif"
    g = grid()
    with f.FusionAccumulator(g, path, observer=fail) as a:
        with pytest.raises(ValueError, match="identity"):
            a.update_state(state(1), Window(0, 0, 3, 2))
        with pytest.raises(RuntimeError, match="failed"):
            a.update_state(state(1), Window(0, 0, 3, 2), "a")
        with pytest.raises(RuntimeError, match="discard"):
            a.finalize(tmp_path / "out.tif")
    with pytest.raises(ValueError, match="checkpoint"):
        f.FusionAccumulator(g, path, resume=True, observer=fail)


def test_source_cli_and_vector(tmp_path):
    a = make(tmp_path / "a.tif", 0, "a")  # observed count, even with zero weight
    directory = tmp_path / "prov"
    runner = CliRunner()
    result = runner.invoke(provenance_group, ["build", str(a), "-o", str(directory)])
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["method"] == "observed-count"
    result = runner.invoke(provenance_group, ["info", str(directory)])
    assert result.exit_code == 0 and json.loads(result.stdout) == record
    vrt = tmp_path / "out.vrt"
    result = runner.invoke(provenance_group, ["render", str(directory), "-o", str(vrt)])
    assert result.exit_code == 0, result.output
    with rasterio.open(vrt) as src:
        assert np.all(src.read(1) == 1)
    pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    import geopandas as gpd

    gpkg = tmp_path / "out.gpkg"
    render_manifest(directory, vector_output=gpkg, qgis_style=False)
    assert len(gpd.read_file(gpkg)) == 1


def test_grid_validation(tmp_path):
    g = grid()
    masks = MaskSet.from_grid(g, None, output_dir=tmp_path / "masks")
    path = masks.register("a")
    with rasterio.open(path, "r+") as dst:
        dst.crs = "EPSG:3857"
    assert not masks._validate(path, "a")


def test_reaccepted_source_overlapping_windows(tmp_path):
    g = grid()
    tracker = GenerationTracker(g, tmp_path / "tracker", storage="disk")
    win = Window(0, 0, 3, 2)
    with f.FusionAccumulator(
        g,
        tmp_path / "state.tif",
        strategy="mixed",
        weight_threshold="1/10",
        observer=tracker,
    ) as acc:
        acc.update_state(state(2), win, "a")
        cell = Window(1, 0, 1, 1)
        acc.update_state(f.FusionState(state(12).data[:, :1, :1]), cell, "b")
        acc.update_state(f.FusionState(state(12).data[:, :1, :1]), cell, "a")
    from globato.elevation.provenance import publish_tracker

    record = publish_tracker(
        tracker,
        tmp_path / "prov",
        tmp_path / "state.tif",
        inputs=[{"legacy_registration": "a"}, {"legacy_registration": "b"}],
    )
    assert all(item["key_kind"] == "legacy_registration" for item in record["masks"])
    for item in record["masks"]:
        with rasterio.open(tmp_path / "prov" / item["mask"]) as src:
            actual = src.read(1)
        expected = (
            np.ones(g.shape, dtype="uint8")
            if item["mask_key"] == "a"
            else np.array([[0, 1, 0], [0, 0, 0]], dtype="uint8")
        )
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("storage", ["disk", "memory"])
def test_legacy_tiers_and_coverage(tmp_path, storage):
    from globato.elevation.provenance.tiers import (
        DiskStackTierState,
        MemoryStackTierState,
        materialize_tier_masks,
    )
    from globato.elevation.provenance.coverage import write_legacy_coverage

    a = make(tmp_path / "a.tif", 2, "a")
    b = make(tmp_path / "b.tif", 12, "b")
    target = tmp_path / "target.tif"
    f.FusionCollection([a, b]).reduce(target, strategy="mixed", weight_threshold="1/10")
    tier = (
        DiskStackTierState(target, tmp_path / "tier", resume=False)
        if storage == "disk"
        else MemoryStackTierState(target)
    )
    for key, path in [("a", a), ("b", b)]:
        with f.FusionStore.open(path) as store:
            for window in store.windows():
                s = store.read(window)
                tier.update(
                    tier.register(key), window, tier.encode(s["count"], s["weight_sum"])
                )
    winner = tier.build_winner_state(tmp_path / "winner")
    masks = MaskSet.from_grid(grid(), None, output_dir=tmp_path / "masks", resume=False)
    materialize_tier_masks(tier, masks, winner)
    assert not (tmp_path / "masks" / Path(masks.masks["a"]).name).exists()
    with rasterio.open(masks.masks["b"]) as src:
        assert np.all(src.read(1) == 1)
    legacy = MaskSet.from_grid(
        grid(), None, output_dir=tmp_path / "legacy", resume=False
    )
    for key, path in [("a", a), ("b", b)]:
        mask = legacy.register(key)
        with rasterio.open(path) as src, rasterio.open(target) as dst:
            write_legacy_coverage(
                src, dst, mask, stage="stack", strategy="mixed", tiers=[1, 10]
            )
        with rasterio.open(mask) as src:
            assert np.all(src.read(1) == (1 if key == "b" else 0))


def test_reduce_cli_live_tracking(tmp_path):
    a = make(tmp_path / "a.tif", 2, "a")
    b = make(tmp_path / "b.tif", 12, "b")
    target = tmp_path / "target.tif"
    directory = tmp_path / "live"
    runner = CliRunner()
    result = runner.invoke(
        fusion_group,
        [
            "reduce",
            str(a),
            str(b),
            "--strategy",
            "supercede",
            "--max-open",
            "1",
            "--provenance-dir",
            str(directory),
            "-o",
            str(target),
        ],
    )
    assert result.exit_code == 0, result.output
    record = read_manifest(directory)
    assert record["method"] == "ordered-reduction-events"
    assert record["target"]["artifact_id"] == f.read_lineage(target)["artifact_id"]
    vrt = tmp_path / "out.vrt"
    render_manifest(directory, output=vrt)
    with rasterio.open(vrt) as src:
        assert src.count == 1 and src.tags(1)["GLOBATO_SOURCE_ID"] == "b"
