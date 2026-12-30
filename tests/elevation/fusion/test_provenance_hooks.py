"""Real Fetchez integration; run in the Globato development environment."""

from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import rasterio

pytest.importorskip("fetchez.hooks")
from fetchez.spatial import Region
from globato.elevation import fusion
from globato.elevation.provenance import read_manifest, render_manifest
from globato.elevation.hooks.fusion.stack_combine import StackCombine
from globato.elevation.hooks.provenance.fusion_provenance import FusionProvenance


def test_stack_combine_live_and_replay(tmp_path):
    region = Region.from_list([0, 4, 0, 4], srs="EPSG:4326")
    grid = fusion.FusionGrid.from_region(region, 1)
    mod = SimpleNamespace(region=region, name="test", weight=1)
    entries = []
    for key, weight in [("a", 1), ("b", 5)]:
        path = tmp_path / (key + ".tif")
        state = fusion.FusionState.zeros(grid.shape)
        state["count"][:] = 1
        state["weight_sum"][:] = weight
        state["z_weighted_sum"][:] = 10 * weight
        state["z2_weighted_sum"][:] = 100 * weight
        with fusion.FusionStore.create(path, grid) as store:
            store.write(state)
        entries.append(
            (
                mod,
                {
                    "dst_fn": str(path),
                    "url": "https://example.org/" + key,
                    "artifacts": {"side-stack": str(path)},
                },
            )
        )
    result = StackCombine(
        res=1,
        output=str(tmp_path / "stack.tif"),
        strategy="supercede",
        provenance_dir=str(tmp_path / "live"),
    ).run(entries)
    manifest = Path(result[0][1]["artifacts"]["spatial-provenance"])
    record = read_manifest(manifest.parent)
    assert record["method"] == "ordered-reduction-events"
    live_vrt = tmp_path / "live.vrt"
    render_manifest(manifest.parent, output=live_vrt)
    replay_vrt = tmp_path / "replay.vrt"
    FusionProvenance(
        stage="stack",
        tracking="replay",
        state_dir=str(tmp_path / "replay"),
        output=str(replay_vrt),
    ).run(result)
    with rasterio.open(live_vrt) as a, rasterio.open(replay_vrt) as b:
        assert a.count == b.count == 1
        np.testing.assert_array_equal(a.read(), b.read())


def test_direct_multistack_live_tracking(tmp_path):
    from globato.elevation.hooks.fusion.multi_stack import MultiStackHook

    region = Region.from_list([0, 4, 0, 4], srs="EPSG:4326")
    grid = fusion.FusionGrid.from_region(region, 1)
    x, y = grid.transform * (0.5, 0.5)
    mod = SimpleNamespace(region=region, name="test", weight=1)
    entries = []
    for key, w in [("a", 1), ("b", 5)]:
        points = np.array([(x, y, 10.0, w)], dtype=[(name, "f8") for name in "xyzw"])
        entries.append(
            (
                mod,
                {
                    "url": "https://example.org/" + key,
                    "dst_fn": key + ".xyz",
                    "stream_type": "point-stream",
                    "data_type": "point-stream",
                    "stream": iter([points]),
                },
            )
        )
    hook = MultiStackHook(
        res=1,
        crs="EPSG:4326",
        output=str(tmp_path / "out.tif"),
        state=str(tmp_path / "state.tif"),
        strategy="supercede",
        resume=False,
        provenance_dir=str(tmp_path / "live"),
    )
    hook.run(entries)
    for _, entry in entries:
        list(entry["stream"])
    hook.teardown()
    manifest = Path(entries[0][1]["artifacts"]["spatial-provenance"])
    record = read_manifest(manifest.parent)
    assert record["method"] == "ordered-reduction-events"
    assert all(item["key_kind"] == "legacy_registration" for item in record["masks"])
    vrt = tmp_path / "sources.vrt"
    render_manifest(manifest.parent, output=vrt)
    with rasterio.open(vrt) as src:
        assert src.count == 1 and np.count_nonzero(src.read(1)) == 1
        assert "example.org/b" in src.tags(1)["GLOBATO_SOURCE_ID"]
