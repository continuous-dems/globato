"""Exercise the actual Fetchez hook adapters when the repository is installed."""

import json
from types import SimpleNamespace
import numpy as np
import pytest
import rasterio

pytest.importorskip("fetchez.hooks")
from fetchez.spatial import Region
from globato.elevation import fusion
from globato.elevation.hooks.fusion.consistency import FusionConsistency
from globato.elevation.hooks.fusion.stack_combine import StackCombine
from globato.elevation.hooks.fusion.ms_quality import (
    MultiStackConsistencyWeight,
    MultiStackSupportWeight,
)


def _write(path, grid, z, count=10):
    state = fusion.FusionState.zeros(grid.shape)
    state["count"][:] = count
    state["weight_sum"][:] = count
    state["z_weighted_sum"][:] = z * count
    state["z2_weighted_sum"][:] = z * z * count
    state["x_weighted_sum"][:] = count * 0.5
    state["y_weighted_sum"][:] = count * 0.5
    with fusion.FusionStore.create(path, grid) as store:
        store.write(state)
    return state


@pytest.mark.parametrize("identity_order", [False, True])
def test_stack_combine_order_and_artifacts(tmp_path, identity_order):
    region = Region.from_list([0, 4, 0, 4], srs="EPSG:4326")
    grid = fusion.FusionGrid.from_region(region, 1)
    mod = SimpleNamespace(region=region)
    paths = [tmp_path / "a.tif", tmp_path / "b.tif"]
    states = [_write(paths[0], grid, 10), _write(paths[1], grid, 20)]
    entries = [(mod, {"artifacts": {"side-stack": str(path)}}) for path in paths]
    if identity_order:
        manifest = tmp_path / "contributions.json"
        manifest.write_text(
            json.dumps(
                {
                    "sources": [
                        {"output": str(paths[0]), "source_id": "B"},
                        {"output": str(paths[1]), "source_id": "A"},
                    ]
                }
            )
        )
        for _, entry in entries:
            entry["artifacts"]["stack_qc_contributions"] = str(manifest)
    # An alias of the first path must not be counted or registered again.
    alias = tmp_path / "alias.tif"
    alias.symlink_to(paths[0])
    entries.append((mod, {"artifacts": {"side-stack": str(alias)}}))
    hook = StackCombine(res=1, output=str(tmp_path / "stack.tif"), strategy="supercede")
    result = hook.run(entries)
    artifacts = result[0][1]["artifacts"]
    expected = states[1] if identity_order else states[0]
    np.testing.assert_array_equal(
        fusion.FusionState.from_dataset(artifacts["fusion-state"]).data, expected.data
    )
    with rasterio.open(artifacts["multi_stack"]) as src:
        np.testing.assert_array_equal(src.read(), fusion.finalize_block(expected))
    with rasterio.open(artifacts["fusion-state"]) as src:
        expected_order = paths[::-1] if identity_order else paths
        assert json.loads(src.tags()["GLOBATO_PROVENANCE"]) == [
            str(p.resolve()) for p in expected_order
        ]
    for _, entry in result:
        assert entry["artifacts"]["fusion-state"] == artifacts["fusion-state"]
    hook.teardown()


def test_consistency_hook_alias_registration_and_root(tmp_path):
    grid = fusion.FusionGrid.from_region(
        Region.from_list([0, 4, 0, 4], srs="EPSG:4326"), 1
    )
    a = tmp_path / "a.tif"
    b = tmp_path / "b.tif"
    c = tmp_path / "c.tif"
    for path, z in ((a, 10), (b, 10), (c, 210)):
        _write(path, grid, z)
    alias = tmp_path / "alias.tif"
    alias.symlink_to(a)
    entries = [
        (None, {"survey_id": group, "artifacts": {"side-stack": str(path)}})
        for path, group in ((a, "g"), (alias, "g"), (b, "g"), (c, "other"))
    ]
    qc_dir = tmp_path / "qc"
    hook = FusionConsistency(
        cache_dir=str(qc_dir), radius=1, min_peer_cells=1, hard=True, debug=True
    )
    result = hook.run(entries)
    assert (
        result[0][1]["artifacts"]["qc-side-stack"]
        == result[1][1]["artifacts"]["qc-side-stack"]
        == str(a.resolve())
    )
    assert (
        result[0][1]["metadata"]["fusion_consistency"]
        == result[1][1]["metadata"]["fusion_consistency"]
    )
    artifact = result[-1][1]["artifacts"]["qc-side-stack"]
    assert not fusion.FusionState.from_dataset(artifact).data.any()
    assert str(qc_dir) in artifact


def test_finalized_quality_hook_keeps_nonweight_bands():
    data = np.ones((7, 7, 7), dtype="float32")
    data[0] = 10
    data[1] = 10
    data[0, 3, 3] = 100
    data[1, 3, 3] = 1
    for hook in (
        MultiStackSupportWeight(radius=1, min_neighbors=3),
        MultiStackConsistencyWeight(radius=1, min_neighbors=3),
    ):
        actual = hook.process_chunk(data.copy(), -9999, {})
        assert actual[2, 3, 3] < data[2, 3, 3]
        np.testing.assert_array_equal(
            actual[[0, 1, 3, 4, 5, 6]], data[[0, 1, 3, 4, 5, 6]]
        )
