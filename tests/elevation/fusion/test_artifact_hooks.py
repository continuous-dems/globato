"""Live hook integration using Fetchez's ArtifactCatalog and ArtifactCache."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rasterio import Affine
from rasterio.windows import Window

pytest.importorskip("fetchez.hooks")
from fetchez.artifacts import ArtifactCatalog
from fetchez.core import FetchCancelled
from globato.elevation import fusion
from globato.elevation.artifacts import side_stack_cache, verify_fusion_receipt
from globato.elevation.hooks.fusion.side_stack import SideStackGenerate, _cache_hit


def setup_stream():
    grid = fusion.FusionGrid(3, 2, Affine(1, 0, 0, 0, -1, 2), "EPSG:4326")
    state = fusion.FusionState.zeros(grid.shape)
    state["count"][:] = 1
    state["weight_sum"][:] = 1
    state["z_weighted_sum"][:] = 10
    state["z2_weighted_sum"][:] = 100
    window = Window(0, 0, grid.width, grid.height)
    return (
        grid,
        state,
        [grid.to_profile(), (window, window, state.data, None, grid.transform)],
    )


def entry():
    return {
        "url": "https://example.org/a.xyz",
        "dst_fn": "a.xyz",
        "_sidestack_processing_identity": {
            "native_dataset_id": "native-a",
            "selectors": {},
        },
    }


def context():
    return SimpleNamespace(artifacts=ArtifactCatalog(), cancelled=False)


def test_managed_stream_publish_only_on_exhaustion_and_reuse(tmp_path):
    grid, state, chunks = setup_stream()
    path = tmp_path / "a_sidestack.tif"
    hook = SideStackGenerate(res=1, cache_layout="bundle")
    hook.context = context()
    e = entry()
    stream = hook._managed_stream(
        iter(chunks), str(path), digest="abc", grid=grid.to_dict(), entry=e
    )
    next(stream)
    next(stream)
    assert not hook.context.artifacts.find()
    assert "side-stack" not in e.get("artifacts", {})
    list(stream)
    actual = Path(e["artifacts"]["side-stack"])
    assert actual != path and actual.is_file()
    receipt = verify_fusion_receipt(actual)
    assert (
        hook.context.artifacts.get("side-stack").metadata["receipt_id"]
        == receipt.receipt_id
    )
    np.testing.assert_array_equal(
        fusion.FusionState.from_dataset(actual).data, state.data
    )

    def forbidden():
        raise AssertionError("Cache hit must not consume original observations")
        yield

    e = entry()
    list(
        hook._managed_stream(
            forbidden(), str(path), digest="abc", grid=grid.to_dict(), entry=e
        )
    )
    assert Path(e["artifacts"]["side-stack"]) == actual
    assert len(hook.context.artifacts.find("side-stack")) == 1


def test_managed_stream_abandon_and_cancel(tmp_path):
    grid, _, chunks = setup_stream()
    path = tmp_path / "a_sidestack.tif"
    cache, key = side_stack_cache(path, "abc")
    hook = SideStackGenerate(res=1, cache_layout="bundle")
    hook.context = context()
    e = entry()
    writer = hook._managed_stream(
        iter(chunks), str(path), digest="abc", grid=grid.to_dict(), entry=e
    )
    hook._writers.add(writer)
    next(writer)
    next(writer)
    hook.teardown()
    assert cache.get(key) is None
    assert not hook.context.artifacts.find()
    writer = hook._managed_stream(
        iter(chunks), str(path), digest="abc", grid=grid.to_dict(), entry=e
    )
    next(writer)
    next(writer)
    hook.context.cancelled = True
    with pytest.raises(FetchCancelled):
        list(writer)
    assert cache.get(key) is None
    assert not hook.context.artifacts.find()


def test_legacy_fallback_and_fresh_receipt_contract(tmp_path):
    grid, _, chunks = setup_stream()
    path = tmp_path / "a_sidestack.tif"
    hook = SideStackGenerate(res=1)
    hook.context = context()
    e = entry()
    list(
        hook._cache_stream(
            iter(chunks),
            str(path),
            digest="abc",
            grid=grid.to_dict(),
            entry=e,
            receipt={"schema": "globato.side_stack.receipt.v1"},
        )
    )
    assert e["_sidestack_receipt"]["schema"] == "globato.side_stack.receipt.v1"
    assert e["_sidestack_receipt"]["path"] == str(path)
    assert hook.context.artifacts.get("side-stack").path == str(path)
    selected, bundle = _cache_hit(str(path), grid.to_dict(), "abc", "bundle", "sha256")
    assert selected == str(path) and bundle is None
    # Managed cache corruption must not silently select a legacy file instead.
    managed = SideStackGenerate(res=1, cache_layout="bundle")
    m = entry()
    list(
        managed._managed_stream(
            iter(chunks), str(path), digest="abc", grid=grid.to_dict(), entry=m
        )
    )
    actual = Path(m["artifacts"]["side-stack"])
    fusion.lineage_path(actual).unlink()
    assert _cache_hit(str(path), grid.to_dict(), "abc", "bundle", "sha256") == (
        None,
        None,
    )


def test_cache_options_do_not_change_native_identity(tmp_path):
    from globato.elevation.hooks.fusion.side_stack import (
        source_processing_identity,
        SideStackCheck,
    )

    def processing(layout):
        mod = SimpleNamespace(
            name="survey",
            hooks=[
                SideStackCheck(cache_layout=layout),
                SideStackGenerate(cache_layout=layout),
            ],
            weight=1,
        )
        return source_processing_identity(
            mod, {"url": "https://example.org/a.xyz", "dst_fn": str(tmp_path / "a.xyz")}
        )

    assert processing("legacy") == processing("bundle")


def test_fresh_namespace_has_both_receipts(tmp_path):
    grid, _, chunks = setup_stream()
    root = tmp_path / "sidestack_fresh"
    path = root / "a.tif"
    hook = SideStackGenerate(res=1, fresh=True, cache_layout="bundle")
    hook.context = context()
    e = entry()
    list(
        hook._cache_stream(
            iter(chunks),
            str(path),
            digest="abc",
            grid=grid.to_dict(),
            entry=e,
            receipt={
                "schema": "globato.side_stack.receipt.v1",
                "created_in_fresh_namespace": True,
                "namespace": root.name,
            },
        )
    )
    receipt = verify_fusion_receipt(path)
    assert receipt.metadata["fresh"] is True
    assert e["_sidestack_receipt"]["sha256"] == receipt.primary.sha256
    assert (
        hook.context.artifacts.get("side-stack").metadata["receipt_id"]
        == receipt.receipt_id
    )


def test_stack_combine_publishes_products_and_provenance(tmp_path):
    from globato.elevation.hooks.fusion.stack_combine import StackCombine
    from globato.elevation.artifacts import resolve_product

    grid, state, _ = setup_stream()

    class RegionLike:
        def geo_transform(self, **kwargs):
            return grid.width, grid.height, grid.transform.to_gdal()

        def format(self, fmt):
            return "tile"

    mod = SimpleNamespace(region=RegionLike(), name="test", weight=1)
    entries = []
    for key in ("a", "b"):
        path = tmp_path / (key + ".tif")
        with fusion.FusionStore.create(path, grid) as store:
            store.write(state)
        entries.append(
            (
                mod,
                {
                    "url": f"https://example.org/{key}",
                    "dst_fn": str(path),
                    "artifacts": {"side-stack": str(path)},
                },
            )
        )
    hook = StackCombine(
        res=1, output=str(tmp_path / "stack.tif"), provenance_dir=str(tmp_path / "prov")
    )
    hook.context = context()
    hook.run(entries)
    catalog = hook.context.artifacts
    combined = catalog.get("fusion-state")
    assert combined.metadata["role"] == "combined"
    assert (
        combined.metadata["artifact_id"]
        == fusion.read_lineage(combined.path)["artifact_id"]
    )
    assert catalog.get("multi_stack").path == catalog.get("stack_combine").path
    assert (
        catalog.get("spatial-provenance").path
        == combined.metadata["spatial_provenance"]
    )
    assert resolve_product(hook, [], "fusion-state") == combined.path
    assert entries[0][1]["artifacts"]["fusion-state"] == combined.path
    np.testing.assert_array_equal(
        fusion.FusionState.from_dataset(combined.path).data, state.data * 2
    )
