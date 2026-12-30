"""Lineage integration with the actual Fetchez/Globato hooks."""

import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.windows import Window

pytest.importorskip("fetchez.hooks")
from fetchez.spatial import Region
from globato.elevation import fusion as f
from globato.elevation.hooks.fusion.side_stack import (
    SideStackGenerate,
    _resolve_grid,
    validate_sidestack,
)
from globato.elevation.hooks.fusion.stack_combine import StackCombine
from globato.elevation.hooks.fusion.multi_stack import MultiStackAccumulator


def test_side_stack_lineage_and_collection_publication(tmp_path):
    region = Region.from_list([0, 2, 0, 2], srs="EPSG:4326")
    grid = f.FusionGrid.from_region(region, 1)
    points = np.array(
        [(grid.transform.c + 0.25, grid.transform.f - 0.25, 10.0)],
        dtype=[(name, "f8") for name in "xyz"],
    )
    state, win = f.PointPixels(grid).accumulate(points)
    window = Window(*win)
    data = (
        window,
        window,
        state.data,
        None,
        rasterio.windows.transform(window, grid.transform),
    )
    entry = {
        "url": "https://example.org/a.xyz",
        "dst_fn": "a.xyz",
        "_sidestack_processing_identity": {
            "native_dataset_id": "native-a",
            "selectors": {},
        },
    }
    path = tmp_path / "a.tif"
    hook = SideStackGenerate(res=1)
    expected_grid = _resolve_grid(region, 1, "EPSG:4326")
    list(
        hook._cache_stream(
            iter([grid.to_profile(), data]),
            str(path),
            digest="legacy-key",
            grid=expected_grid,
            entry=entry,
        )
    )
    assert validate_sidestack(str(path), expected_grid, "legacy-key")[0]
    record = f.read_lineage(path)
    assert record["contribution_id"] == f.contribution_from_processing(
        entry["_sidestack_processing_identity"]
    )
    assert record["settings"]["legacy_cache_key"] == "legacy-key"
    entry.setdefault("artifacts", {})["side-stack"] = str(path)
    entries = [(SimpleNamespace(region=region), entry)]
    StackCombine(res=1, output=str(tmp_path / "stack.tif")).run(entries)
    state_path = Path(entry["artifacts"]["fusion-state"])
    output_path = Path(entry["artifacts"]["multi_stack"])
    combined = f.read_lineage(state_path)
    finalized = f.read_lineage(output_path)
    assert combined["inputs"][0]["artifact_id"] == record["artifact_id"]
    assert finalized["inputs"][0]["artifact_id"] == combined["artifact_id"]
    assert finalized["inputs"][0]["path"] == str(state_path.resolve())
    assert not list(tmp_path.glob(".*.lineage.json"))


def test_direct_multistack_preserves_registration(tmp_path):
    region = Region.from_list([0, 2, 0, 2], srs="EPSG:4326")
    state_path = tmp_path / "direct.fusion.tif"
    output = tmp_path / "direct.tif"
    a = MultiStackAccumulator(
        region, 1, 1, str(output), state_fn=str(state_path), resume=False
    )
    try:
        points = np.array([(0.25, 1.75, 10.0)], dtype=[(name, "f8") for name in "xyz"])
        a.update(points)
        a.mark_registered(
            "legacy-a", lineage_reference={"role": "observations", "dataset_id": "a"}
        )
        a.finalize(statistics=False)
    finally:
        a.close()
    record = f.read_lineage(state_path)
    assert record["opaque"] and record["settings"]["legacy_registrations"] == [
        "legacy-a"
    ]
    with rasterio.open(state_path) as src:
        assert json.loads(src.tags()["GLOBATO_PROVENANCE"]) == ["legacy-a"]
    assert f.read_lineage(output)["inputs"][0]["artifact_id"] == record["artifact_id"]
