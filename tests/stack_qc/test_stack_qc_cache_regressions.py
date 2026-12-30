"""Regressions for PR #289 cache identity, CRS overrides, and QC handle bounds."""

from types import SimpleNamespace

import numpy as np
import pytest
from collections.abc import Mapping

from fetchez.spatial import Region
from globato.build_config import build_dem_overrides
from globato.elevation.hooks.fusion.side_stack import (
    SideStackCheck,
    SideStackGenerate,
)
from globato.qc.stack import sources as qc_sources


SRC_CRS = "EPSG:32611"
NAVD88 = "EPSG:4326+5703"
EGM2008 = "EPSG:9518"


def _points():
    points = np.zeros(
        1,
        dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("w", "f8"), ("u", "f8")],
    )
    points["x"] = 350001.5
    points["y"] = 3749998.5
    points["z"] = -100
    points["w"] = 2
    points["u"] = 0.5
    return points


def _module(tmp_path, *, hooks=None):
    return SimpleNamespace(
        name="synthetic",
        region=Region(350000, 350012, 3749988, 3750000, srs=SRC_CRS),
        weight=1,
        uncertainty=0,
        hooks=hooks or [],
        _outdir=str(tmp_path),
    )


def _entry(*, source="same-survey", stream=None, crs=SRC_CRS):
    return {
        "url": f"file://{source}",
        "src_srs": crs,
        "data_type": "xyz",
        "stream_type": "point-stream",
        "stream": iter([_points()]) if stream is None else stream,
    }


def test_build_overrides_propagate_vertical_crs_to_all_qc_grids():
    """Prevent Stack QC's internal grid from retaining the preset's old datum."""
    names = [
        "side_stack_check",
        "side_stack",
        "multi_stack",
        "stack_combine",
        "stack_qc",
        "stack_qc_grid",
        "ms_binary_cudem",
    ]
    hooks = [{"name": name, "args": {"crs": EGM2008, "res": "3s"}} for name in names]

    patch = build_dem_overrides(hooks, increment="1s", target_srs=NAVD88)
    updates = {item["name"]: item["args"] for item in patch["hooks"]}

    for name in names[:-1]:
        assert updates[name]["crs"] == NAVD88, name
        assert updates[name]["res"] == "1s", name


def test_upstream_datum_selection_invalidates_side_stack_cache(tmp_path):
    """Same raw source and same output grid, but different upstream datum
    transformations must NEVER select the same cached side-stack.

    The hooks below are identity/configuration stand-ins; this tests cache
    invalidation, not numerical correctness of vertical grid generation.
    """
    source = tmp_path / "survey.xyz"
    source.write_text("same raw survey in both runs\n")

    def lookup(dst_srs):
        reproject = SimpleNamespace(
            name="stream_reproject", src_srs=SRC_CRS, dst_srs=dst_srs
        )
        module = _module(tmp_path, hooks=[reproject])
        entry = _entry(source="same-remote-source")
        entry["dst_fn"] = str(source)
        SideStackCheck(res="3", crs=SRC_CRS, cache_dir=tmp_path).run([(module, entry)])
        return entry

    navd = lookup(NAVD88)
    egm = lookup(EGM2008)
    assert navd["_sidestack_hash"] != egm["_sidestack_hash"]
    assert navd["_sidestack_path"] != egm["_sidestack_path"]
    assert not navd["_sidestack_hit"]
    assert not egm["_sidestack_hit"]
    assert lookup(NAVD88)["_sidestack_hash"] == navd["_sidestack_hash"]


def test_side_stack_rejects_crs_relabel_without_transformation(tmp_path):
    """A different input CRS must raise, rather than merely labeling the grid."""
    mod = _module(tmp_path)
    entry = _entry(crs="EPSG:4326")
    with pytest.raises(ValueError, match="stream_reproject"):
        SideStackGenerate(res="3", crs=SRC_CRS).run([(mod, entry)])
    assert "side-stack" not in entry.get("artifacts", {})


def test_standalone_side_stack_miss_and_hit_return_fusion_stream(tmp_path):
    """Must work with no side_stack_check; hit must not forward raw points."""
    module = _module(tmp_path)

    first = _entry()
    SideStackGenerate(res="3", crs=SRC_CRS).run([(module, first)])
    list(first["stream"])  # finalize cached side-stack
    cached_path = first["artifacts"]["side-stack"]

    second = _entry()
    SideStackGenerate(res="3", crs=SRC_CRS).run([(module, second)])
    assert second["artifacts"]["side-stack"] == cached_path
    assert second["stream_type"] == "raster-stream"
    assert second["data_type"] == "fusion-state"
    emitted = iter(second["stream"])
    profile = next(emitted)
    # assert isinstance(profile, dict) and profile["count"] == 7

    assert isinstance(profile, Mapping)
    assert profile["count"] == 7
    assert next(emitted)[2].shape[0] == 7
    emitted.close()


def test_qc_source_pool_evicts_before_opening_and_closes_every_handle(monkeypatch):
    """No real GeoTIFFs required; assert the *peak* open count is bounded."""
    limit = 3
    live = set()
    peak = 0
    datasets = []

    class FakeDataset:
        def __init__(self, path):
            self.path = str(path)
            self.closed = False

        def close(self):
            assert not self.closed
            self.closed = True
            live.remove(self)

    def fake_open(path, mode="r"):
        nonlocal peak
        ds = FakeDataset(path)
        live.add(ds)
        datasets.append(ds)
        peak = max(peak, len(live))
        return ds

    monkeypatch.setattr(qc_sources, "OPEN_DATASETS", limit)
    monkeypatch.setattr(qc_sources.rasterio, "open", fake_open)
    pool = qc_sources.SourcePool({"grid": {"shape": [2, 2]}, "sources": []})
    try:
        for i in range(20):
            pool.ds(f"source-{i}.tif")
            assert len(pool.open) <= limit
            assert len(live) <= limit
        newest = pool.ds("source-19.tif")
        assert pool.ds("source-19.tif") is newest  # LRU reuse
        assert len(datasets) == 20
        assert peak <= limit
    finally:
        pool.close()
    assert not live
    assert all(ds.closed for ds in datasets)


def test_qc_source_pool_closes_all_handles_if_later_open_fails(monkeypatch):
    """Failed opens must not leave an invalid entry in the handle cache."""
    live = set()

    class FakeDataset:
        def close(self):
            live.remove(self)

    def fake_open(path, mode="r"):
        if path == "bad.tif":
            raise OSError("synthetic open failure")
        ds = FakeDataset()
        live.add(ds)
        return ds

    monkeypatch.setattr(qc_sources, "OPEN_DATASETS", 2)
    monkeypatch.setattr(qc_sources.rasterio, "open", fake_open)
    pool = qc_sources.SourcePool({"grid": {"shape": [2, 2]}, "sources": []})
    try:
        pool.ds("a.tif")
        pool.ds("b.tif")
        with pytest.raises(OSError, match="synthetic open failure"):
            pool.ds("bad.tif")
        assert ("bad.tif", "r") not in pool.open
        assert len(live) <= 2
    finally:
        pool.close()
    assert not live
