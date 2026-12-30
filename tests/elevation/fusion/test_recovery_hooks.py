"""Recovery integration tests against the actual Fetchez hook interfaces."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fetchez.hooks")
from fetchez.artifacts import ArtifactCatalog
from fetchez.spatial import Region
from globato.elevation import fusion as f
from globato.elevation.hooks.fusion.multi_stack import MultiStackHook


def setup(tmp_path, *, resume, provenance=False):
    region = Region.from_list([0, 4, 0, 4], srs="EPSG:4326")
    grid = f.FusionGrid.from_region(region, 1)
    x, y = grid.transform * (0.5, 0.5)
    points = np.array([(x, y, 10.0)], dtype=[(name, "f8") for name in "xyz"])
    mod = SimpleNamespace(region=region, name="test", weight=1)
    source = tmp_path / "a.xyz"
    if not source.exists():
        source.write_text("original data")
    entry = {
        "url": source.as_uri(),
        "dst_fn": str(source),
        "stream_type": "point-stream",
        "data_type": "point-stream",
        "stream": iter([points]),
    }
    hook = MultiStackHook(
        res=1,
        crs="EPSG:4326",
        output=str(tmp_path / "out.tif"),
        state=str(tmp_path / "state.tif"),
        resume=resume,
        provenance_dir=str(tmp_path / "prov") if provenance else None,
    )
    hook.context = SimpleNamespace(artifacts=ArtifactCatalog(), cancelled=False)
    return hook, mod, entry


def test_hook_completed_resume_and_source_change(tmp_path):
    hook, mod, entry = setup(tmp_path, resume=False)
    hook.run([(mod, entry)])
    list(entry["stream"])
    hook.teardown()
    path = Path(entry["artifacts"]["fusion-state"])
    assert f.verify_checkpoint(path).metadata["resumable"]
    assert hook.context.artifacts.get("fusion-state").metadata["resumable"] is True
    before = f.FusionState.from_dataset(path).data.copy()
    hook, mod, entry = setup(tmp_path, resume=True)
    hook.run([(mod, entry)])
    assert "stream" not in entry
    hook.teardown()
    np.testing.assert_array_equal(before, f.FusionState.from_dataset(path).data)
    hook, mod, entry = setup(tmp_path, resume=True)
    # Same filename/size and hence same legacy registration, different bytes.
    Path(entry["dst_fn"]).write_text("modified data")
    with pytest.raises(ValueError, match="processing identity"):
        hook.run([(mod, entry)])
    with pytest.raises(ValueError, match="incomplete"):
        hook.teardown()
    assert not hook.context.artifacts.find()
    assert f.checkpoint_status(path) == "working"


def test_hook_abandoned_stream_and_explicit_rebuild(tmp_path):
    hook, mod, entry = setup(tmp_path, resume=False)
    hook.run([(mod, entry)])
    path = Path(entry["artifacts"]["fusion-state"])
    stream = entry["stream"]
    next(stream)  # state updated, but stream completion not observed
    stream.close()
    with pytest.raises(ValueError, match="incomplete"):
        hook.teardown()
    assert not hook.context.artifacts.find()
    assert "fusion-state" not in entry["artifacts"]
    assert f.checkpoint_status(path) == "working"
    hook, mod, entry = setup(tmp_path, resume=True)
    with pytest.raises(ValueError, match="completed checkpoint"):
        hook.run([(mod, entry)])
    hook.teardown()
    hook, mod, entry = setup(tmp_path, resume=False)
    hook.run([(mod, entry)])
    list(entry["stream"])
    hook.teardown()
    assert f.FusionState.from_dataset(path)["count"].sum() == 1
    assert f.verify_checkpoint(path).metadata["resumable"]


def test_hook_provenance_completion_is_not_resumable(tmp_path):
    hook, mod, entry = setup(tmp_path, resume=False, provenance=True)
    hook.run([(mod, entry)])
    list(entry["stream"])
    hook.teardown()
    path = Path(entry["artifacts"]["fusion-state"])
    assert not f.verify_checkpoint(path).metadata["resumable"]
    assert hook.context.artifacts.get("spatial-provenance")
    assert hook.context.artifacts.get("fusion-state").metadata["resumable"] is False


def test_hook_cancellation_after_last_chunk(tmp_path):
    from fetchez.core import FetchCancelled

    hook, mod, entry = setup(tmp_path, resume=False)
    hook.run([(mod, entry)])
    path = Path(entry["artifacts"]["fusion-state"])
    next(entry["stream"])
    hook.context.cancelled = True
    with pytest.raises(FetchCancelled):
        next(entry["stream"])
    hook.teardown()
    assert not hook.context.artifacts.find()
    assert "fusion-state" not in entry["artifacts"]
    assert f.checkpoint_status(path) == "working"
