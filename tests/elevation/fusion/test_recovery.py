import json
import subprocess
import sys

import pytest
from rasterio import Affine
from rasterio.windows import Window
from globato.elevation import fusion as f


def grid():
    return f.FusionGrid(1, 1, Affine(1, 0, 0, 0, -1, 1), None)


def state():
    s = f.FusionState.zeros((1, 1))
    s["count"][:] = 1
    s["weight_sum"][:] = 1
    return s


def test_close_is_not_commit(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.add_state(state(), Window(0, 0, 1, 1))
        a.mark_registered("a")
    assert not f.checkpoint_path(path).exists()
    with pytest.raises(ValueError, match="completed checkpoint"):
        f.FusionAccumulator(grid(), path, resume=True)


def test_completed_append_and_lineage(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.add_state(state(), None)
        a.mark_registered(
            "a", lineage_reference={"role": "observations", "dataset_id": "a"}
        )
        a.record_stream_lineage()
        a.seal_checkpoint()
    with f.FusionAccumulator(grid(), path, resume=True) as a:
        assert a.is_registered("a")
        assert a.completed_inputs[0]["dataset_id"] == "a"
        assert not f.checkpoint_path(path).exists()
        a.add_state(state(), None)
        a.mark_registered(
            "b", lineage_reference={"role": "observations", "dataset_id": "b"}
        )
        a.record_stream_lineage()
        a.seal_checkpoint()
    assert f.FusionState.from_dataset(path)["count"].item() == 2
    assert len(f.read_lineage(path)["inputs"]) == 2


def test_wrong_configuration_preserves_checkpoint(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(
        grid(), path, checkpoint=True, resume_configuration={"drop_classes": [2]}
    ) as a:
        a.seal_checkpoint()
    original = f.checkpoint_path(path).read_bytes()
    with pytest.raises(ValueError, match="Resume"):
        f.FusionAccumulator(
            grid(), path, resume=True, resume_configuration={"drop_classes": [3]}
        )
    assert f.checkpoint_path(path).read_bytes() == original


def test_interrupted_resume_and_rebuild(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.add_state(state(), None)
        a.seal_checkpoint()
    with pytest.raises(RuntimeError, match="interrupt"):
        with f.FusionAccumulator(grid(), path, resume=True) as a:
            a.add_state(state(), None)
            raise RuntimeError("interrupt")
    with pytest.raises(ValueError, match="completed checkpoint"):
        f.FusionAccumulator(grid(), path, resume=True)
    with f.FusionAccumulator(grid(), path, checkpoint=True, overwrite=True) as a:
        a.add_state(state(), None)
        a.seal_checkpoint()
    assert f.FusionState.from_dataset(path)["count"].item() == 1


def test_write_failure_poison(tmp_path, monkeypatch):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:

        def fail(*args):
            raise OSError("write failed")

        monkeypatch.setattr(a.store, "write", fail)
        with pytest.raises(OSError):
            a.add_state(state(), None)
        with pytest.raises(RuntimeError, match="failed"):
            a.seal_checkpoint()
        with pytest.raises(RuntimeError, match="discard"):
            a.finalize(tmp_path / "final.tif")
    assert not f.checkpoint_path(path).exists()


def test_external_mutation_detected(tmp_path):
    import rasterio

    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.seal_checkpoint()
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(EXTERNAL="modified")
    with pytest.raises(ValueError, match="completed checkpoint"):
        f.FusionAccumulator(grid(), path, resume=True)


def test_process_exit_invalidates_receipt(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.seal_checkpoint()
    code = """import os, sys
from rasterio import Affine
from globato.elevation import fusion as f
g = f.FusionGrid(1,1,Affine(1,0,0,0,-1,1),None)
a = f.FusionAccumulator(g,sys.argv[1],resume=True)
os._exit(23)
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], timeout=30)
    assert result.returncode == 23
    assert not f.checkpoint_path(path).exists()
    with pytest.raises(ValueError, match="completed checkpoint"):
        f.FusionAccumulator(grid(), path, resume=True)


def test_known_incomplete_not_a_contribution(tmp_path):
    from click.testing import CliRunner
    from globato.elevation.cli.fusion import fusion_group

    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.add_state(state(), None)
    assert f.checkpoint_status(path) == "working"
    assert f.inspect(path)["checkpoint_status"] == "working"
    with pytest.raises(ValueError, match="Incomplete"):
        f.FusionCollection([path])
    with pytest.raises(ValueError, match="Incomplete"):
        f.combine([path], tmp_path / "combined.tif")
    with pytest.raises(ValueError, match="Incomplete"):
        f.finalize(path, tmp_path / "final.tif")
    assert (
        CliRunner()
        .invoke(fusion_group, ["validate", str(path), "--checkpoint"])
        .exit_code
        != 0
    )
    with f.FusionAccumulator(grid(), path, checkpoint=True, overwrite=True) as a:
        a.add_state(state(), None)
        a.seal_checkpoint()
    assert f.verify_checkpoint(path).metadata["resumable"]
    assert (
        CliRunner()
        .invoke(fusion_group, ["validate", str(path), "--checkpoint"])
        .exit_code
        == 0
    )
    assert len(f.FusionCollection([path]).members) == 1


def test_nonresumable_observed_completion(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(
        grid(), path, checkpoint=True, observer=lambda event: None
    ) as a:
        a.add_state(state(), None, "a")
        with pytest.raises(RuntimeError, match="provenance"):
            a.seal_checkpoint()
        a.seal_checkpoint(resumable=False)
    assert not f.verify_checkpoint(path).metadata["resumable"]
    assert len(f.FusionCollection([path]).members) == 1
    with pytest.raises(ValueError, match="Resume"):
        f.FusionAccumulator(grid(), path, resume=True)


def test_collection_resume_and_cancellation(tmp_path):
    path = tmp_path / "state.tif"
    source = tmp_path / "source.tif"
    with f.FusionStore.create(source, grid()) as store:
        store.write(state())
    collection = f.FusionCollection([source])
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        collection.reduce_into(a)
        a.seal_checkpoint()
    with f.FusionAccumulator(grid(), path, resume=True) as a:
        with pytest.raises(ValueError, match="fresh accumulator"):
            collection.reduce_into(a)
    with f.FusionAccumulator(grid(), path, checkpoint=True, overwrite=True) as a:
        calls = iter([None, None, RuntimeError("cancelled")])

        def check():
            error = next(calls)
            if error:
                raise error

        with pytest.raises(RuntimeError, match="cancelled"):
            collection.reduce_into(a, check_cancelled=check)
        with pytest.raises(RuntimeError, match="failed"):
            a.seal_checkpoint()
    assert f.checkpoint_status(path) == "working"


def test_low_level_mutation_invalidates_checkpoint(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.seal_checkpoint()
    with f.FusionStore.open(path, "r+") as store:
        store.write(state())
    assert f.checkpoint_status(path) == "working"
    with pytest.raises(ValueError, match="Incomplete"):
        f.FusionCollection([path])
    f.initialize(path, grid(), overwrite=True)
    assert f.checkpoint_status(path) == "untracked"
    assert len(f.FusionCollection([path]).members) == 1


def test_receipt_metadata_tampering(tmp_path):
    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.seal_checkpoint()
    marker = f.checkpoint_path(path)
    record = json.loads(marker.read_text())
    record["metadata"]["completed_inputs"].append(
        {"role": "observations", "dataset_id": "fake"}
    )
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checkpoint"):
        f.verify_checkpoint(path)


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:26910", "EPSG:26910+5703"])
def test_checkpoint_crs_roundtrip(tmp_path, crs):
    path = tmp_path / "state.tif"
    g = f.FusionGrid(1, 1, Affine(1, 0, 0, 0, -1, 1), crs)
    with f.FusionAccumulator(g, path, checkpoint=True) as a:
        a.seal_checkpoint()
    assert f.verify_checkpoint(path).metadata["resumable"]
    with f.FusionAccumulator(g, path, resume=True) as a:
        a.seal_checkpoint()


def test_checkpoint_lock_held_until_close(tmp_path):
    path = tmp_path / "state.tif"
    code = """import sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1], timeout=0):
        sys.exit(0)
except Timeout:
    sys.exit(17)
"""
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.seal_checkpoint()
        lock = str(f.checkpoint_path(path)) + ".lock"
        assert (
            subprocess.run([sys.executable, "-c", code, lock], timeout=10).returncode
            == 17
        )
    assert (
        subprocess.run([sys.executable, "-c", code, lock], timeout=10).returncode == 0
    )


def test_receipt_publication_failure_leaves_working_state(tmp_path, monkeypatch):
    from globato.elevation.fusion import recovery

    path = tmp_path / "state.tif"
    with f.FusionAccumulator(grid(), path, checkpoint=True) as a:
        a.add_state(state(), None)

        def fail(*args):
            raise OSError("receipt write failed")

        monkeypatch.setattr(recovery, "_write_json", fail)
        with pytest.raises(OSError, match="receipt write failed"):
            a.seal_checkpoint()
    assert f.checkpoint_status(path) == "working"
    assert not f.checkpoint_path(path).exists()
    with pytest.raises(ValueError, match="completed checkpoint"):
        f.FusionAccumulator(grid(), path, resume=True)
