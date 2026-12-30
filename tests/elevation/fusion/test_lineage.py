"""Identity semantics, artifact bindings and operation lineage regression."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from rasterio import Affine
from click.testing import CliRunner
from globato.elevation import fusion as f
from globato.elevation.cli.fusion import fusion_group
from globato.elevation.fusion.lineage import input_reference, read_record


def grid(crs="EPSG:4326"):
    return f.FusionGrid(7, 7, Affine(1, 0, 0, 0, -1, 7), crs)


def source(path, z=10, contribution=None, group=None):
    g = grid()
    state = f.FusionState.zeros(g.shape)
    state["count"][:] = 10
    state["weight_sum"][:] = 10
    state["z_weighted_sum"][:] = 10 * z
    state["z2_weighted_sum"][:] = 10 * z * z
    with f.FusionStore.create(
        path, g, tags={"GLOBATO_SURVEY_ID": group} if group else {}
    ) as store:
        store.write(state)
    if contribution:
        record = f.make_lineage(
            g,
            "side-stack",
            [{"role": "observations", "dataset_id": contribution}],
            contribution=contribution,
        )
        f.write_lineage(path, record)
    return path


def test_contribution_identity_contract():
    e = {"url": "https://example.org/a", "checksum": "abc", "dst_fn": "/cache/a"}
    a = f.contribution_id(e, processing={"classes": [2], "method": "x"}, weight=2)
    assert a == f.contribution_id(
        dict(e, dst_fn="/new/a", stream=object(), status="done"),
        processing={"method": "x", "classes": [2]},
        weight=2,
    )
    assert a != f.contribution_id(
        e, processing={"classes": [40], "method": "x"}, weight=2
    )
    assert a != f.contribution_id(
        e, processing={"classes": [2], "method": "x"}, weight=3
    )
    assert a != f.contribution_id(
        e, processing={"classes": [2], "method": "x"}, weight=2, uncertainty=0.5
    )
    assert a != f.contribution_id(
        dict(e, contribution_id={"partition": "ground"}),
        processing={"classes": [2], "method": "x"},
        weight=2,
    )
    with pytest.raises(TypeError):
        f.contribution_id(e, processing={"runtime": object()})
    with pytest.raises(ValueError):
        f.contribution_id(e, processing={}, weight=float("nan"))


def test_order_and_location_independence(tmp_path):
    a = source(tmp_path / "a.tif", contribution="a")
    b = source(tmp_path / "b.tif", contribution="b")
    p = tmp_path / "one.tif"
    q = tmp_path / "two.tif"
    r = tmp_path / "three.tif"
    f.reduce([a, b], p, strategy="mixed", max_open=1)
    f.reduce([a, b], q, strategy="mixed", max_open=2)
    assert f.read_lineage(p)["artifact_id"] == f.read_lineage(q)["artifact_id"]
    f.reduce([b, a], r, strategy="mixed")
    assert f.read_lineage(p)["artifact_id"] != f.read_lineage(r)["artifact_id"]
    moved = tmp_path / "moved.tif"
    a.rename(moved)
    f.lineage_path(a).rename(f.lineage_path(moved))
    f.reduce([moved, b], q, strategy="mixed", overwrite=True)
    assert f.read_lineage(p)["artifact_id"] == f.read_lineage(q)["artifact_id"]
    f.reduce([moved, b], q, strategy="supercede", overwrite=True)
    assert f.read_lineage(p)["artifact_id"] != f.read_lineage(q)["artifact_id"]


def test_duplicate_declarations_are_not_silent_dedup(tmp_path):
    a = source(tmp_path / "a.tif", contribution="same")
    b = source(tmp_path / "b.tif", z=20, contribution="same")
    with pytest.raises(ValueError, match="Repeated declared"):
        f.FusionCollection([a, b])
    with pytest.raises(ValueError, match="Repeated declared"):
        f.combine([a, b], tmp_path / "bad.tif")
    # Aliases of the same resolved path still collapse under existing collection rules.
    assert len(f.FusionCollection([a, a]).members) == 1
    # External writers may copy a raster with tags but without its companion.
    external = tmp_path / "external.tif"
    shutil.copyfile(a, external)
    assert input_reference(external)["identity_basis"] == "unbound_tags_fingerprint"
    assert f.FusionCollection([a, external]).members[1].artifact_id is None
    with pytest.raises(ValueError, match="Missing lineage"):
        f.read_lineage(external)


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:26910", "EPSG:6349", None])
def test_manifest_binding_grid_and_finalization(tmp_path, crs):
    g = grid(crs)
    a = tmp_path / "a.tif"
    out = tmp_path / "final.tif"
    f.initialize(a, g)
    original = f.read_lineage(a)
    f.finalize(a, out)
    final = f.read_lineage(out)
    assert final["representation"] == "MULTI_STACK"
    assert final["artifact_id"] != original["artifact_id"]
    assert final["inputs"][0]["artifact_id"] == original["artifact_id"]
    f.validate([a, out], lineage=True)
    result = CliRunner().invoke(fusion_group, ["lineage", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == final
    manifest = f.lineage_path(out)
    tampered = dict(final, settings={"nodata": 123})
    manifest.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="identity mismatch"):
        f.read_lineage(out)
    assert f.inspect(out)["identity_status"] == "invalid"
    manifest.unlink()
    with pytest.raises(ValueError, match="Missing lineage"):
        f.validate([out], lineage=True)


def test_working_state_mutation_invalidates_lineage(tmp_path):
    a = tmp_path / "a.tif"
    g = grid()
    f.initialize(a, g)
    with f.FusionStore.open(a, "r+") as store:
        store.write(f.FusionState.zeros(g.shape))

    print(f.lineage_path(a).exists())
    assert not f.lineage_path(a).exists()
    assert f.read_lineage(a) is None
    assert f.inspect(a)["identity_status"] == "legacy"


def test_reference_cleanup_and_failed_publication(tmp_path, monkeypatch):
    a = source(tmp_path / "a.tif")
    b = source(tmp_path / "b.tif")
    collection = f.FusionCollection(
        [f.FusionContribution(a, "g"), f.FusionContribution(b, "g")]
    )
    global_path = tmp_path / "global.tif"
    group_path = tmp_path / "group.tif"
    with collection.references(global_path, {"g": group_path}):
        assert f.read_lineage(global_path)["operation"] == "aggregate"
        assert f.lineage_path(group_path).exists()
    for path in (global_path, group_path):
        assert not path.exists() and not f.lineage_path(path).exists()
    out = tmp_path / "existing.tif"
    f.initialize(out, grid())
    before = f.read_lineage(out)
    from globato.elevation.fusion import operations

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(operations, "write_lineage", fail)
    with pytest.raises(RuntimeError, match="injected"):
        f.combine([a, b], out, overwrite=True)
    assert f.read_lineage(out) == before
    assert not list(tmp_path.glob(".existing-*"))


def test_qc_evidence_context_and_reuse(tmp_path):
    a = source(tmp_path / "a.tif", 10, "a", "g")
    b = source(tmp_path / "b.tif", 10, "b", "g")
    c = source(tmp_path / "c.tif", 210, "c", "other")
    before = f.read_lineage(a)
    collection = f.FusionCollection(
        [
            f.FusionContribution(a, "g"),
            f.FusionContribution(b, "g"),
            f.FusionContribution(c, "other"),
        ]
    )
    result = f.CollectionConsistency(radius=1, min_peer_cells=1, hard=True).process(
        collection, tmp_path / "qc"
    )
    assert result[str(a)]["lineage"]["reused_input"]
    assert f.read_lineage(a) == before
    changed = result[str(c)]
    assert not changed["lineage"]["reused_input"]
    record = f.read_lineage(changed["path"])
    assert record["contribution_id"] != "c"
    assert record["inputs"][0]["contribution_id"] == "c"
    assert record["inputs"][1]["role"] == "reference_evidence"
    context = read_record(record["inputs"][1]["path"])
    assert context["artifact_id"] == record["inputs"][1]["artifact_id"]
    assert [item["group"] for item in context["inputs"]] == ["g", "g", "other"]
    assert len(list((tmp_path / "qc").glob("*context*.json"))) == 1
    report = json.loads(Path(changed["lineage"]["report_path"]).read_text())
    assert report["results"][str(a)]["lineage"]["reused_input"]
    assert not list((tmp_path / "qc").glob("*global*.tif*"))


def test_stream_registrations_are_partial_not_replayable(tmp_path):
    a = tmp_path / "state.tif"
    out = tmp_path / "final.tif"
    with f.FusionAccumulator(grid(), a) as accumulator:
        accumulator.mark_registered(
            "legacy", lineage_reference={"role": "observations", "dataset_id": "x"}
        )
        record = accumulator.record_stream_lineage()
    assert record["opaque"]
    assert record["settings"]["registration_order"] == "completion_not_reduction"
    assert record["settings"]["legacy_registrations"] == ["legacy"]
    assert f.read_lineage(a) == record
    f.finalize(a, out)
    assert f.read_lineage(out)["inputs"][0]["artifact_id"] == record["artifact_id"]


def test_native_processing_identity_matches_public_api():
    from fetchez.entry import dataset_id

    entry = {"url": "https://example.org/source", "contribution_id": {"partition": "a"}}
    selectors = {"module": "lidar", "entry_weight": 2, "processing": [{"classes": [2]}]}
    native = {
        "native_dataset_id": dataset_id(entry, **selectors),
        "selectors": selectors,
    }
    assert f.contribution_from_processing(native) == f.contribution_id(
        entry, processing=selectors
    )


def test_bound_member_cannot_be_replaced_with_unbound_raster(tmp_path):
    a = source(tmp_path / "a.tif", contribution="a")
    collection = f.FusionCollection([a])
    f.lineage_path(a).unlink()
    with pytest.raises(ValueError, match="lineage disappeared"):
        collection.lineage_inputs()


def test_opaque_inputs_are_not_claimed_equivalent(tmp_path):
    g = grid()
    points = np.array([(0.5, 6.5, 10.0)], dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")])
    a = tmp_path / "a.tif"
    b = tmp_path / "b.tif"
    f.accumulate([points], a, g)
    f.accumulate([points], b, g)
    assert f.read_lineage(a)["opaque"] and f.read_lineage(b)["opaque"]
    assert f.read_lineage(a)["artifact_id"] != f.read_lineage(b)["artifact_id"]


def test_grid_and_operation_versions_participate_in_identity():
    g = grid()
    record = f.make_lineage(g, "combine", operation_version=1)
    assert (
        record["artifact_id"]
        != f.make_lineage(g, "combine", operation_version=2)["artifact_id"]
    )
    assert (
        record["artifact_id"]
        != f.make_lineage(grid("EPSG:6349"), "combine")["artifact_id"]
    )
    assert f.fusion_id(g, "combine", [], {}, schema_version=1) != f.fusion_id(
        g, "combine", [], {}, schema_version=2
    )
