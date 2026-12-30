"""Elevation persistence contracts using the actual Fetchez artifacts API."""

from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from rasterio import Affine

from fetchez.artifacts import ArtifactCatalog, ArtifactIntegrityError
from globato.elevation import fusion
from globato.elevation.artifacts import (
    publish_artifact,
    resolve_product,
    side_stack_cache,
    side_stack_validator,
    verify_fusion_receipt,
)
from globato.elevation.cli.fusion import fusion_group


def grid():
    return fusion.FusionGrid(3, 2, Affine(1, 0, 0, 0, -1, 2), "EPSG:4326")


def hook():
    return SimpleNamespace(
        name="sink",
        instance_id="sink-a",
        context=SimpleNamespace(artifacts=ArtifactCatalog()),
    )


def make_state(path, digest="abc"):
    with fusion.FusionStore.create(
        path, grid(), tags={"GLOBATO_SIDESTACK_HASH": digest}
    ) as store:
        state = fusion.FusionState.zeros(grid().shape)
        state["count"][:] = 1
        state["weight_sum"][:] = 2
        state["z_weighted_sum"][:] = 20
        state["z2_weighted_sum"][:] = 200
        store.write(state)
    record = fusion.make_lineage(
        grid(),
        "side-stack",
        [{"role": "observations", "dataset_id": "a"}],
        settings={"legacy_cache_key": digest},
        contribution="a",
    )
    fusion.write_lineage(path, record)
    return record


def native_validator(path, expected, digest):
    with fusion.FusionStore.open(path, grid=expected) as store:
        return store.tags.get("GLOBATO_SIDESTACK_HASH") == digest, "key mismatch"


def test_catalog_publication_and_discovery(tmp_path):
    a = tmp_path / "a.tif"
    b = tmp_path / "b.tif"
    record = make_state(a)
    h = hook()
    first = publish_artifact(
        h, "fusion-state", a, fusion=True, metadata={"role": "combined"}
    )
    assert first.owner == "sink-a"
    assert first.metadata["artifact_id"] == record["artifact_id"]
    assert first.metadata["lineage"] == str(fusion.lineage_path(a))
    assert (
        publish_artifact(
            h, "fusion-state", a, fusion=True, metadata={"role": "combined"}
        )
        is first
    )
    assert resolve_product(h, [], "fusion-state") == str(a)
    with pytest.raises(ValueError, match="Conflicting metadata"):
        publish_artifact(h, "fusion-state", a, fusion=True, metadata={"role": "other"})
    make_state(b, "def")
    publish_artifact(h, "fusion-state", b, fusion=True)
    with pytest.raises(ValueError, match="Exactly one"):
        resolve_product(h, [], "fusion-state")
    assert resolve_product(
        h, [(None, {"artifacts": {"fusion-state": str(b)}})], "fusion-state"
    ) == str(b)
    with pytest.raises(FileNotFoundError):
        publish_artifact(h, "fusion-state", tmp_path / "not-created.tif", fusion=True)
    assert len(h.context.artifacts.find()) == 2


def test_legacy_and_unbound_artifact_registration(tmp_path):
    path = tmp_path / "legacy.tif"
    make_state(path)
    fusion.lineage_path(path).unlink()  # third-party writers may copy tags only
    record = publish_artifact(hook(), "side-stack", path, fusion=True)
    assert "artifact_id" not in record.metadata
    assert "lineage" not in record.metadata


def test_managed_bundle_validation_and_cli(tmp_path):
    cache, key = side_stack_cache(tmp_path / "legacy.tif", "abc")
    validator = side_stack_validator(grid(), "abc", native_validator)
    assert cache.get(key) is None
    with cache.build(key, validator=validator) as build:
        record = make_state(build.path / "state.tif")
        bundle = build.commit(
            primary="state.tif",
            companions={"state.tif.lineage.json": "lineage"},
            artifact_id=record["artifact_id"],
        )
    receipt = verify_fusion_receipt(bundle.path)
    assert receipt.receipt_id == bundle.receipt.receipt_id
    h = hook()
    registered = publish_artifact(
        h, "side-stack", bundle.path, fusion=True, bundle=bundle
    )
    assert registered.metadata["receipt_id"] == receipt.receipt_id
    assert (
        h.context.artifacts.get("side-stack", metadata={"cache_key": key}) == registered
    )
    result = CliRunner().invoke(
        fusion_group, ["validate", str(bundle.path), "--receipt", "--deep"]
    )
    assert result.exit_code == 0, result.output
    with cache.build(key, validator=validator) as build:
        assert build.hit and build.bundle.path == bundle.path
    # A same-size edit must not qualify as a valid hit with SHA-256 integrity.
    p = fusion.lineage_path(bundle.path)
    contents = p.read_bytes()
    p.write_bytes(contents.replace(b'"side-stack"', b'"side-stacK"', 1))
    assert p.stat().st_size == len(contents)
    with pytest.raises(ArtifactIntegrityError, match="Checksum"):
        cache.get(key, validator=validator)
    result = CliRunner().invoke(
        fusion_group, ["validate", str(bundle.path), "--receipt"]
    )
    assert result.exit_code != 0
    with cache.build(key, validator=validator, repair=True) as build:
        assert not build.hit
        record = make_state(build.path / "state.tif")
        repaired = build.commit(
            primary="state.tif",
            companions={"state.tif.lineage.json": "lineage"},
            artifact_id=record["artifact_id"],
        )
    assert repaired.path != bundle.path and bundle.path.exists()
    verify_fusion_receipt(repaired.path)
    np.testing.assert_array_equal(
        fusion.FusionState.from_dataset(repaired.path).data,
        fusion.FusionState.from_dataset(bundle.path).data,
    )


def test_incomplete_and_wrong_domain_bundle_not_published(tmp_path):
    cache, key = side_stack_cache(tmp_path / "legacy.tif", "abc")
    validator = side_stack_validator(grid(), "abc", native_validator)
    with cache.build(key, validator=validator) as build:
        make_state(build.path / "state.tif")
    assert cache.get(key) is None
    with pytest.raises(ArtifactIntegrityError, match="Invalid side-stack"):
        with cache.build(key, validator=validator) as build:
            record = make_state(build.path / "state.tif", "wrong")
            build.commit(
                primary="state.tif",
                companions={"state.tif.lineage.json": "lineage"},
                artifact_id=record["artifact_id"],
            )
    assert cache.get(key) is None
    with pytest.raises(ArtifactIntegrityError):
        with cache.build(key, validator=validator) as build:
            record = make_state(build.path / "state.tif")
            build.commit(
                primary="state.tif",
                companions={"state.tif.lineage.json": "lineage"},
                artifact_id="wrong",
            )
    assert cache.get(key) is None


def test_qc_does_not_write_inside_managed_generation(tmp_path):
    from globato.elevation.artifacts import derived_output_root, require_writable_output

    cache, key = side_stack_cache(tmp_path / "legacy.tif", "abc")
    with cache.build(key) as build:
        record = make_state(build.path / "state.tif")
        bundle = build.commit(
            primary="state.tif",
            companions={"state.tif.lineage.json": "lineage"},
            artifact_id=record["artifact_id"],
        )
    assert derived_output_root(bundle.path) == tmp_path
    with pytest.raises(ValueError, match="outside the managed"):
        require_writable_output(bundle.path.parent)
    from globato.elevation.fusion.consistency import CollectionConsistency

    collection = fusion.FusionCollection([bundle.path])
    scorer = CollectionConsistency(min_peer_cells=1)
    with pytest.raises(ValueError, match="outside the managed"):
        scorer.process(collection, bundle.path.parent)
    before = set(bundle.root.iterdir())
    results = scorer.process(collection, derived_output_root(bundle.path))
    assert str(bundle.path) in results
    assert set(bundle.root.iterdir()) == before
    assert not list(tmp_path.glob(".fusion-consistency-*"))
    verify_fusion_receipt(bundle.path)
