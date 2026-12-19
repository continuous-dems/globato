"""Collection membership, reference lifetime, native reduction and QC regression."""

import json
import numpy as np
import pytest
import rasterio
from rasterio import Affine
from click.testing import CliRunner

from globato.elevation import fusion
from globato.elevation.cli.fusion import fusion_group


def make_state(path, z, *, count=10, weight=1, group=None, grid=None):
    grid = grid or fusion.FusionGrid(7, 7, Affine(1, 0, 0, 0, -1, 7), "EPSG:4326")
    state = fusion.FusionState.zeros(grid.shape)
    state["count"][:] = count
    state["weight_sum"][:] = count * weight
    state["z_weighted_sum"][:] = z * count * weight
    state["z2_weighted_sum"][:] = z * z * count * weight
    state["weighted_uncertainty_sq"][:] = count * weight * weight * 0.25
    state["x_weighted_sum"][:] = count * weight * 1.5
    state["y_weighted_sum"][:] = count * weight * 2.5
    tags = {"GLOBATO_SURVEY_ID": group} if group is not None else {}
    with fusion.FusionStore.create(path, grid, tags=tags) as store:
        store.write(state)

    return fusion.FusionContribution(path, group), state


def test_collection_membership(tmp_path):
    a, _ = make_state(tmp_path / "a.tif", 10, group="survey-a")
    b, _ = make_state(tmp_path / "b.tif", 20, group="survey-a")
    c, _ = make_state(tmp_path / "c.tif", 30)
    alias = tmp_path / "alias.tif"
    alias.symlink_to(a.path)
    collection = fusion.FusionCollection(
        [a, fusion.FusionContribution(alias, "survey-a"), b, c]
    )
    assert collection.paths == (a.path, b.path, c.path)
    assert list(collection.groups().values()) == [(a, b), (c,)]
    assert collection.subset([b, a]).paths == (a.path, b.path)
    with pytest.raises(ValueError, match="Conflicting groups"):
        fusion.FusionCollection([a, fusion.FusionContribution(alias, "different")])

    hard = tmp_path / "hard.tif"
    hard.hardlink_to(a.path)
    with pytest.raises(ValueError, match="hard-linked"):
        fusion.FusionCollection([a, hard])

    with pytest.raises(ValueError, match="known contributions"):
        collection.subset([fusion.FusionContribution(a.path, "different")])


def test_reference_membership_cleanup_and_values(tmp_path):
    a, av = make_state(tmp_path / "a.tif", 10, group="g")
    b, bv = make_state(tmp_path / "b.tif", 20, group="g")
    c, cv = make_state(tmp_path / "c.tif", 30, group="other")
    collection = fusion.FusionCollection([a, b, c])
    global_path, group_path = tmp_path / "global.tif", tmp_path / "group.tif"
    with collection.references(global_path, {"g": group_path}, max_open=1) as refs:
        assert refs.group_paths["other"] == c.path
        global_state = fusion.FusionState.from_dataset(refs.global_path)
        group_state = fusion.FusionState.from_dataset(refs.group_paths["g"])
        np.testing.assert_array_equal(global_state.data, av.add(bv).add(cv).data)
        np.testing.assert_array_equal(global_state.subtract(group_state).data, cv.data)
        np.testing.assert_array_equal(group_state.subtract(av).data, bv.data)

    assert not global_path.exists() and not group_path.exists() and c.path.exists()
    with pytest.raises(ValueError, match="Output must differ"):
        with collection.references(global_path, {"g": c.path}):
            pass

    assert c.path.exists()
    with pytest.raises(RuntimeError):
        with collection.references(global_path, {"g": group_path}):
            raise RuntimeError("injected")

    assert not global_path.exists() and not group_path.exists()


@pytest.mark.parametrize("strategy", ["mean", "weighted_mean", "mixed", "supercede"])
def test_collection_reduce_order_and_registration(tmp_path, strategy):
    inputs = [
        make_state(tmp_path / f"{i}.tif", z, weight=w)
        for i, (z, w) in enumerate([(10, 1), (20, 5), (30, 5), (40, 0.5)])
    ]
    collection = fusion.FusionCollection([m for m, _ in inputs])
    expected = fusion.FusionState.zeros(collection.grid.shape)
    reduction = fusion.FusionReduction(strategy, "1/10")
    for _, state in inputs:
        reduction.reduce(expected.data, state.data)

    for budget in (1, 2, 4):
        path = tmp_path / f"reduce-{budget}.tif"
        collection.reduce(
            path,
            strategy=strategy,
            weight_threshold="1/10",
            max_open=budget,
            registration_key=lambda member, tags: member.path.name,
        )
        np.testing.assert_array_equal(
            fusion.FusionState.from_dataset(path).data, expected.data
        )
        with rasterio.open(path) as src:
            assert json.loads(src.tags()["GLOBATO_PROVENANCE"]) == [
                m.path.name for m, _ in inputs
            ]

    with pytest.raises(ValueError, match="Duplicate input artifact"):
        fusion.reduce([inputs[0][0].path] * 2, tmp_path / "duplicate.tif")


def test_collection_rejects_incompatible_grid(tmp_path):
    a, _ = make_state(tmp_path / "a.tif", 10)
    b, _ = make_state(
        tmp_path / "b.tif",
        10,
        grid=fusion.FusionGrid(7, 7, Affine(1, 0, 1, 0, -1, 7), "EPSG:4326"),
    )
    with pytest.raises(ValueError, match="grid transform mismatch"):
        fusion.FusionCollection([a, b])


@pytest.mark.parametrize("hard", [False, True])
def test_collection_qc_internal_protection_and_debug(tmp_path, hard):
    a, av = make_state(tmp_path / "a.tif", 10, group="g")
    b, _ = make_state(tmp_path / "b.tif", 10, group="g")
    c, cv = make_state(tmp_path / "c.tif", 210, group="outlier")
    collection = fusion.FusionCollection([a, b, c])
    scorer = fusion.CollectionConsistency(
        radius=1, min_peer_cells=1, hard=hard, debug=True
    )
    results = scorer.process(collection, tmp_path / "qc", max_open=1)
    assert results[str(a.path)]["path"] == str(a.path)
    assert (
        results[str(a.path)]["metrics"]["internal_counts"]["external_protected"] == 49
    )
    result = results[str(c.path)]
    assert result["metrics"]["adjusted_cells"] == 49
    actual = fusion.FusionState.from_dataset(result["path"])
    if hard:
        assert result["metrics"]["removed_cells"] == 49
        assert not actual.data.any()
    else:
        assert result["metrics"]["removed_cells"] == 0
        np.testing.assert_array_equal(actual["count"], cv["count"])
        assert np.all(actual["weight_sum"] < cv["weight_sum"])
        f = actual["weight_sum"] / cv["weight_sum"]
        np.testing.assert_allclose(actual.data, cv.reweight(f).data)

    with rasterio.open(result["debug_path"]) as src:
        assert src.count == 30
        assert src.descriptions[0] == "qc_factor"

    assert not list((tmp_path / "qc").glob("fusion_consistency_global_*"))
    assert not list((tmp_path / "qc").glob("fusion_consistency_group_*"))
    fusion.validate([result["path"]], deep=True)
    np.testing.assert_array_equal(fusion.FusionState.from_dataset(a.path).data, av.data)


def test_no_independent_peer_is_neutral(tmp_path):
    a, _ = make_state(tmp_path / "a.tif", 10, group="one")
    result = fusion.CollectionConsistency(radius=1).process(
        fusion.FusionCollection([a]), tmp_path / "qc"
    )
    assert result[str(a.path)]["path"] == str(a.path)
    assert result[str(a.path)]["metrics"]["adjusted_cells"] == 0


def test_group_and_consistency_cli(tmp_path):
    a, _ = make_state(tmp_path / "a.tif", 10, group="g")
    b, _ = make_state(tmp_path / "b.tif", 10, group="g")
    c, _ = make_state(tmp_path / "c.tif", 210, group="other")
    runner = CliRunner()
    result = runner.invoke(
        fusion_group,
        [
            "group",
            str(a.path),
            str(b.path),
            str(c.path),
            "-o",
            str(tmp_path / "groups"),
            "--max-open",
            "1",
        ],
    )
    assert result.exit_code == 0, result.stdout
    groups = json.loads(result.stdout)
    assert len(groups) == 2 and len(groups[0]["members"]) == 2
    assert np.all(fusion.FusionState.from_dataset(groups[0]["path"])["count"] == 20)
    manifest = tmp_path / "manifest.json"
    # manifest.unlink(missing_ok=True)
    manifest.write_text(
        json.dumps([{"path": m.path.name, "group": m.group} for m in (a, b, c)])
    )
    settings = tmp_path / "settings.json"
    # settings.unlink(missing_ok=True)
    settings.write_text(json.dumps({"min_peer_cells": 1}))
    result = runner.invoke(
        fusion_group,
        [
            "consistency",
            "--manifest",
            str(manifest),
            "-o",
            str(tmp_path / "qc"),
            "--settings",
            str(settings),
            "--radius",
            "1",
            "--hard",
        ],
    )
    assert result.exit_code == 0, result.output
    print(result.output)
    results = json.loads(result.output)
    assert results[str(c.path)]["metrics"]["removed_cells"] == 49


def test_local_finalized_quality_preserves_numerical_contract(tmp_path):
    _, state = make_state(tmp_path / "a.tif", 10, count=10)
    state["count"][3, 3] = 1
    state["weight_sum"][3, 3] = 1
    state["z_weighted_sum"][3, 3] = 100
    state["z2_weighted_sum"][3, 3] = 10000
    final = state.finalize()
    for kind in ("support", "consistency"):
        factors = fusion.finalized_quality_factor(
            final, kind=kind, radius=1, min_neighbors=3
        )
        assert factors[3, 3] < 1
        assert np.all((factors >= 0.5) & (factors <= 1))
    np.testing.assert_array_equal(final.weight, np.ones(final.shape))


def test_reference_overwrite_requires_permission(tmp_path):
    a, _ = make_state(tmp_path / "a.tif", 10)
    output = tmp_path / "global.tif"
    output.write_bytes(b"untouched")
    collection = fusion.FusionCollection([a])
    with pytest.raises(FileExistsError):
        with collection.references(output, {}):
            pass
    assert output.read_bytes() == b"untouched"
    with collection.references(output, {}, overwrite=True, keep=True):
        assert fusion.FusionState.from_dataset(output)["count"].sum() == 490
    assert output.exists()


def test_qc_minimum_weight_is_not_finalization_threshold():
    from globato.elevation.fusion.consistency_science import _finalized_fields

    state = fusion.FusionState.zeros((1, 2))
    state["count"][:] = 1
    state["weight_sum"][:] = [1e-15, 1e-11]
    state["z_weighted_sum"][:] = state["weight_sum"] * 5
    state["z2_weighted_sum"][:] = state["weight_sum"] * 25
    np.testing.assert_array_equal(state.finalize().valid, [[True, True]])
    z, stddev, count, valid = _finalized_fields(state.data)
    np.testing.assert_array_equal(valid, [[False, True]])
    assert np.isnan(z[0, 0]) and z[0, 1] == 5


def test_collection_reduce_late_failure_is_staged(tmp_path, monkeypatch):
    a, _ = make_state(tmp_path / "a.tif", 10)
    b, _ = make_state(tmp_path / "b.tif", 20)
    collection = fusion.FusionCollection([a, b])
    out = tmp_path / "output.tif"
    out.write_bytes(b"previous output")
    original = fusion.FusionStore.open

    def failing_open(cls, path, *args, **kwargs):
        if str(path) == str(b.path):
            raise ValueError("injected late failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(fusion.FusionStore, "open", classmethod(failing_open))
    with pytest.raises(ValueError, match="injected late failure"):
        collection.reduce(out, max_open=1, overwrite=True)
    assert out.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".output-*"))


def test_collection_reduce_under_low_descriptor_limit(tmp_path):
    import subprocess
    import sys

    pytest.importorskip("resource")
    paths = []
    for i in range(45):
        member, _ = make_state(tmp_path / f"{i}.tif", 10, count=1)
        paths.append(str(member.path))
    output = tmp_path / "reduced.tif"
    code = """
import resource,sys
from globato.elevation import fusion
_, hard=resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE,(32,hard))
fusion.reduce(sys.argv[2:],sys.argv[1],strategy='mean')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(output), *paths],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert np.all(fusion.FusionState.from_dataset(output)["count"] == 45)
