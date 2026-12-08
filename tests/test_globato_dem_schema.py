"""Configuration-only tests for the Globato DEM schema."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from globato.recipes.schemas.globato_dem import GlobatoDEMSchema

PRESETS = (
    Path(__file__).resolve().parents[2]
    / "globato"
    / "src"
    / "globato"
    / "hooks"
    / "presets"
)


def _config(name):
    with (PRESETS / f"{name}.yaml").open(encoding="utf-8") as stream:
        preset = yaml.safe_load(stream)
    return {"modules": [{"module": "test_source"}], "global_hooks": preset["hooks"]}


def _hook(config, name):
    return next(item for item in config["global_hooks"] if item["name"] == name)


@pytest.mark.parametrize("name", ["mr_globato", "mrs_globato"])
def test_default_presets(name):
    valid, errors = GlobatoDEMSchema().run(_config(name))
    assert valid, errors


def test_removed_interpolator_rejected():
    config = _config("mr_globato")
    config["global_hooks"] = [
        h for h in config["global_hooks"] if h["name"] != "ms_binary_cudem"
    ]
    valid, errors = GlobatoDEMSchema().run(config)
    assert not valid
    assert any("ms_binary_cudem" in error for error in errors)


def test_removed_accumulator_rejected():
    config = _config("mr_globato")
    config["global_hooks"] = [
        h for h in config["global_hooks"] if h["name"] != "multi_stack"
    ]
    assert not GlobatoDEMSchema().run(config)[0]


def test_inconsistent_steps_rejected():
    config = _config("mr_globato")
    _hook(config, "ms_binary_cudem")["args"]["steps"] = 4
    valid, errors = GlobatoDEMSchema().run(config)
    assert not valid and any("steps" in error for error in errors)


def test_inconsistent_blends_rejected():
    config = _config("mrs_globato")
    _hook(config, "ms_binary_cudem")["args"]["blend_dists"] = "0/0"
    valid, errors = GlobatoDEMSchema().run(config)
    assert not valid and any("blend_dists" in error for error in errors)


def test_qc_artifact_mismatch_rejected():
    config = _config("mrs_globato")
    _hook(config, "stack_combine")["args"]["source_artifact"] = "wrong-artifact"
    valid, errors = GlobatoDEMSchema().run(config)
    assert not valid and any("source_artifact" in error for error in errors)


def test_qc_is_optional_for_side_stack():
    config = _config("mrs_globato")
    config["global_hooks"] = [
        h for h in config["global_hooks"] if h["name"] != "fusion_consistency"
    ]
    _hook(config, "stack_combine")["args"]["source_artifact"] = "side-stack"
    _hook(config, "fusion_provenance")["args"]["source_artifact"] = "side-stack"
    valid, errors = GlobatoDEMSchema().run(config)
    assert valid, errors


def test_custom_valid_interpolation():
    config = _config("mr_globato")
    binary = _hook(config, "ms_binary_cudem")
    binary["args"]["algos"] = "interp_gmt"
    binary["args"]["blend_dists"] = "12/6/2"
    _hook(config, "multi_stack")["args"]["strategy"] = "supercede"
    valid, errors = GlobatoDEMSchema().run(config)
    assert valid, errors


def test_missing_focus_rejected():
    config = _config("mr_globato")
    config["global_hooks"] = [
        h for h in config["global_hooks"] if h.get("id") != "focus-on-stack"
    ]
    assert not GlobatoDEMSchema().run(config)[0]


def test_duplicate_hook_id_rejected():
    config = _config("mr_globato")
    _hook(config, "ms_binary_cudem")["id"] = "multi-stack-accumulator"
    valid, errors = GlobatoDEMSchema().run(config)
    assert not valid and any("Duplicate" in error for error in errors)
