"""The globato-dem schema accepts the packaged DEM build presets."""

import copy

import pytest
from fetchez.registry import PresetRegistry

from globato.dem.recipes.schemas.globato_dem import GlobatoDEMSchema

PRESETS = [
    "mrs-globato",
    "mrs-globato-stack-qc-crm",
    "mrs-globato-stack-qc-cudem",
]


def _config(preset):
    PresetRegistry.load_all()
    hooks = PresetRegistry.expand_hooks([{"preset": preset}])
    return {"global_hooks": hooks, "modules": [{"module": "gmrt"}]}


@pytest.mark.parametrize("preset", PRESETS)
def test_packaged_presets_pass(preset):
    ok, errors = GlobatoDEMSchema().run(_config(preset))
    assert ok, errors


def test_stack_qc_must_read_the_side_stack_artifact():
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_qc")

    hook.setdefault("args", {})["source_artifact"] = "other"

    ok, errors = GlobatoDEMSchema().run(config)

    assert not ok
    assert any(
        "source_artifact 'other' does not match upstream artifact 'side-stack'" in error
        for error in errors
    )


def test_stack_combine_must_read_the_stack_qc_output():
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_combine")

    hook["args"]["source_artifact"] = "side-stack"

    ok, errors = GlobatoDEMSchema().run(config)

    assert not ok
    assert any(
        "stack_combine.source_artifact must match" in error
        and "'qc-side-stack'" in error
        for error in errors
    )
