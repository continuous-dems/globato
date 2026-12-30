"""DEM preset validation and flexible artifact selection regressions."""

import copy

import pytest
from fetchez.registry import PresetRegistry

from globato.dem.recipes.schemas.globato_dem import GlobatoDEMSchema

PRESETS = [
    "mr-globato",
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


def test_stack_qc_accepts_alternative_source_artifact():
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_qc")
    hook.setdefault("args", {})["source_artifact"] = "other"

    ok, errors = GlobatoDEMSchema().run(config)
    assert ok, errors


@pytest.mark.parametrize("field", ["source_artifact", "output_artifact"])
@pytest.mark.parametrize("value", [None, "", "  ", 42])
def test_stack_qc_requires_valid_artifact_names(field, value):
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_qc")
    hook.setdefault("args", {})[field] = value

    ok, errors = GlobatoDEMSchema().run(config)
    assert not ok
    assert any(f"{field} must be a nonempty name" in error for error in errors)


def test_stack_qc_must_preserve_source_artifact():
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_qc")
    args = hook.setdefault("args", {})
    args["output_artifact"] = args.get("source_artifact", "side-stack")

    ok, errors = GlobatoDEMSchema().run(config)
    assert not ok
    assert any("output_artifact must differ from source_artifact" in e for e in errors)


def test_assembly_and_provenance_must_select_same_artifact():
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    hook = next(h for h in config["global_hooks"] if h["name"] == "stack_combine")
    hook["args"]["source_artifact"] = "side-stack"

    ok, errors = GlobatoDEMSchema().run(config)
    assert not ok
    assert (
        "fusion_provenance.source_artifact must match stack_combine.source_artifact"
        in errors
    )


@pytest.mark.parametrize("artifact", ["side-stack", "custom-side-stack"])
def test_assembly_and_provenance_can_select_alternative_artifact(artifact):
    config = copy.deepcopy(_config("mrs-globato-stack-qc-crm"))
    for hook in config["global_hooks"]:
        if hook["name"] in {"stack_combine", "fusion_provenance"}:
            hook.setdefault("args", {})["source_artifact"] = artifact

    ok, errors = GlobatoDEMSchema().run(config)
    assert ok, errors


@pytest.mark.parametrize(
    "target",
    [
        "multi_stack",
        "river_stack",
        "filtered_stack",
        "custom_elevation_stack",
    ],
)
def test_dem_schema_accepts_alternative_stack_targets(target):
    config = {
        "modules": [{"module": "local_fs"}],
        "global_hooks": [
            {"name": "multi_stack"},
            {
                "name": "focus_sink",
                "args": {"target": target},
            },
            {
                "name": "raster_stream",
                "args": {
                    "stream_type": "raster",
                    "stage": "collection",
                },
            },
            {
                "name": "ms_binary_cudem",
                "args": {
                    "resolutions": "1s/3s/9s",
                    "steps": 2,
                    "weights": [0.5, 0.25],
                    "blend_dists": [40, 20, 10],
                },
            },
        ],
    }

    valid, errors = GlobatoDEMSchema().run(config)

    assert valid, errors
