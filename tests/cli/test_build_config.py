"""Regression tests for globato.build_config."""

import pytest

from fetchez.registry import apply_overrides
from globato.build_config import build_dem_overrides


@pytest.mark.parametrize("accumulator", ["multi_stack", "stack_combine"])
def test_preset_derived_config_and_explicit_set(accumulator):
    hooks = [
        {"name": accumulator, "args": {"strategy": "weighted_mean"}},
        {"name": "focus_sink", "id": "focus-stack", "args": {"target": "multi_stack"}},
        {"name": "ms_binary_cudem", "id": "interpolator", "args": {}},
        {
            "name": "focus_sink",
            "id": "focus-dem",
            "args": {"target": "ms_binary_cudem"},
        },
    ]
    override = build_dem_overrides(
        hooks,
        increment="1s",
        target_srs="EPSG:4326",
        nodata=-9999,
        overrides={
            "hooks": [
                {"id": "interpolator", "args": {"previous_tier_mode": "raster"}},
                {"name": accumulator, "args": {"strategy": "supercede"}},
            ]
        },
    )
    resolved = apply_overrides({"hooks": hooks}, override)["hooks"]
    assert resolved[0]["args"]["strategy"] == "supercede"
    assert resolved[0]["args"]["res"] == "1s"
    assert resolved[2]["args"]["resolutions"] == "1s/3s/9s/15s"
    assert resolved[2]["args"]["steps"] == 3
    assert resolved[2]["args"]["weights"] == [0.5, 0.25, 0.1]
    assert resolved[2]["args"]["previous_tier_mode"] == "raster"
    assert hooks[0]["args"]["strategy"] == "weighted_mean"  # no mutation


def test_missing_accumulation_hooks_are_not_inserted():
    hooks = [
        {"name": "side_stack", "args": {}},
        {"name": "ms_binary_cudem", "args": {}},
    ]
    override = build_dem_overrides(hooks, increment="3s")
    resolved = apply_overrides({"hooks": hooks}, override)["hooks"]
    assert [hook["name"] for hook in resolved] == ["side_stack", "ms_binary_cudem"]
    assert resolved[1]["args"]["resolutions"] == "3s/9s/15s"
    assert resolved[1]["args"]["weights"] == [0.25, 0.1]


def test_ambiguous_set_requires_hook_id():
    hooks = [
        {"name": "ms_binary_cudem", "args": {}},
        {"name": "focus_sink", "args": {}},
        {"name": "focus_sink", "args": {}},
    ]
    with pytest.raises(ValueError, match="ambiguous"):
        build_dem_overrides(
            hooks,
            increment="3s",
            overrides={"hooks": [{"name": "focus_sink", "args": {"target": "dem"}}]},
        )


def test_unknown_set_target_fails():
    with pytest.raises(ValueError, match="no component matches"):
        build_dem_overrides(
            [{"name": "ms_binary_cudem", "args": {}}],
            increment="3s",
            overrides={"hooks": [{"name": "not_here", "args": {"res": "1s"}}]},
        )
