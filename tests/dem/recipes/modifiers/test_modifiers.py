# tests/test_modifiers.py

from pathlib import Path

import yaml

import globato
from globato.dem.recipes.modifiers.buffer_and_cut import RegionBufferModifier
from globato.dem.recipes.modifiers.ensure_spatial_claim import EnsureSpatialClaim

from unittest.mock import patch


def _config():
    return {
        "region": [-120.5, -120.25, 35.75, 36.0],
        "global_hooks": [
            {"name": "ms_binary_cudem"},
            {"name": "raster_metadata"},
            {"name": "format_cog"},
        ],
    }


def _crop_output(config):
    crop = [h for h in config["global_hooks"] if h["name"] == "raster_crop"]
    assert len(crop) == 1
    return crop[0]["args"]["output"]


def test_buffer_and_cut_default_outname_is_not_none():
    """Prove that omitting 'outname' does not put a literal 'None' in the output name."""
    config = RegionBufferModifier(pct=20).apply(_config())

    output = _crop_output(config)
    assert "None" not in output
    # The recipe runner fills these in for each tile after modifiers are applied.
    assert output == "%name%_%batch_name%.tif"


def test_buffer_and_cut_empty_outname_falls_back_to_default():
    config = RegionBufferModifier(pct=20, outname="").apply(_config())

    assert _crop_output(config) == "%name%_%batch_name%.tif"


def test_buffer_and_cut_explicit_outname_is_kept():
    config = RegionBufferModifier(pct=20, outname="my_dem").apply(_config())

    assert _crop_output(config) == "my_dem.tif"


def test_buffer_and_cut_injects_cut_then_crop_before_format_cog():
    config = RegionBufferModifier(pct=20).apply(_config())

    names = [h["name"] for h in config["global_hooks"]]
    assert names == [
        "ms_binary_cudem",
        "raster_metadata",
        "raster_cut",
        "raster_crop",
        "format_cog",
    ]


def test_buffer_and_cut_injects_before_the_first_format_cog():
    """With several format_cog hooks, everything after the DEM must see the cropped DEM."""
    config = _config()
    config["global_hooks"] += [{"name": "viz_geoshade"}, {"name": "format-cog"}]

    names = [
        h["name"] for h in RegionBufferModifier(pct=20).apply(config)["global_hooks"]
    ]
    assert names == [
        "ms_binary_cudem",
        "raster_metadata",
        "raster_cut",
        "raster_crop",
        "format_cog",
        "viz_geoshade",
        "format-cog",
    ]


def _names_after_apply(hook_names):
    config = {
        "region": _config()["region"],
        "global_hooks": [{"name": n} for n in hook_names],
    }
    return [
        h["name"] for h in RegionBufferModifier(pct=20).apply(config)["global_hooks"]
    ]


def test_buffer_and_cut_does_not_need_a_format_cog():
    """Without format_cog, the cut/crop must still precede whatever uses the DEM.

    Appended at the end they ran after copy_artifact, so the buffered DEM and a
    buffered hillshade were delivered.
    """
    names = _names_after_apply(
        ["ms_binary_cudem", "viz_geoshade", "cleanup_tmp", "copy_artifact"]
    )
    assert names == [
        "ms_binary_cudem",
        "raster_cut",
        "raster_crop",
        "viz_geoshade",
        "cleanup_tmp",
        "copy_artifact",
    ]


def test_buffer_and_cut_precedes_a_lone_copy_artifact():
    names = _names_after_apply(["ms_binary_cudem", "copy-artifact"])
    assert names == ["ms_binary_cudem", "raster_cut", "raster_crop", "copy-artifact"]


def test_buffer_and_cut_is_appended_when_nothing_uses_the_dem():
    names = _names_after_apply(["multi_stack", "ms_binary_cudem", "focus_sink"])
    assert names == [
        "multi_stack",
        "ms_binary_cudem",
        "focus_sink",
        "raster_cut",
        "raster_crop",
    ]


def test_buffer_and_cut_is_not_applied_without_a_dem_producing_hook():
    """With nothing turning the buffered region into a DEM there is nothing to cut back,
    and a buffered region with no cut would only make the outputs oversize."""
    for hooks in (
        [{"name": "multi_stack"}, {"name": "focus_sink"}, {"name": "raster_stream"}],
        [
            {"name": "raster_metadata"},
            {"name": "format_cog"},
            {"name": "copy_artifact"},
        ],
        [],
    ):
        config = {"region": _config()["region"], "global_hooks": hooks}
        expected = {"region": _config()["region"], "global_hooks": list(hooks)}
        # caplog.clear()

        with patch(
            "globato.dem.recipes.modifiers.buffer_and_cut.logger.warning"
        ) as warning:
            assert RegionBufferModifier(pct=20).apply(config) == expected

        warning.assert_called_once()
        assert "No hook in the recipe produces a DEM" in warning.call_args.args[0]


# def test_buffer_and_cut_is_not_applied_without_a_dem_producing_hook_caplog(caplog):
#     """With nothing turning the buffered region into a DEM there is nothing to cut back,
#     and a buffered region with no cut would only make the outputs oversize."""
#     for hooks in (
#         [{"name": "multi_stack"}, {"name": "focus_sink"}, {"name": "raster_stream"}],
#         [
#             {"name": "raster_metadata"},
#             {"name": "format_cog"},
#             {"name": "copy_artifact"},
#         ],
#         [],
#     ):
#         config = {"region": _config()["region"], "global_hooks": hooks}
#         expected = {"region": _config()["region"], "global_hooks": list(hooks)}
#         caplog.clear()

#         with caplog.at_level("WARNING"):
#             assert RegionBufferModifier(pct=20).apply(config) == expected

#         assert "No hook in the recipe produces a DEM" in caplog.text


def test_buffer_and_cut_accepts_any_interpolation_hook_and_ms_blend():
    """Stand-in until hooks declare what they provide: the 'interpolation' meta_tag,
    plus ms_blend by name."""
    for dem_hook in (
        "ms_cudem",
        "interp_gmt",
        "interp_idw",
        "raster_fill",
        "ms_blend",
        "ms-binary-cudem",
    ):
        names = _names_after_apply([dem_hook, "format_cog"])
        assert names == [dem_hook, "raster_cut", "raster_crop", "format_cog"]


def test_buffer_and_cut_goes_at_the_end_of_the_stack_and_blend_preset():
    """ms_blend works on a stream that raster_write still has to save, so the cut and
    crop must come after the closing focus_sink, not straight after ms_blend."""
    preset_fn = (
        Path(globato.__file__).parent
        / "dem"
        / "hooks"
        / "presets"
        / "stack_and_blend.yaml"
    )
    hooks = [h["name"] for h in yaml.safe_load(preset_fn.read_text())["hooks"]]

    assert _names_after_apply(hooks) == hooks + ["raster_cut", "raster_crop"]


def test_buffer_and_cut_goes_after_the_last_dem_producing_hook():
    names = _names_after_apply(["interp_gmt", "raster_fill", "viz_geoshade"])
    assert names == [
        "interp_gmt",
        "raster_fill",
        "raster_cut",
        "raster_crop",
        "viz_geoshade",
    ]


def test_buffer_and_cut_ignores_a_dem_consumer_that_comes_before_the_dem():
    """Anchoring on the first copy_artifact here would cut before the DEM exists."""
    names = _names_after_apply(["copy_artifact", "ms_binary_cudem", "viz_geoshade"])
    assert names == [
        "copy_artifact",
        "ms_binary_cudem",
        "raster_cut",
        "raster_crop",
        "viz_geoshade",
    ]


def test_buffer_and_cut_position_in_mr_globato_is_unchanged():
    """format_cog is the first hook in the preset that uses the DEM."""
    preset_fn = (
        Path(globato.__file__).parent / "dem" / "hooks" / "presets" / "mr_globato.yaml"
    )
    hooks = yaml.safe_load(preset_fn.read_text())["hooks"]

    names = _names_after_apply([h["name"] for h in hooks])
    i = names.index("raster_cut")
    assert names[i - 1 : i + 3] == [
        "raster_metadata",
        "raster_cut",
        "raster_crop",
        "format_cog",
    ]


def test_buffer_and_cut_still_sees_a_raster_cut_after_format_cog():
    config = _config()
    config["global_hooks"].append({"name": "raster_cut", "id": "buffer-cut-region"})

    config = RegionBufferModifier(pct=20).apply(config)

    assert config["region"] == _config()["region"]
    assert "raster_crop" not in [h["name"] for h in config["global_hooks"]]


def test_buffer_and_cut_normalizes_missing_global_hooks_to_an_empty_list():
    """Without a DEM-producing hook, leave the region unchanged but normalize global_hooks."""
    for config in ({}, {"global_hooks": None}):
        config["region"] = _config()["region"]

        result = RegionBufferModifier(pct=20).apply(config)

        assert result["region"] == _config()["region"]
        assert result["global_hooks"] == []


def test_buffer_and_cut_without_a_region_leaves_the_config_alone():
    """A recipe with no region has nothing to buffer; it must warn, not raise."""
    for config in ({"global_hooks": []}, {"region": None, "global_hooks": []}):
        expected = dict(config)

        with patch(
            "globato.dem.recipes.modifiers.buffer_and_cut.logger.warning"
        ) as warning:
            assert RegionBufferModifier(pct=20).apply(config) == expected

        warning.assert_called_once()
        assert "No region set in the recipe" in warning.call_args.args[0]


def test_buffer_and_cut_with_a_region_does_not_warn_about_it():
    with patch(
        "globato.dem.recipes.modifiers.buffer_and_cut.logger.warning"
    ) as warning:
        RegionBufferModifier(pct=20).apply(_config())

    warning.assert_not_called()


# This test can fail if run after test_cli.py due to the logging setup there.
# We can restore this if we want to fix the cli from polluting the logger in
# some way.
# def test_buffer_and_cut_without_a_region_leaves_the_config_alone_caplog(caplog):
#     """A recipe with no region has nothing to buffer; it must warn, not raise."""
#     for config in ({"global_hooks": []}, {"region": None, "global_hooks": []}):
#         expected = dict(config)
#         caplog.clear()

#         with caplog.at_level("WARNING"):
#             assert RegionBufferModifier(pct=20).apply(config) == expected

#         assert "No region set in the recipe" in caplog.text


# def test_buffer_and_cut_with_a_region_does_not_warn_about_it(caplog):
#     with caplog.at_level("WARNING"):
#         RegionBufferModifier(pct=20).apply(_config())

#     assert "No region set" not in caplog.text


def test_buffer_and_cut_defaults_to_a_5_pct_buffer_when_none_is_given():
    no_buffer = RegionBufferModifier().apply(_config())
    five_pct = RegionBufferModifier(pct=5).apply(_config())

    assert no_buffer["region"] != _config()["region"]
    assert no_buffer["region"] == five_pct["region"]


def test_buffer_and_cut_explicit_zero_buffer_is_respected():
    for kwargs in ({"pct": 0}, {"cells": 0}, {"pct": "0", "cells": "0"}):
        config = RegionBufferModifier(**kwargs).apply(_config())

        assert config["region"] == _config()["region"]


def test_buffer_and_cut_default_replaces_the_preset_dem():
    """The cropped DEM must overwrite the buffered DEM that mr-globato delivers.

    copy_artifact matches on the DEM's name, so if the crop wrote anywhere
    else the un-cropped (buffered) DEM would be the one delivered.
    """
    preset_fn = (
        Path(globato.__file__).parent / "dem" / "hooks" / "presets" / "mr_globato.yaml"
    )
    hooks = yaml.safe_load(preset_fn.read_text())["hooks"]

    dem_output = [h for h in hooks if h["name"] == "ms_binary_cudem"][0]["args"][
        "output"
    ]
    delivered = [
        m for h in hooks if h["name"] == "copy_artifact" for m in h["args"]["match"]
    ]

    config = RegionBufferModifier(pct=20).apply(_config())

    assert _crop_output(config) == dem_output
    assert _crop_output(config) in delivered


# -----------------------------------------------------------------------------
# ensure-spatial-claim modifier
# -----------------------------------------------------------------------------


def _claim_config(hook_name="claim-grid-filter", global_hooks=None):
    config = {
        "modules": [
            {
                "module": "tnm",
                "hooks": [{"name": hook_name, "args": {"res": "1s"}}],
            }
        ]
    }
    if global_hooks is not None:
        config["global_hooks"] = global_hooks
    return config


def test_ensure_spatial_claim_inserts_global_hook_when_claim_grid_filter_is_used():
    config = _claim_config(global_hooks=[{"name": "audit"}])

    result = EnsureSpatialClaim().apply(config)

    assert [hook["name"] for hook in result["global_hooks"]] == [
        "spatial-claim",
        "audit",
    ]


def test_ensure_spatial_claim_accepts_claim_grid_filter_alias():
    config = _claim_config(hook_name="claim_grid_filter", global_hooks=[])

    result = EnsureSpatialClaim().apply(config)

    assert [hook["name"] for hook in result["global_hooks"]] == ["spatial-claim"]


def test_ensure_spatial_claim_does_not_duplicate_existing_hook():
    for name in ("spatial-claim", "spatial_claim"):
        config = _claim_config(global_hooks=[{"name": name}, {"name": "audit"}])

        result = EnsureSpatialClaim().apply(config)

        normalized = [hook["name"].replace("_", "-") for hook in result["global_hooks"]]
        assert normalized.count("spatial-claim") == 1
        assert normalized[-1] == "audit"


def test_ensure_spatial_claim_is_a_noop_without_claim_grid_filter():
    config = {
        "modules": [
            {
                "module": "tnm",
                "hooks": [{"name": "raster-warp"}],
            }
        ],
        "global_hooks": [{"name": "audit"}],
    }
    expected = {
        "modules": [
            {
                "module": "tnm",
                "hooks": [{"name": "raster-warp"}],
            }
        ],
        "global_hooks": [{"name": "audit"}],
    }

    assert EnsureSpatialClaim().apply(config) == expected


def test_ensure_spatial_claim_normalizes_missing_global_hooks():
    config = _claim_config()

    result = EnsureSpatialClaim().apply(config)

    assert result["global_hooks"] == [{"name": "spatial-claim"}]


def test_ensure_spatial_claim_handles_missing_or_empty_modules():
    for config in ({}, {"modules": None}, {"modules": []}):
        result = EnsureSpatialClaim().apply(config)

        assert result["global_hooks"] == []
