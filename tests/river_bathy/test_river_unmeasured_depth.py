"""Depth modes preserve measured inputs and distinguish modeled support."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from globato.bathy.science.river.configuration import RiverConfig
from globato.bathy.science.river.run import _require_measurement_support
from globato.bathy.science.river.science.modeled_offsets import (
    build_modeled_offset_points,
)
from globato.bathy.science.river.science.source_preparation.river_network import (
    RiverProviderNotApplicableError,
)


def frames():
    wse = gpd.GeoDataFrame(
        dict(
            point_id=["a", "b", "c"],
            station_m=[0.0, 10.0, 20.0],
            component_id=["1"] * 3,
            profile_group_id=["1"] * 3,
            wse_proxy_z_m=[5.0, 4.0, 3.0],
        ),
        geometry=gpd.points_from_xy([0, 10, 20], [0, 0, 0]),
        crs="EPSG:32619",
    )
    obs = wse.iloc[0:0][["point_id", "geometry"]].copy()
    obs["observed_offset_m"] = pd.Series(dtype=float)
    return wse, obs


def test_default_depth_and_observed_precedence():
    wse, obs = frames()
    assert RiverConfig().depth == 1.0
    assert RiverConfig().depth_mode == "auto"
    with pytest.raises(RuntimeError, match="no_observed_support"):
        build_modeled_offset_points(wse, obs, config=RiverConfig(depth_mode="measured"))
    result = build_modeled_offset_points(wse, obs)
    out = result.modeled_points
    assert result.global_observed_median_offset_m is None
    assert result.configured_depth_prior_used_m == 1.0
    assert out.observed_offset_m.isna().all()
    assert set(out.offset_confidence) == {"low"}
    assert set(out.offset_source) == {"hydraulic_geometry_configured_prior_scaffold"}
    np.testing.assert_allclose(out.offset_raw_bed_z_m, [4.0, 3.0, 2.0])
    obs = wse.iloc[[0, 2]][["point_id", "geometry"]].copy()
    obs["observed_offset_m"] = [2.0, 3.0]
    before = obs.copy(deep=True)
    default = build_modeled_offset_points(wse, obs)
    custom = build_modeled_offset_points(wse, obs, config=RiverConfig(depth=9.0))
    measured = build_modeled_offset_points(
        wse, obs, config=RiverConfig(depth_mode="measured")
    )
    pd.testing.assert_frame_equal(default.modeled_points, custom.modeled_points)
    pd.testing.assert_frame_equal(default.modeled_points, measured.modeled_points)
    assert default.configured_depth_prior_used_m is None
    fixed = build_modeled_offset_points(
        wse, obs, config=RiverConfig(depth=2.5, depth_mode="fixed")
    )
    assert fixed.modeled_points.observed_offset_m.isna().all()
    assert fixed.global_observed_median_offset_m is None
    assert fixed.configured_depth_prior_used_m == 2.5
    np.testing.assert_allclose(fixed.modeled_points.offset_modeled_m, 2.5)
    np.testing.assert_allclose(fixed.modeled_points.offset_raw_bed_z_m, [2.5, 1.5, 0.5])
    pd.testing.assert_frame_equal(obs, before)


def test_disconnected_component_only_uses_prior_in_auto_or_fixed():
    wse, obs = frames()
    other = wse.copy()
    other["point_id"] = ["d", "e", "f"]
    other["component_id"] = "2"
    # A second profile in the supported component still uses the existing
    # measured-derived scaffold, not the configured depth.
    connected = wse.copy()
    connected["point_id"] = ["g", "h", "i"]
    connected["profile_group_id"] = "2"
    obs = wse.iloc[[0, 2]][["point_id", "geometry"]].copy()
    obs["observed_offset_m"] = [2.0, 3.0]
    wse = pd.concat([wse, other, connected], ignore_index=True)
    result = build_modeled_offset_points(wse, obs, config=RiverConfig(depth=1.5))
    out = result.modeled_points
    np.testing.assert_allclose(
        out.loc[out.component_id == "2", "offset_modeled_m"], 1.5
    )
    assert set(out.loc[out.component_id == "2", "offset_source"]) == {
        "hydraulic_geometry_configured_prior_scaffold"
    }
    assert set(
        out.loc[
            (out.component_id == "1") & (out.profile_group_id == "2"), "offset_source"
        ]
    ) == {"hydraulic_geometry_global_prior_scaffold"}
    assert result.configured_depth_prior_used_m == 1.5
    measured = build_modeled_offset_points(
        wse, obs, config=RiverConfig(depth_mode="measured")
    )
    assert set(measured.modeled_points.component_id) == {"1"}
    assert measured.configured_depth_prior_used_m is None


@pytest.mark.parametrize(
    "depth", [0, -1, 0.01, 51, float("inf"), float("nan"), True, "1", None]
)
def test_invalid_depth(depth):
    with pytest.raises(ValueError, match="depth must"):
        RiverConfig(depth=depth)


@pytest.mark.parametrize("mode", ["prior_only", "AUTO", None, True])
def test_invalid_mode(mode):
    with pytest.raises(ValueError, match="depth_mode"):
        RiverConfig(depth_mode=mode)


def test_modes_require_wse_and_auto_does_not_bypass_rejected_bed():
    metrics = dict(
        wse={"centerline_supported_count": 0},
        measured_bed={"finite_bed_count": 0},
        observed_offsets={"finite_count": 0},
    )
    for mode in ("auto", "fixed", "measured"):
        with pytest.raises(RiverProviderNotApplicableError) as exc:
            _require_measurement_support(metrics, config=RiverConfig(depth_mode=mode))
        assert exc.value.reason_code == "no_centerline_wse_support"
    metrics["wse"]["centerline_supported_count"] = 5
    _require_measurement_support(metrics, config=RiverConfig())
    with pytest.raises(RiverProviderNotApplicableError) as exc:
        _require_measurement_support(metrics, config=RiverConfig(depth_mode="measured"))
    assert exc.value.reason_code == "no_measured_river_bed_support"
    metrics["measured_bed"]["finite_bed_count"] = 1
    with pytest.raises(RiverProviderNotApplicableError) as exc:
        _require_measurement_support(metrics, config=RiverConfig())
    assert exc.value.reason_code == "no_observed_river_bed_offsets"
    _require_measurement_support(metrics, config=RiverConfig(depth_mode="fixed"))
