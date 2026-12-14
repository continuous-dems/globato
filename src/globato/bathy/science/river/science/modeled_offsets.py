"""Stage 4 support: modeled channel offsets.

This module is the single owner for the stage contract, numerical support,
publication, validation, and stage entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from globato.bathy.science.river.configuration import RiverConfig
from globato.bathy.science.river.science.artifact_validation import (
    validate_modeled_offset_points_gpkg,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.measurements import (
    MIN_OBSERVED_BED_SEPARATION_M,
)
from globato.bathy.science.river.science.topology import (
    PROFILE_GROUP_FIELDS,
    profile_group_key,
)

_SUPPORT_IDENTITY_FIELDS = (
    "component_id",
    "profile_group_id",
    "parent_profile_group_id",
    "source_levelpath_id",
    "levelpath_id",
    "reach_id",
    "edge_id",
)
_MIN_OFFSET_M = MIN_OBSERVED_BED_SEPARATION_M
_MAX_OFFSET_M = 50.0
_MIN_TAIL_BLEND_SCALE_M = 500.0
_MAX_TAIL_BLEND_SCALE_M = 3000.0
_NONFLOOR_EPS = 1.0e-6


@dataclass(frozen=True)
class ModeledOffsetBuildResult:
    modeled_points: gpd.GeoDataFrame
    global_observed_median_offset_m: float | None
    finite_modeled_offset_count: int
    configured_depth_prior_used_m: float | None = None


def _weighted_quantiles(values, weights, quantiles):
    """Use the existing quantiles when weights are equal."""
    if np.all(weights == weights[0]):
        return np.quantile(values, quantiles)
    order = np.argsort(values, kind="stable")
    ordered = weights[order] / np.max(weights)
    centers = (np.cumsum(ordered) - 0.5 * ordered) / ordered.sum()
    return np.interp(quantiles, centers, values[order])


def _unique_anchor_series(station, values, weights):
    sta = np.asarray(station, dtype=float)
    vals = np.asarray(values, dtype=float)
    usable = np.isfinite(sta) & np.isfinite(vals)
    if np.count_nonzero(usable) == 0:
        return (np.empty(0), np.empty(0), np.empty(0))
    sta = sta[usable]
    vals = vals[usable]
    weights = weights[usable]
    order = np.argsort(sta, kind="mergesort")
    sta = sta[order]
    vals = vals[order]
    weights = weights[order]
    unique_weights = []
    unique_sta: list[float] = []
    unique_vals: list[float] = []
    i = 0
    while i < len(sta):
        j = i + 1
        while j < len(sta) and abs(sta[j] - sta[i]) <= 1.0e-9:
            j += 1
        unique_sta.append(float(sta[i]))
        unique_vals.append(float(_weighted_quantiles(vals[i:j], weights[i:j], 0.5)))
        unique_weights.append(float(np.mean(weights[i:j])))
        i = j
    return np.asarray(unique_sta), np.asarray(unique_vals), np.asarray(unique_weights)


def _clamp_offset(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    vals = np.where(
        np.isfinite(vals), np.clip(vals, _MIN_OFFSET_M, _MAX_OFFSET_M), np.nan
    )
    return vals


def _smooth_anchor_values(values, weights, *, window=5):
    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return vals
    if not np.all(weights == weights[0]):
        # Two distinct points define the local interpolation without smoothing.
        if vals.size == 2:
            return vals
        half = window // 2
        return _clamp_offset(
            np.array(
                [
                    _weighted_quantiles(
                        vals[max(0, i - half) : i + half + 1],
                        weights[max(0, i - half) : i + half + 1],
                        0.5,
                    )
                    for i in range(vals.size)
                ]
            )
        )
    smoothed = (
        pd.Series(vals)
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )
    return _clamp_offset(smoothed)


def _component_prior(anchor_values, weights, *, global_median):
    vals = _clamp_offset(anchor_values)
    if vals.size == 0:
        return float(global_median)
    med, p75 = _weighted_quantiles(vals, weights, (0.5, 0.75))
    return float(np.clip(max(global_median, p75, med), _MIN_OFFSET_M, _MAX_OFFSET_M))


def _global_prior_offset(observed_offsets, weights):
    vals = _clamp_offset(observed_offsets)
    if vals.size == 0:
        raise RuntimeError("river_workflow_modeled_offset_no_observed_support_anywhere")
    nonfloor = vals > (_MIN_OFFSET_M + _NONFLOOR_EPS)
    if np.any(nonfloor):
        vals, weights = vals[nonfloor], weights[nonfloor]
    med, p75 = _weighted_quantiles(vals, weights, (0.5, 0.75))
    return float(np.clip(max(med, p75), _MIN_OFFSET_M, _MAX_OFFSET_M))


def _tail_blend(
    station: np.ndarray,
    *,
    edge_station: float,
    edge_value: float,
    prior_value: float,
    scale_m: float,
) -> np.ndarray:
    sta = np.asarray(station, dtype=float)
    if scale_m <= 0.0:
        return np.full(sta.shape, fill_value=float(prior_value), dtype=float)
    distance = np.maximum(0.0, np.abs(sta - float(edge_station)))
    weight = np.clip(distance / float(scale_m), 0.0, 1.0)
    blended = (1.0 - weight) * float(edge_value) + weight * float(prior_value)
    return _clamp_offset(blended)


def _prepare_wse_observed_merge(
    wse: gpd.GeoDataFrame, observed: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    prepared_wse = wse.copy()
    if "point_id" not in prepared_wse.columns:
        raise RuntimeError("river_workflow_modeled_offset_missing_point_id")
    prepared_wse["point_id"] = prepared_wse["point_id"].astype(str)
    if "station_m" not in prepared_wse.columns:
        raise RuntimeError("river_workflow_modeled_offset_missing_station_m")
    prepared_wse["station_m"] = pd.to_numeric(
        prepared_wse["station_m"], errors="coerce"
    )
    if "station_downstream_m" in prepared_wse.columns:
        prepared_wse["station_downstream_m"] = pd.to_numeric(
            prepared_wse["station_downstream_m"], errors="coerce"
        )
    else:
        prepared_wse["station_downstream_m"] = prepared_wse["station_m"]
    prepared_wse["offset_model_station_m"] = prepared_wse["station_downstream_m"]

    obs_cols = [
        c
        for c in (
            "point_id",
            "observed_offset_m",
            "offset_observed_m",
            "offset_used_m",
            "offset_qc_pass",
            "offset_support_class",
            "offset_confidence",
            "offset_reject_reason",
            "offset_anchor_weight",
            "offset_qc_class",
            "offset_anchor_role",
            "bed_model_weight",
        )
        if c in observed.columns
    ]
    prepared_observed = observed.copy()
    if "point_id" not in obs_cols:
        prepared_observed = prepared_observed.iloc[0:0].copy()
        prepared_observed["point_id"] = pd.Series(dtype="object")
        prepared_observed["observed_offset_m"] = pd.Series(dtype="float64")
        prepared_observed["offset_used_m"] = pd.Series(dtype="float64")
        obs_cols = ["point_id", "observed_offset_m", "offset_used_m"]
    prepared_observed = prepared_observed[obs_cols].copy()
    prepared_observed["point_id"] = prepared_observed["point_id"].astype(str)
    if "offset_used_m" in prepared_observed.columns:
        prepared_observed["observed_offset_m"] = pd.to_numeric(
            prepared_observed["offset_used_m"], errors="coerce"
        )
    else:
        prepared_observed["observed_offset_m"] = pd.to_numeric(
            prepared_observed["observed_offset_m"], errors="coerce"
        )
    if "offset_anchor_weight" in prepared_observed.columns:
        prepared_observed["offset_anchor_weight"] = pd.to_numeric(
            prepared_observed["offset_anchor_weight"], errors="coerce"
        ).clip(lower=0.0, upper=1.0)
    else:
        prepared_observed["offset_anchor_weight"] = np.where(
            np.isfinite(prepared_observed["observed_offset_m"].to_numpy(dtype=float)),
            1.0,
            0.0,
        )
    if "bed_model_weight" not in prepared_observed.columns:
        prepared_observed["bed_model_weight"] = 1.0
    return prepared_wse.merge(
        prepared_observed, on="point_id", how="left", validate="one_to_one"
    )


def _anchor_distances(
    station: np.ndarray, anchor_station: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sta = np.asarray(station, dtype=float)
    anchors = np.asarray(anchor_station, dtype=float)
    nearest = np.full(sta.shape, np.nan, dtype=float)
    upstream = np.full(sta.shape, np.nan, dtype=float)
    downstream = np.full(sta.shape, np.nan, dtype=float)
    anchors = np.sort(anchors[np.isfinite(anchors)])
    if anchors.size == 0:
        return nearest, upstream, downstream
    for i, s in enumerate(sta):
        if not np.isfinite(s):
            continue
        diffs = anchors - s
        nearest[i] = float(np.nanmin(np.abs(diffs)))
        up = anchors[anchors <= s]
        dn = anchors[anchors >= s]
        if up.size:
            upstream[i] = float(s - up.max())
        if dn.size:
            downstream[i] = float(dn.min() - s)
    return nearest, upstream, downstream


def _component_span(station: np.ndarray) -> float:
    sta = np.asarray(station, dtype=float)
    finite = sta[np.isfinite(sta)]
    if finite.size == 0:
        return 0.0
    return float(np.nanmax(finite) - np.nanmin(finite))


def build_modeled_offset_points(
    wse: gpd.GeoDataFrame,
    observed: gpd.GeoDataFrame,
    *,
    config: RiverConfig = RiverConfig(),
) -> ModeledOffsetBuildResult:
    # Keep the observed-offset artifact intact; fixed mode must not pass
    # measured anchors to downstream backbone or uncertainty construction.
    if config.depth_mode == "fixed":
        observed = observed.iloc[0:0]
    merged = _prepare_wse_observed_merge(wse, observed)
    group_keys = profile_group_key(merged)
    global_obs = pd.to_numeric(merged["observed_offset_m"], errors="coerce").to_numpy(
        dtype=float
    )
    observed_mask = np.isfinite(global_obs)
    finite_global = global_obs[observed_mask]
    global_weights = merged["bed_model_weight"].to_numpy(dtype=float)[observed_mask]
    if not np.isfinite(global_weights).all() or np.any(global_weights <= 0):
        raise ValueError("Observed River offsets require positive model weights")
    prior_only = finite_global.size == 0
    supported_components = set(merged.loc[observed_mask, "component_id"])
    global_median: float | None = None
    if prior_only:
        if config.depth_mode == "measured":
            raise RuntimeError(
                "river_workflow_modeled_offset_no_observed_support_anywhere"
            )
        global_prior = float(config.depth)
    else:
        global_median = float(
            np.clip(
                _weighted_quantiles(finite_global, global_weights, 0.5),
                _MIN_OFFSET_M,
                _MAX_OFFSET_M,
            )
        )
        global_prior = _global_prior_offset(finite_global, global_weights)
    merged["offset_modeled_m"] = np.nan
    merged["offset_source"] = ""
    merged["offset_support_class"] = ""
    merged["offset_confidence"] = ""
    merged["distance_to_nearest_observed_offset_m"] = np.nan
    merged["upstream_observed_offset_distance_m"] = np.nan
    merged["downstream_observed_offset_distance_m"] = np.nan
    merged["offset_model_station_m"] = pd.to_numeric(
        merged.get("offset_model_station_m", merged["station_m"]), errors="coerce"
    )
    configured_prior_used = False
    for _, grp_idx in group_keys.groupby(group_keys).groups.items():
        grp = merged.loc[list(grp_idx)].copy()
        grp = grp.sort_values("offset_model_station_m", kind="mergesort")
        sta = pd.to_numeric(grp["offset_model_station_m"], errors="coerce").to_numpy(
            dtype=float
        )
        obs = pd.to_numeric(grp["observed_offset_m"], errors="coerce").to_numpy(
            dtype=float
        )
        modeled = np.full((len(grp),), np.nan, dtype=float)
        source = np.full((len(grp),), "unsupported", dtype=object)
        support = np.full((len(grp),), "unsupported_no_confident_offset", dtype=object)
        confidence = np.full((len(grp),), "low", dtype=object)
        weights = grp["bed_model_weight"].to_numpy(dtype=float)
        anchor_sta, anchor_val, anchor_weight = _unique_anchor_series(
            sta, _clamp_offset(obs), weights
        )
        finite_station = np.isfinite(sta)
        observed_mask = np.isfinite(obs)
        nearest, upstream, downstream = _anchor_distances(sta, anchor_sta)
        component_station_span = _component_span(sta)
        if anchor_sta.size >= 2:
            smoothed_anchor_val = _smooth_anchor_values(anchor_val, anchor_weight)
            prior_value = _component_prior(
                anchor_val, anchor_weight, global_median=global_prior
            )
            in_range = (
                finite_station
                & (sta >= float(anchor_sta.min()))
                & (sta <= float(anchor_sta.max()))
            )
            if np.all(anchor_weight == anchor_weight[0]):
                modeled[in_range] = np.interp(
                    sta[in_range], anchor_sta, smoothed_anchor_val
                )
            else:
                relative_weights = anchor_weight / anchor_weight.max()
                # Distance interpolation remains local to the two bracketing anchors.
                modeled[in_range] = np.interp(
                    sta[in_range], anchor_sta, smoothed_anchor_val * relative_weights
                ) / np.interp(sta[in_range], anchor_sta, relative_weights)
            source[in_range] = "longitudinal_interpolation_between_observed_offsets"
            support[in_range] = "interpolated_between_observed_offsets"
            confidence[in_range] = "medium"
            component_anchor_span = float(anchor_sta.max() - anchor_sta.min())
            tail_scale_m = max(
                _MIN_TAIL_BLEND_SCALE_M,
                min(_MAX_TAIL_BLEND_SCALE_M, component_anchor_span * 0.33),
            )
            near_threshold_m = max(
                _MIN_TAIL_BLEND_SCALE_M, min(_MAX_TAIL_BLEND_SCALE_M, tail_scale_m)
            )
            left_tail = finite_station & (sta < float(anchor_sta.min()))
            if np.any(left_tail):
                modeled[left_tail] = _tail_blend(
                    sta[left_tail],
                    edge_station=float(anchor_sta.min()),
                    edge_value=float(smoothed_anchor_val[0]),
                    prior_value=prior_value,
                    scale_m=tail_scale_m,
                )
                source[left_tail] = (
                    "tail_blend_from_nearest_observed_offset_to_component_prior"
                )
                near = left_tail & np.isfinite(nearest) & (nearest <= near_threshold_m)
                far = left_tail & ~near
                support[near] = "near_observed_offset_supported"
                support[far] = "low_support_scaffolded"
                confidence[near] = "low_medium"
                confidence[far] = "low"
            right_tail = finite_station & (sta > float(anchor_sta.max()))
            if np.any(right_tail):
                modeled[right_tail] = _tail_blend(
                    sta[right_tail],
                    edge_station=float(anchor_sta.max()),
                    edge_value=float(smoothed_anchor_val[-1]),
                    prior_value=prior_value,
                    scale_m=tail_scale_m,
                )
                source[right_tail] = (
                    "tail_blend_from_nearest_observed_offset_to_component_prior"
                )
                near = right_tail & np.isfinite(nearest) & (nearest <= near_threshold_m)
                far = right_tail & ~near
                support[near] = "near_observed_offset_supported"
                support[far] = "low_support_scaffolded"
                confidence[near] = "low_medium"
                confidence[far] = "low"
        elif anchor_sta.size == 1:
            prior_value = _component_prior(
                anchor_val, anchor_weight, global_median=global_prior
            )
            tail_scale_m = max(
                _MIN_TAIL_BLEND_SCALE_M,
                min(_MAX_TAIL_BLEND_SCALE_M, component_station_span * 0.33),
            )
            modeled[finite_station] = _tail_blend(
                sta[finite_station],
                edge_station=float(anchor_sta[0]),
                edge_value=float(anchor_val[0]),
                prior_value=prior_value,
                scale_m=tail_scale_m,
            )
            source[finite_station] = "single_observed_offset_blend_to_component_prior"
            near_threshold_m = max(
                _MIN_TAIL_BLEND_SCALE_M, min(_MAX_TAIL_BLEND_SCALE_M, tail_scale_m)
            )
            near = finite_station & np.isfinite(nearest) & (nearest <= near_threshold_m)
            far = finite_station & ~near
            support[near] = "near_observed_offset_supported"
            support[far] = "low_support_scaffolded"
            confidence[near] = "low_medium"
            confidence[far] = "low"
        else:
            component_supported = grp["component_id"].iloc[0] in supported_components
            configured = config.depth_mode == "fixed" or (
                config.depth_mode == "auto" and not component_supported
            )
            if config.depth_mode == "measured" and not component_supported:
                # No survey-constrained depths in this disconnected component.
                continue
            modeled[finite_station] = config.depth if configured else global_prior
            configured_prior_used |= configured and bool(np.any(finite_station))
            # No local anchors: distinguish a configured depth from the
            # existing measured-derived scaffold in supported components.
            source[finite_station] = (
                "hydraulic_geometry_configured_prior_scaffold"
                if configured
                else "hydraulic_geometry_global_prior_scaffold"
            )
            support[finite_station] = "hydraulic_geometry_unmeasured"
            confidence[finite_station] = "low" if configured else "medium"
        if np.any(observed_mask):
            modeled[observed_mask] = _clamp_offset(obs[observed_mask])
            source[observed_mask] = "observed_offset_anchor"
            support[observed_mask] = "observed_offset_supported"
            confidence[observed_mask] = "high"
        modeled = _clamp_offset(modeled)
        merged.loc[grp.index, "offset_modeled_m"] = modeled
        merged.loc[grp.index, "offset_source"] = source
        merged.loc[grp.index, "offset_support_class"] = support
        merged.loc[grp.index, "offset_confidence"] = confidence
        merged.loc[grp.index, "distance_to_nearest_observed_offset_m"] = nearest
        merged.loc[grp.index, "upstream_observed_offset_distance_m"] = upstream
        merged.loc[grp.index, "downstream_observed_offset_distance_m"] = downstream
    if "wse_proxy_z_m" in merged.columns:
        wse_proxy = pd.to_numeric(merged["wse_proxy_z_m"], errors="coerce").to_numpy(
            dtype=float
        )
        modeled_offset = pd.to_numeric(
            merged["offset_modeled_m"], errors="coerce"
        ).to_numpy(dtype=float)
        merged["offset_raw_bed_z_m"] = wse_proxy - modeled_offset
    keep = [
        c
        for c in (
            "point_id",
            "station_m",
            "station_downstream_m",
            "offset_model_station_m",
            *_SUPPORT_IDENTITY_FIELDS,
            "wse_proxy_z_m",
            "observed_offset_m",
            "bed_model_weight",
            "offset_anchor_weight",
            "offset_qc_class",
            "offset_anchor_role",
            "offset_modeled_m",
            "offset_source",
            "offset_support_class",
            "offset_confidence",
            "distance_to_nearest_observed_offset_m",
            "upstream_observed_offset_distance_m",
            "downstream_observed_offset_distance_m",
            "offset_raw_bed_z_m",
            "geometry",
        )
        if c in merged.columns
    ]
    if config.depth_mode == "measured":
        merged = merged.loc[merged["component_id"].isin(supported_components)]
    out = gpd.GeoDataFrame(merged[keep].copy(), geometry="geometry", crs=wse.crs)
    sort_cols = [
        c
        for c in (
            *[c for c in PROFILE_GROUP_FIELDS if c in out.columns],
            "offset_model_station_m",
            "point_id",
        )
        if c in out.columns
    ]
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    finite = int(
        np.count_nonzero(
            np.isfinite(
                pd.to_numeric(out["offset_modeled_m"], errors="coerce").to_numpy(
                    dtype=float
                )
            )
        )
    )
    return ModeledOffsetBuildResult(
        modeled_points=out,
        global_observed_median_offset_m=global_median,
        finite_modeled_offset_count=finite,
        configured_depth_prior_used_m=(
            float(config.depth) if configured_prior_used else None
        ),
    )


# Typed modeled-offset stage and publication.
_OFFSET_FORMULA_TOLERANCE_M = 1.0e-6


def _validate_modeled_offset_formula(out: gpd.GeoDataFrame) -> float:
    """Require the published raw bed to equal WSE minus modeled offset."""
    required = {"wse_proxy_z_m", "offset_modeled_m", "offset_raw_bed_z_m"}
    missing = required.difference(out.columns)
    if missing:
        raise RuntimeError(
            "river_modeled_offset_construction_invalid:"
            f"missing_formula_inputs={sorted(missing)}"
        )
    expected = pd.to_numeric(out["wse_proxy_z_m"], errors="coerce").to_numpy(
        dtype=float
    ) - pd.to_numeric(out["offset_modeled_m"], errors="coerce").to_numpy(dtype=float)
    actual = pd.to_numeric(out["offset_raw_bed_z_m"], errors="coerce").to_numpy(
        dtype=float
    )
    finite = np.isfinite(expected) & np.isfinite(actual)
    if not np.any(finite):
        raise RuntimeError(
            "river_modeled_offset_construction_invalid:no_finite_formula_rows"
        )
    max_abs_diff = float(np.max(np.abs(actual[finite] - expected[finite])))
    if max_abs_diff > _OFFSET_FORMULA_TOLERANCE_M:
        raise RuntimeError(
            "river_modeled_offset_construction_invalid:"
            f"raw_bed_formula_mismatch:max_abs_diff_m={max_abs_diff:.9g}"
        )
    return max_abs_diff


def run_modeled_offset_stage(
    ctx: RiverWorkflowContext,
    wse: gpd.GeoDataFrame,
    observed_offset_points_path: Path,
) -> tuple[Path, dict[str, Any]]:
    wse = wse.copy()
    observed = gpd.read_file(observed_offset_points_path).copy()
    build_result = build_modeled_offset_points(wse, observed, config=ctx.cfg.river)
    out = build_result.modeled_points
    _validate_modeled_offset_formula(out)

    if ctx.paths.centerline_modeled_offset_points.exists():
        ctx.paths.centerline_modeled_offset_points.unlink()
    out.to_file(ctx.paths.centerline_modeled_offset_points, driver="GPKG")
    validate_modeled_offset_points_gpkg(ctx.paths.centerline_modeled_offset_points)

    return ctx.paths.centerline_modeled_offset_points, {
        "record_count": int(len(out)),
        "finite_count": int(build_result.finite_modeled_offset_count),
        "global_observed_median_offset_m": build_result.global_observed_median_offset_m,
        "configured_depth_prior_used_m": build_result.configured_depth_prior_used_m,
        "depth_mode": ctx.cfg.river.depth_mode,
        "depth_m": ctx.cfg.river.depth,
    }
