"""Centerline bed-backbone science for the river provider."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from globato.bathy.science.river.science.artifact_validation import (
    validate_backbone_points_gpkg,
)

from globato.bathy.science.river.science.river_context import RiverWorkflowContext

from globato.bathy.science.river.science.uncertainty import (
    attach_river_backbone_support_confidence,
    attach_river_backbone_uncertainty,
)
from globato.bathy.science.river.science.backbone_confluences import (
    BackboneConfluenceParameters,
    apply_network_confluence_bed_continuity,
)
from globato.bathy.science.river.science.backbone_profiles import (
    BACKBONE_OBSERVED_ANCHOR_CONFLICT_LABELS,
    fit_backbone_profiles,
)
from globato.bathy.science.river.science.topology import profile_group_key


@dataclass(frozen=True, kw_only=True)
class BackboneStageRequest:
    context: RiverWorkflowContext
    wse: gpd.GeoDataFrame
    modeled_offset_points_path: Path
    finite_modeled_offset_count: int


@dataclass(frozen=True)
class BackboneSupportPreparation:
    wse: gpd.GeoDataFrame
    merged: gpd.GeoDataFrame | None
    formula_checks: tuple[dict[str, Any], ...]
    no_guidance: bool
    no_guidance_reason: str | None = None
    joined_record_count: int = 0
    finite_support_count: int = 0
    excluded_nonfinite_count: int = 0


@dataclass(frozen=True)
class BackboneConstructionResult:
    frame: gpd.GeoDataFrame
    formula_checks: tuple[dict[str, Any], ...]
    no_guidance: bool
    no_guidance_reason: str | None = None
    joined_record_count: int = 0
    finite_support_count: int = 0
    excluded_nonfinite_count: int = 0


_GROUP_FIELDS = (
    "component_id",
    "profile_group_id",
    "levelpath_id",
    "reach_id",
    "edge_id",
)


_BACKBONE_FLATNESS_DOMINANT_FRACTION_THRESHOLD = 0.65

_BACKBONE_FLATNESS_MIN_FINITE_COUNT = 20

_BACKBONE_MEANINGFUL_RANGE_M = 0.05

_BACKBONE_ROUND_DECIMALS = 2

_BACKBONE_FORMULA_TOLERANCE_M = 1.0e-6

_BACKBONE_MAX_DOWNSTREAM_RISE_PER_STEP_M = 0.25


def _value_summary(values: Any) -> dict[str, Any]:
    vals = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    vals = vals[np.isfinite(vals)]
    summary: dict[str, Any] = {
        "finite_count": int(vals.size),
        "min_m": None,
        "max_m": None,
        "range_m": None,
        "dominant_rounded_value_m": None,
        "dominant_rounded_count": 0,
        "dominant_rounded_fraction": None,
        "flatness_fail": False,
        "flatness_threshold": float(_BACKBONE_FLATNESS_DOMINANT_FRACTION_THRESHOLD),
        "flatness_min_finite_count": int(_BACKBONE_FLATNESS_MIN_FINITE_COUNT),
    }
    if vals.size == 0:
        return summary
    min_v = float(np.nanmin(vals))
    max_v = float(np.nanmax(vals))
    summary["min_m"] = min_v
    summary["max_m"] = max_v
    summary["range_m"] = float(max_v - min_v)
    rounded = np.round(vals, _BACKBONE_ROUND_DECIMALS)
    unique, counts = np.unique(rounded, return_counts=True)
    if counts.size:
        idx = int(np.argmax(counts))
        dominant_count = int(counts[idx])
        fraction = float(dominant_count / vals.size)
        summary["dominant_rounded_value_m"] = float(unique[idx])
        summary["dominant_rounded_count"] = dominant_count
        summary["dominant_rounded_fraction"] = fraction
        summary["flatness_fail"] = bool(
            vals.size >= _BACKBONE_FLATNESS_MIN_FINITE_COUNT
            and fraction >= _BACKBONE_FLATNESS_DOMINANT_FRACTION_THRESHOLD
        )
    return summary


def _max_abs_diff(a: Any, b: Any) -> float | None:
    av = np.asarray(pd.to_numeric(a, errors="coerce"), dtype=float)
    bv = np.asarray(pd.to_numeric(b, errors="coerce"), dtype=float)
    if av.shape != bv.shape:
        return None
    mask = np.isfinite(av) & np.isfinite(bv)
    if not np.any(mask):
        return None
    return float(np.nanmax(np.abs(av[mask] - bv[mask])))


def _classify_backbone_formula_handoff_group(grp: pd.DataFrame) -> dict[str, Any]:
    wse_summary = _value_summary(grp.get("wse_proxy_z_m", []))
    offset_summary = _value_summary(grp.get("offset_modeled_m", []))
    raw_summary = _value_summary(grp.get("bed_backbone_raw_z_m", []))
    wse_range = wse_summary.get("range_m")
    offset_range = offset_summary.get("range_m")
    wse_varies = bool(
        wse_range is not None and float(wse_range) >= _BACKBONE_MEANINGFUL_RANGE_M
    )
    offset_varies = bool(
        offset_range is not None and float(offset_range) >= _BACKBONE_MEANINGFUL_RANGE_M
    )
    raw_is_flat = bool(raw_summary.get("flatness_fail"))
    # Flatness is diagnostic shape information, not proof of a broken handoff.
    # The hard invariant below compares the actual WSE/offset/raw-bed artifacts
    # numerically.  A flat bed may be a legitimate result of covarying WSE and
    # depth offset.
    fail_reason = None
    if not raw_is_flat:
        status = "qc_raw_bed_not_flat"
    elif wse_varies and offset_varies:
        status = "qc_raw_bed_flat_with_covarying_wse_and_offset"
    elif wse_varies and not offset_varies:
        status = "qc_raw_bed_flat_with_variable_wse"
    else:
        status = "qc_raw_bed_flat_with_flat_or_weak_wse"
    return {
        "status": status,
        "fail_reason": fail_reason,
        "wse_proxy": wse_summary,
        "offset_modeled": offset_summary,
        "raw_bed": raw_summary,
    }


def _backbone_formula_handoff_guard(merged: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"wse_proxy_z_m", "offset_modeled_m", "bed_backbone_raw_z_m"}
    if not required.issubset(set(merged.columns)):
        return [
            {
                "group_key": "all",
                "record_count": int(len(merged)),
                "status": "fail_missing_formula_inputs",
                "fail_reason": "backbone_missing_wse_offset_raw_bed_inputs",
                "missing_columns": sorted(required.difference(set(merged.columns))),
            }
        ]
    checks: list[dict[str, Any]] = []
    keys = profile_group_key(merged)
    for _, grp_idx in keys.groupby(keys).groups.items():
        grp = merged.loc[list(grp_idx)].copy()
        check = _classify_backbone_formula_handoff_group(grp)
        check["group_key"] = (
            str(profile_group_key(grp).iloc[0]) if len(grp) else "unknown"
        )
        check["record_count"] = int(len(grp))
        if "offset_raw_bed_z_m" in grp.columns:
            formula_diff = _max_abs_diff(
                grp["bed_backbone_raw_z_m"], grp["offset_raw_bed_z_m"]
            )
            check["modeled_offset_raw_bed_max_abs_diff_m"] = formula_diff
            if (
                formula_diff is not None
                and formula_diff > _BACKBONE_FORMULA_TOLERANCE_M
            ):
                check["status"] = "fail_offset_raw_bed_disagrees_with_backbone_raw_bed"
                check["fail_reason"] = "backbone_raw_bed_formula_handoff_mismatch"
        else:
            check["modeled_offset_raw_bed_max_abs_diff_m"] = None
            check["status"] = "fail_missing_offset_raw_bed_handoff"
            check["fail_reason"] = "backbone_missing_modeled_offset_raw_bed_handoff"
        if "wse_proxy_z_m_modeled" in grp.columns:
            wse_diff = _max_abs_diff(grp["wse_proxy_z_m"], grp["wse_proxy_z_m_modeled"])
            check["modeled_offset_wse_max_abs_diff_m"] = wse_diff
            if wse_diff is not None and wse_diff > _BACKBONE_FORMULA_TOLERANCE_M:
                check["status"] = (
                    "fail_wse_disagrees_between_wse_and_modeled_offset_artifacts"
                )
                check["fail_reason"] = "backbone_wse_handoff_mismatch"
        if "station_m_modeled" in grp.columns:
            station_diff = _max_abs_diff(grp["station_m"], grp["station_m_modeled"])
            check["modeled_offset_station_max_abs_diff_m"] = station_diff
            if (
                station_diff is not None
                and station_diff > _BACKBONE_FORMULA_TOLERANCE_M
            ):
                check["status"] = (
                    "fail_station_disagrees_between_wse_and_modeled_offset_artifacts"
                )
                check["fail_reason"] = "backbone_station_handoff_mismatch"
        checks.append(check)
    return checks


def _apply_backbone_formula_guard_columns(
    out: pd.DataFrame, checks: list[dict[str, Any]]
) -> None:
    check_by_group = {str(check.get("group_key")): check for check in checks}
    keys = profile_group_key(out)
    for group_key, grp_idx in keys.groupby(keys).groups.items():
        check = check_by_group.get(str(group_key), {})
        raw_bed = check.get("raw_bed", {}) if isinstance(check, dict) else {}
        wse_proxy = check.get("wse_proxy", {}) if isinstance(check, dict) else {}
        offset_modeled = (
            check.get("offset_modeled", {}) if isinstance(check, dict) else {}
        )
        idx = list(grp_idx)
        out.loc[idx, "backbone_formula_guard_status"] = str(
            check.get("status", "not_evaluated")
        )
        out.loc[idx, "backbone_formula_guard_fail_reason"] = check.get("fail_reason")
        out.loc[idx, "backbone_group_wse_range_m"] = wse_proxy.get("range_m")
        out.loc[idx, "backbone_group_offset_range_m"] = offset_modeled.get("range_m")
        out.loc[idx, "backbone_group_raw_bed_range_m"] = raw_bed.get("range_m")
        out.loc[idx, "backbone_group_raw_bed_dominant_fraction"] = raw_bed.get(
            "dominant_rounded_fraction"
        )
        out.loc[idx, "backbone_group_raw_bed_handoff_max_abs_diff_m"] = check.get(
            "modeled_offset_raw_bed_max_abs_diff_m"
        )


def prepare_backbone_support(
    request: BackboneStageRequest,
) -> BackboneSupportPreparation:
    wse = request.wse.copy()
    modeled = gpd.read_file(request.modeled_offset_points_path).copy()
    if int(request.finite_modeled_offset_count) == 0:
        return BackboneSupportPreparation(
            wse=wse,
            merged=None,
            formula_checks=(),
            no_guidance=True,
            no_guidance_reason="no_finite_modeled_offset_support",
        )
    if "point_id" not in wse.columns or "point_id" not in modeled.columns:
        raise RuntimeError("river_workflow_backbone_missing_point_id")
    wse["point_id"] = wse["point_id"].astype(str)
    modeled["point_id"] = modeled["point_id"].astype(str)
    merged = wse.merge(
        modeled.drop(columns=["geometry"], errors="ignore"),
        on="point_id",
        how="inner",
        suffixes=("", "_modeled"),
        validate="one_to_one",
    )
    if merged.empty:
        raise RuntimeError("river_workflow_backbone_empty_join")
    merged["wse_proxy_z_m"] = pd.to_numeric(merged["wse_proxy_z_m"], errors="coerce")
    merged["offset_modeled_m"] = pd.to_numeric(
        merged["offset_modeled_m"], errors="coerce"
    )
    merged["backbone_profile_group_id"] = profile_group_key(merged).astype(str)
    merged["bed_backbone_raw_z_m"] = (
        merged["wse_proxy_z_m"] - merged["offset_modeled_m"]
    )

    joined_record_count = int(len(merged))
    geometry_valid = (
        ~merged.geometry.isna()
        & ~merged.geometry.is_empty
        & np.isfinite(merged.geometry.x.to_numpy(dtype=float))
        & np.isfinite(merged.geometry.y.to_numpy(dtype=float))
    )
    station_valid = np.isfinite(
        pd.to_numeric(merged["station_m"], errors="coerce").to_numpy(dtype=float)
    )
    modeled_raw_valid = np.ones(len(merged), dtype=bool)
    if "offset_raw_bed_z_m" in merged.columns:
        modeled_raw_valid = np.isfinite(
            pd.to_numeric(merged["offset_raw_bed_z_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
    finite_support = (
        np.isfinite(merged["wse_proxy_z_m"].to_numpy(dtype=float))
        & np.isfinite(merged["offset_modeled_m"].to_numpy(dtype=float))
        & np.isfinite(merged["bed_backbone_raw_z_m"].to_numpy(dtype=float))
        & modeled_raw_valid
        & station_valid
        & np.asarray(geometry_valid, dtype=bool)
    )
    merged = merged.loc[finite_support].copy()
    finite_support_count = int(len(merged))
    excluded_nonfinite_count = int(joined_record_count - finite_support_count)
    logging.getLogger(request.context.logger_name).info(
        "[RIVER][BACKBONE] Joint finite WSE/offset support: retained=%d excluded_nonfinite=%d joined=%d",
        finite_support_count,
        excluded_nonfinite_count,
        joined_record_count,
    )
    if merged.empty:
        return BackboneSupportPreparation(
            wse=wse,
            merged=None,
            formula_checks=(),
            no_guidance=True,
            no_guidance_reason="no_finite_joint_wse_offset_support",
            joined_record_count=joined_record_count,
            finite_support_count=0,
            excluded_nonfinite_count=excluded_nonfinite_count,
        )

    formula_checks = _backbone_formula_handoff_guard(merged)
    failures = [check for check in formula_checks if check.get("fail_reason")]
    if failures:
        detail = ";".join(
            f"{check.get('group_key')}:{check.get('fail_reason')}"
            for check in failures[:5]
        )
        raise RuntimeError(
            f"river_workflow_backbone_formula_handoff_fail:groups={len(failures)}:detail={detail}"
        )
    _apply_backbone_formula_guard_columns(merged, formula_checks)
    return BackboneSupportPreparation(
        wse=wse,
        merged=gpd.GeoDataFrame(merged, geometry="geometry", crs=wse.crs),
        formula_checks=tuple(formula_checks),
        no_guidance=False,
        joined_record_count=joined_record_count,
        finite_support_count=finite_support_count,
        excluded_nonfinite_count=excluded_nonfinite_count,
    )


def construct_bed_backbone(
    request: BackboneStageRequest,
    prepared: BackboneSupportPreparation,
) -> BackboneConstructionResult:
    if prepared.no_guidance:
        out = prepared.wse.iloc[0:0].copy()
        typed_columns = {
            "offset_modeled_m": "float64",
            "offset_raw_bed_z_m": "float64",
            "bed_backbone_raw_z_m": "float64",
            "bed_backbone_z_m": "float64",
            "backbone_formula_guard_status": "object",
            "bed_backbone_adjustment_m": "float64",
            "backbone_support_class": "object",
            "bed_backbone_source": "object",
            "bed_backbone_confidence": "object",
            "distance_to_nearest_wse_anchor_m": "float64",
            "wse_profile_uncertainty_m": "float64",
            "offset_profile_uncertainty_m": "float64",
            "profile_adjustment_uncertainty_m": "float64",
            "river_surface_uncertainty_m": "float64",
            "river_uncertainty_status": "object",
            "river_wse_support_confidence": "float64",
            "river_offset_support_confidence": "float64",
            "river_confluence_confidence_factor": "float64",
            "river_support_confidence": "float64",
            "river_support_confidence_reason": "object",
        }
        for column, dtype in typed_columns.items():
            if column not in out.columns:
                out[column] = pd.Series(index=out.index, dtype=dtype)
        return BackboneConstructionResult(
            frame=gpd.GeoDataFrame(out, geometry="geometry", crs=prepared.wse.crs),
            formula_checks=(),
            no_guidance=True,
            no_guidance_reason=prepared.no_guidance_reason,
            joined_record_count=prepared.joined_record_count,
            finite_support_count=prepared.finite_support_count,
            excluded_nonfinite_count=prepared.excluded_nonfinite_count,
        )

    if prepared.merged is None:
        raise RuntimeError("river_workflow_backbone_preparation_missing_merged_frame")
    river = request.context.cfg.river
    merged = fit_backbone_profiles(
        prepared.merged,
        full_weight_radius_m=float(river.anchor_density_radius_m),
        zero_weight_distance_m=float(river.scaffold_transition_m),
    )
    confluence_parameters = BackboneConfluenceParameters(
        anchor_density_radius_m=float(river.anchor_density_radius_m),
        scaffold_transition_m=float(river.scaffold_transition_m),
    )
    merged, _ = apply_network_confluence_bed_continuity(merged, confluence_parameters)
    merged["bed_backbone_adjustment_m"] = pd.to_numeric(
        merged["bed_backbone_z_m"], errors="coerce"
    ) - pd.to_numeric(merged["bed_backbone_raw_z_m"], errors="coerce")
    adj_abs = np.abs(
        pd.to_numeric(merged["bed_backbone_adjustment_m"], errors="coerce").to_numpy(
            dtype=float
        )
    )
    merged["bed_backbone_adjustment_class"] = "not_evaluated"
    finite_adj_mask = np.isfinite(adj_abs)
    merged.loc[
        finite_adj_mask & (adj_abs <= 1.0e-9), "bed_backbone_adjustment_class"
    ] = "none"
    merged.loc[
        finite_adj_mask & (adj_abs > 1.0e-9) & (adj_abs <= 0.25),
        "bed_backbone_adjustment_class",
    ] = "minor_local_smoothing"
    merged.loc[
        finite_adj_mask & (adj_abs > 0.25) & (adj_abs <= 0.50),
        "bed_backbone_adjustment_class",
    ] = "moderate_local_smoothing"
    merged.loc[
        finite_adj_mask & (adj_abs > 0.50) & (adj_abs <= 1.00),
        "bed_backbone_adjustment_class",
    ] = "large_local_smoothing_warning"
    merged.loc[
        finite_adj_mask & (adj_abs > 1.00) & (adj_abs <= 2.00),
        "bed_backbone_adjustment_class",
    ] = "very_large_adjustment_warning"
    merged.loc[
        finite_adj_mask & (adj_abs > 2.00) & (adj_abs <= 5.00),
        "bed_backbone_adjustment_class",
    ] = "severe_adjustment_warning"
    merged.loc[finite_adj_mask & (adj_abs > 5.00), "bed_backbone_adjustment_class"] = (
        "extreme_adjustment_warning"
    )
    merged["bed_backbone_adjustment_reason"] = merged["bed_backbone_adjustment_class"]
    junction_adjusted = (
        np.abs(
            pd.to_numeric(merged["junction_adjustment_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        > 1.0e-9
    )
    merged.loc[junction_adjusted, "bed_backbone_adjustment_reason"] = (
        "network_confluence_continuity"
    )
    merged["backbone_support_class"] = (
        merged["offset_support_class"].astype(str)
        if "offset_support_class" in merged.columns
        else "inferred"
    )
    merged["bed_backbone_source"] = (
        merged["offset_source"].astype(str)
        if "offset_source" in merged.columns
        else "wse_minus_modeled_offset"
    )
    observed_anchor_adjustment_mask = (
        finite_adj_mask
        & (adj_abs > 1.0e-9)
        & merged["backbone_support_class"]
        .astype(str)
        .isin(BACKBONE_OBSERVED_ANCHOR_CONFLICT_LABELS)
    )
    merged.loc[observed_anchor_adjustment_mask, "bed_backbone_adjustment_reason"] = (
        "observed_offset_anchor_preserved_input_difference"
    )
    guided_anchor = observed_anchor_adjustment_mask & (
        merged["bed_trend_guidance_weight"] < 1.0
    )
    merged.loc[guided_anchor, "bed_backbone_adjustment_reason"] = (
        "observed_offset_anchor_guidance_adjusted"
    )
    merged["bed_backbone_confidence"] = (
        merged["offset_confidence"].astype(str)
        if "offset_confidence" in merged.columns
        else "unknown"
    )
    merged, _ = attach_river_backbone_uncertainty(merged)
    merged = attach_river_backbone_support_confidence(
        merged,
        full_weight_radius_m=float(request.context.cfg.river.anchor_density_radius_m),
        zero_weight_distance_m=float(request.context.cfg.river.scaffold_transition_m),
    )
    keep = [
        c
        for c in (
            "point_id",
            "station_m",
            "station_downstream_m",
            "distance_to_outlet_m",
            "distance_to_downstream_junction_m",
            "distance_to_upstream_junction_m",
            "downstream_junction_id",
            "upstream_junction_id",
            "parent_edge_id",
            "parent_levelpath_id",
            "source_levelpath_id",
            "parent_profile_group_id",
            "junction_id",
            "junction_parent_levelpath_id",
            "junction_gap_before_m",
            "junction_gap_after_m",
            "junction_transition_m",
            "junction_adjustment_m",
            "junction_support_class",
            "branch_order",
            "network_direction_method",
            "network_direction_valid",
            "offset_model_station_m",
            "downstream_order_sign",
            "wse_station_slope_m_per_m",
            *_GROUP_FIELDS,
            "backbone_profile_group_id",
            "wse_proxy_z_m",
            "wse_support_z_m",
            "wse_profile_support_z_m",
            "wse_profile_support_source",
            "wse_profile_support_mode",
            "wse_confluence_adjustment_m",
            "wse_direction_method",
            "wse_direction_confidence",
            "observed_offset_m",
            "offset_anchor_weight",
            "bed_model_weight",
            "offset_modeled_m",
            "offset_raw_bed_z_m",
            "offset_source",
            "offset_support_class",
            "offset_confidence",
            "distance_to_nearest_wse_anchor_m",
            "upstream_wse_anchor_distance_m",
            "downstream_wse_anchor_distance_m",
            "distance_to_nearest_observed_offset_m",
            "upstream_observed_offset_distance_m",
            "channel_width_m",
            "downstream_observed_offset_distance_m",
            "bed_backbone_raw_z_m",
            "bed_backbone_z_m",
            "bed_trend_guidance_weight",
            "bed_backbone_adjustment_m",
            "bed_backbone_adjustment_class",
            "bed_backbone_adjustment_reason",
            "backbone_support_class",
            "bed_backbone_source",
            "bed_backbone_confidence",
            "wse_profile_uncertainty_m",
            "wse_uncertainty_method",
            "offset_profile_uncertainty_m",
            "offset_uncertainty_method",
            "profile_adjustment_uncertainty_m",
            "river_surface_uncertainty_m",
            "river_uncertainty_status",
            "river_wse_support_confidence",
            "river_offset_support_confidence",
            "river_confluence_confidence_factor",
            "river_support_confidence",
            "river_support_confidence_reason",
            "backbone_formula_guard_status",
            "backbone_formula_guard_fail_reason",
            "backbone_group_wse_range_m",
            "backbone_group_offset_range_m",
            "backbone_group_raw_bed_range_m",
            "backbone_group_raw_bed_dominant_fraction",
            "backbone_group_raw_bed_handoff_max_abs_diff_m",
            "geometry",
        )
        if c in merged.columns
    ]
    out = gpd.GeoDataFrame(
        merged[keep].copy(), geometry="geometry", crs=prepared.wse.crs
    )
    final_geometry_valid = (
        ~out.geometry.isna()
        & ~out.geometry.is_empty
        & np.isfinite(out.geometry.x.to_numpy(dtype=float))
        & np.isfinite(out.geometry.y.to_numpy(dtype=float))
    )
    final_finite = (
        np.isfinite(
            pd.to_numeric(out["station_m"], errors="coerce").to_numpy(dtype=float)
        )
        & np.isfinite(
            pd.to_numeric(out["wse_proxy_z_m"], errors="coerce").to_numpy(dtype=float)
        )
        & np.isfinite(
            pd.to_numeric(out["offset_modeled_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        & np.isfinite(
            pd.to_numeric(out["bed_backbone_raw_z_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        & np.isfinite(
            pd.to_numeric(out["bed_backbone_z_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        & np.asarray(final_geometry_valid, dtype=bool)
    )
    before_final_filter = int(len(out))
    out = out.loc[final_finite].copy()
    excluded_after_fit_count = int(before_final_filter - len(out))
    if excluded_after_fit_count:
        logging.getLogger(request.context.logger_name).warning(
            "[RIVER][BACKBONE] Excluded %d rows that became nonfinite during profile/confluence construction; finite_backbone=%d",
            excluded_after_fit_count,
            len(out),
        )
    sort_cols = [
        c
        for c in (
            *[c for c in _GROUP_FIELDS if c in out.columns],
            "station_m",
            "point_id",
        )
        if c in out.columns
    ]
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    no_guidance = bool(out.empty)
    return BackboneConstructionResult(
        frame=out,
        formula_checks=prepared.formula_checks,
        no_guidance=no_guidance,
        no_guidance_reason=(
            "no_finite_bed_backbone_after_fitting" if no_guidance else None
        ),
        joined_record_count=prepared.joined_record_count,
        finite_support_count=prepared.finite_support_count,
        excluded_nonfinite_count=prepared.excluded_nonfinite_count,
    )


def _points_in_export_grid(
    frame: gpd.GeoDataFrame, export_grid_template: Path
) -> gpd.GeoDataFrame:
    """Return points that fall inside the requested AOI export grid.

    The backbone artifact is built on the canonical solve domain, but the v793
    south failure proved that a bad flat segment can be limited to the export
    window. This helper lets the backbone stage evaluate that export subset
    before surface propagation or final DEM construction.
    """
    if frame.empty:
        return frame.copy()
    export_grid_template = Path(export_grid_template)
    if not export_grid_template.exists():
        raise RuntimeError(
            f"river_workflow_backbone_export_grid_missing:{export_grid_template}"
        )
    with rasterio.open(export_grid_template) as ds:
        bounds = ds.bounds
        grid_crs = ds.crs
    work = frame
    if work.crs is not None and grid_crs is not None and str(work.crs) != str(grid_crs):
        work = work.to_crs(grid_crs)
    if work.crs is None and grid_crs is not None:
        raise RuntimeError("river_workflow_backbone_export_subset_crs_missing")
    x = work.geometry.x.to_numpy(dtype=float)
    y = work.geometry.y.to_numpy(dtype=float)
    mask = (
        (x >= bounds.left)
        & (x <= bounds.right)
        & (y >= bounds.bottom)
        & (y <= bounds.top)
    )
    return frame.loc[mask].copy()


def _classify_export_subset_backbone_flatness(
    export_subset: pd.DataFrame,
) -> dict[str, Any]:
    """Classify flatness in the AOI export subset of the backbone artifact."""
    wse_summary = _value_summary(export_subset.get("wse_proxy_z_m", []))
    offset_summary = _value_summary(export_subset.get("offset_modeled_m", []))
    raw_summary = _value_summary(export_subset.get("bed_backbone_raw_z_m", []))
    final_summary = _value_summary(export_subset.get("bed_backbone_z_m", []))
    wse_flat = bool(wse_summary.get("flatness_fail"))
    offset_flat = bool(offset_summary.get("flatness_fail"))
    raw_flat = bool(raw_summary.get("flatness_fail"))
    final_flat = bool(final_summary.get("flatness_fail"))
    raw_flatness_source = "raw_not_flat"
    if raw_flat and wse_flat and offset_flat:
        raw_flatness_source = "wse_and_offset_flat"
    elif raw_flat and wse_flat:
        raw_flatness_source = "wse_flat"
    elif raw_flat and offset_flat:
        raw_flatness_source = "flat_after_wse_minus_constant_offset"
    elif raw_flat:
        raw_flatness_source = "raw_formula_output_flat"

    # Export flatness is scientific QC only.  It must not veto a candidate
    # surface because a genuinely flat local bed is possible.  Algebraic and
    # artifact-handoff invariants are enforced separately.
    fail_reason = None
    if final_flat and raw_flat:
        status = f"qc_export_subset_flat:{raw_flatness_source}"
    elif final_flat:
        status = "qc_export_subset_smoother_flattened_raw_signal"
    else:
        status = "passed"
    return {
        "status": status,
        "fail_reason": fail_reason,
        "record_count": int(len(export_subset)),
        "wse_proxy": wse_summary,
        "offset_modeled": offset_summary,
        "raw_bed": raw_summary,
        "final_bed": final_summary,
        "raw_flatness_source": raw_flatness_source,
        "flattening_introduced_by_backbone_smoother": bool(final_flat and not raw_flat),
    }


def review_backbone_export_subset_flatness(
    ctx: RiverWorkflowContext,
    backbone_points_path: Path | None = None,
) -> dict[str, Any]:
    """Report AOI-subset backbone shape QC for fresh or cached points."""
    path = Path(backbone_points_path or ctx.paths.centerline_bed_backbone_points)
    if not path.exists():
        raise RuntimeError(f"river_workflow_backbone_points_missing:{path}")
    frame = gpd.read_file(path).copy()
    validate_backbone_points_gpkg(path)
    export_subset = _points_in_export_grid(frame, ctx.paths.export_grid_template)
    check = _classify_export_subset_backbone_flatness(export_subset)
    if str(check.get("status", "")).startswith("qc_export_subset_"):
        final_bed = check.get("final_bed", {})
        logging.getLogger(ctx.logger_name).warning(
            "[RIVER][BACKBONE][QC] %s raw_flatness_source=%s dominant_value=%s fraction=%s",
            check.get("status"),
            check.get("raw_flatness_source"),
            final_bed.get("dominant_rounded_value_m"),
            final_bed.get("dominant_rounded_fraction"),
        )
    return check


def _write_working_backbone_points(
    ctx: RiverWorkflowContext, out: gpd.GeoDataFrame
) -> None:
    ctx.paths.centerline_bed_backbone_points.parent.mkdir(parents=True, exist_ok=True)
    if ctx.paths.centerline_bed_backbone_points.exists():
        ctx.paths.centerline_bed_backbone_points.unlink()
    out.to_file(ctx.paths.centerline_bed_backbone_points, driver="GPKG")
    validate_backbone_points_gpkg(ctx.paths.centerline_bed_backbone_points)


def _publish_no_guidance_backbone(
    ctx: RiverWorkflowContext,
) -> dict[str, int]:
    return {"record_count": 0, "finite_backbone_count": 0}


def _review_export_subset(request: BackboneStageRequest) -> None:
    ctx = request.context
    review_backbone_export_subset_flatness(
        ctx, ctx.paths.centerline_bed_backbone_points
    )


def publish_bed_backbone(
    request: BackboneStageRequest,
    constructed: BackboneConstructionResult,
) -> dict[str, int]:
    ctx = request.context
    out = constructed.frame
    _write_working_backbone_points(ctx, out)
    if constructed.no_guidance:
        return _publish_no_guidance_backbone(ctx)

    _review_export_subset(request)
    bed = pd.to_numeric(out["bed_backbone_z_m"], errors="coerce").to_numpy(dtype=float)
    finite_backbone_count = int(np.count_nonzero(np.isfinite(bed)))
    return {
        "record_count": int(len(out)),
        "finite_backbone_count": finite_backbone_count,
    }
