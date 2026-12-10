"""Measured river-bed support and observed WSE-to-bed offsets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from globato.bathy.science.river.science.artifact_validation import (
    validate_authoritative_bed_points_gpkg,
    validate_observed_offset_points_gpkg,
)
from globato.bathy.science.river.science.centerline_support import (
    sample_raster_to_points,
    validate_centerline_authoritative_bed,
    validate_observed_offsets,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.stage_results import AuthoritativeStageResult


def _require_canonical_authoritative_inputs(
    ctx: RiverWorkflowContext,
    authoritative_result: AuthoritativeStageResult,
) -> tuple[Path, Path]:
    expected_measured = Path(ctx.authoritative_measured_only_path)
    expected_support = Path(ctx.authoritative_support_mask_path)
    if not expected_measured.exists():
        raise RuntimeError(
            f"river_workflow_missing_canonical_measured_only:{expected_measured}"
        )
    if not expected_support.exists():
        raise RuntimeError(
            f"river_workflow_missing_canonical_support_mask:{expected_support}"
        )
    actual_measured = Path(
        authoritative_result.solve_authoritative_base_measured_only_path
    )
    actual_support = Path(authoritative_result.solve_authoritative_support_mask_path)
    if actual_measured.resolve() != expected_measured.resolve():
        raise RuntimeError(
            f"river_workflow_authoritative_bed_noncanonical_measured_source:{actual_measured}:{expected_measured}"
        )
    if actual_support.resolve() != expected_support.resolve():
        raise RuntimeError(
            f"river_workflow_authoritative_bed_noncanonical_support_source:{actual_support}:{expected_support}"
        )
    bed_raster = ctx.authoritative_bed_path
    if not bed_raster.is_file():
        raise RuntimeError(
            f"river_workflow_missing_canonical_bed_observations:{bed_raster}"
        )
    return bed_raster, expected_support


def _sample_authoritative_bed_from_canonical_rasters(
    centerline_points_gdf: gpd.GeoDataFrame,
    *,
    bed_raster_path: Path,
    support_mask_path: Path,
    ctx: RiverWorkflowContext,
) -> tuple[gpd.GeoDataFrame, dict[str, object]]:
    measured_vals, sample_method, snap_distance_m, measured_diag = (
        sample_raster_to_points(centerline_points_gdf, bed_raster_path)
    )
    # This raster already screens donors on the source and solve grids.
    # Keep the bounded search for eligible bed samples near the centerline.
    bed_mask = np.isfinite(measured_vals)
    with rasterio.open(bed_raster_path) as ds:
        has_weights = ds.count >= 2 and ds.descriptions[1] == "model_weight"
    # The canonical raster enforces identical valid support in both bands.
    # Sampling band two uses the same containing cell or same snapped cell.
    model_weights = (
        sample_raster_to_points(centerline_points_gdf, bed_raster_path, band=2)[0]
        if has_weights
        else np.ones_like(measured_vals)
    )
    if np.any(bed_mask & (~np.isfinite(model_weights) | (model_weights <= 0))):
        raise ValueError("River bed measurements lack valid model weights")
    support_mask = bed_mask.copy()
    keep_mask = bed_mask
    support_diag = {
        "support_source": "finite_canonical_bed_support_sample",
        "search_radius_cells": int(measured_diag.get("search_radius_cells", 0)),
        "finite_support_count": int(np.count_nonzero(support_mask)),
    }

    out = centerline_points_gdf.copy()
    out["authoritative_support_present"] = support_mask.astype(np.uint8)
    out["authoritative_bed_z_m"] = pd.to_numeric(measured_vals, errors="coerce")
    out["bed_model_weight"] = model_weights
    out["authoritative_bed_sample_method"] = sample_method
    out["authoritative_bed_snap_distance_m"] = snap_distance_m
    out["authoritative_source_role"] = "canonical_authoritative_bed"
    out["authoritative_source_path"] = str(bed_raster_path)
    # The support mask describes all measurements. Bed eligibility is encoded
    # by the valid cells in the bed raster.
    out["authoritative_support_mask_path"] = str(support_mask_path)
    out["canonical_system_id"] = (
        str(ctx.canonical_system_id) if ctx.canonical_system_id is not None else None
    )
    out = gpd.GeoDataFrame(
        out.loc[keep_mask].copy(), geometry="geometry", crs=centerline_points_gdf.crs
    )
    keep_cols = [
        c
        for c in (
            "point_id",
            "station_m",
            "component_id",
            "profile_group_id",
            "parent_profile_group_id",
            "source_levelpath_id",
            "levelpath_id",
            "reach_id",
            "edge_id",
            "authoritative_bed_z_m",
            "bed_model_weight",
            "authoritative_bed_sample_method",
            "authoritative_bed_snap_distance_m",
            "authoritative_support_present",
            "authoritative_source_role",
            "authoritative_source_path",
            "authoritative_support_mask_path",
            "canonical_system_id",
            "geometry",
        )
        if c in out.columns
    ]
    out = out[keep_cols]
    sort_cols = [c for c in ("station_m", "point_id") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    diagnostics = {
        "canonical_solve_aoi": str(ctx.solve_aoi),
        "canonical_system_id": str(ctx.canonical_system_id)
        if ctx.canonical_system_id is not None
        else None,
        "canonical_network_gpkg": str(ctx.network_gpkg),
        "measured_raster_path": str(bed_raster_path),
        "support_mask_path": str(support_mask_path),
        "stations_attempted": int(len(centerline_points_gdf)),
        "support_positive_count": int(np.count_nonzero(support_mask)),
        "finite_measured_count": int(np.count_nonzero(bed_mask)),
        "written_record_count": int(len(out)),
        "measured_sampling": measured_diag,
        "support_sampling": support_diag,
        "support_search_radius_cells": int(measured_diag.get("search_radius_cells", 0)),
        "exact_centerline_bed_count": int(measured_diag.get("exact_finite_count", 0)),
        "snapped_centerline_bed_count": int(
            measured_diag.get("window_fallback_count", 0)
        ),
    }
    return out, diagnostics


def run_authoritative_bed_stage(
    ctx: RiverWorkflowContext,
    centerline_points_path: Path,
    authoritative_result: AuthoritativeStageResult,
) -> tuple[Path, dict[str, int]]:
    bed_raster_path, support_mask_path = _require_canonical_authoritative_inputs(
        ctx, authoritative_result
    )
    centerline = gpd.read_file(centerline_points_path)
    gdf, diagnostics = _sample_authoritative_bed_from_canonical_rasters(
        centerline,
        bed_raster_path=bed_raster_path,
        support_mask_path=support_mask_path,
        ctx=ctx,
    )
    validation = validate_centerline_authoritative_bed(gdf)
    if not validation.get("valid"):
        raise RuntimeError(
            f"river_workflow_authoritative_bed_invalid:{validation}:sampling={diagnostics}"
        )
    if ctx.paths.centerline_authoritative_bed_points.exists():
        ctx.paths.centerline_authoritative_bed_points.unlink()
    gdf.to_file(ctx.paths.centerline_authoritative_bed_points, driver="GPKG")
    validate_authoritative_bed_points_gpkg(
        ctx.paths.centerline_authoritative_bed_points
    )
    return ctx.paths.centerline_authoritative_bed_points, {
        "record_count": int(len(gdf)),
        "finite_bed_count": int(validation.get("finite_authoritative_bed_count", 0)),
    }


MIN_OBSERVED_BED_SEPARATION_M = 0.10
_STRONG_ANCHOR_WEIGHT = 1.0


def _normalize_frame(
    gdf: gpd.GeoDataFrame, value_col: str, *, role: str
) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["point_id"] = out["point_id"].astype(str)
    out["station_m"] = pd.to_numeric(out["station_m"], errors="coerce")
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    optional_cols = (
        "component_id",
        "levelpath_id",
        "reach_id",
        "edge_id",
        "station_downstream_m",
        "wse_direction_method",
        "wse_direction_confidence",
        "authoritative_support_present",
        "authoritative_source_role",
        "authoritative_source_path",
        "authoritative_support_mask_path",
        "authoritative_bed_sample_method",
        "authoritative_bed_snap_distance_m",
        "bed_model_weight",
        "canonical_system_id",
    )
    keep = [
        c
        for c in ("point_id", "station_m", value_col, *optional_cols, "geometry")
        if c in out.columns
    ]
    out = gpd.GeoDataFrame(out[keep].copy(), geometry="geometry", crs=gdf.crs)
    out = out.dropna(subset=["point_id", "station_m"])
    out = (
        out.sort_values(["point_id", "station_m"], kind="mergesort")
        .drop_duplicates(subset=["point_id"], keep="first")
        .reset_index(drop=True)
    )
    if role == "wse":
        rename = {
            "station_downstream_m": "wse_station_downstream_m",
            "wse_direction_method": "wse_direction_method",
            "wse_direction_confidence": "wse_direction_confidence",
        }
    elif role == "bed":
        rename = {
            "authoritative_support_present": "bed_authoritative_support_present",
            "authoritative_source_role": "bed_authoritative_source_role",
            "authoritative_source_path": "bed_authoritative_source_path",
            "authoritative_support_mask_path": "bed_authoritative_support_mask_path",
            "authoritative_bed_sample_method": "bed_authoritative_bed_sample_method",
            "authoritative_bed_snap_distance_m": "bed_authoritative_bed_snap_distance_m",
            "canonical_system_id": "bed_canonical_system_id",
        }
    else:
        rename = {}
    return out.rename(columns={k: v for k, v in rename.items() if k in out.columns})


def _build_observed_offset_candidates(
    wse_points_gdf: gpd.GeoDataFrame,
    authoritative_bed_gdf: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    warnings: list[str] = []
    wse = _normalize_frame(wse_points_gdf, "wse_proxy_z_m", role="wse")
    bed = _normalize_frame(authoritative_bed_gdf, "authoritative_bed_z_m", role="bed")
    bed_cols = [
        c
        for c in (
            "point_id",
            "authoritative_bed_z_m",
            "bed_model_weight",
            "bed_authoritative_support_present",
            "bed_authoritative_source_role",
            "bed_authoritative_source_path",
            "bed_authoritative_support_mask_path",
            "bed_authoritative_bed_sample_method",
            "bed_authoritative_bed_snap_distance_m",
            "bed_canonical_system_id",
        )
        if c in bed.columns
    ]
    merged = wse.merge(bed[bed_cols], on="point_id", how="inner", validate="one_to_one")
    merged["observed_offset_m"] = pd.to_numeric(
        merged["wse_proxy_z_m"], errors="coerce"
    ) - pd.to_numeric(merged["authoritative_bed_z_m"], errors="coerce")
    merged["offset_source"] = "canonical_wse_minus_canonical_authoritative_bed"
    merged["offset_observed_m"] = merged["observed_offset_m"]
    wse_finite = np.isfinite(
        pd.to_numeric(merged["wse_proxy_z_m"], errors="coerce").to_numpy(dtype=float)
    )
    bed_finite = np.isfinite(
        pd.to_numeric(merged["authoritative_bed_z_m"], errors="coerce").to_numpy(
            dtype=float
        )
    )
    off = pd.to_numeric(merged["observed_offset_m"], errors="coerce").to_numpy(
        dtype=float
    )
    off_finite = np.isfinite(off)
    positive = off > 0.0
    resolvable_bed_separation = off >= float(MIN_OBSERVED_BED_SEPARATION_M)
    support_present = np.ones(len(merged), dtype=bool)
    if "bed_authoritative_support_present" in merged.columns:
        support_present = (
            pd.to_numeric(merged["bed_authoritative_support_present"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=float)
            > 0.0
        )
    qc_pass = (
        wse_finite
        & bed_finite
        & off_finite
        & positive
        & resolvable_bed_separation
        & support_present
    )
    reject_reason = np.full(len(merged), "", dtype=object)
    reject_reason[~wse_finite] = "nonfinite_wse_proxy"
    reject_reason[wse_finite & ~bed_finite] = "nonfinite_authoritative_bed"
    reject_reason[wse_finite & bed_finite & ~off_finite] = "nonfinite_observed_offset"
    reject_reason[wse_finite & bed_finite & off_finite & ~positive] = (
        "nonpositive_observed_offset_bed_at_or_above_wse"
    )
    below_floor = (
        wse_finite & bed_finite & off_finite & positive & ~resolvable_bed_separation
    )
    reject_reason[below_floor] = "observed_offset_below_model_resolution_floor"
    reject_reason[
        wse_finite
        & bed_finite
        & off_finite
        & positive
        & resolvable_bed_separation
        & ~support_present
    ] = "missing_authoritative_support_mask"
    merged["offset_qc_pass"] = qc_pass.astype(bool)
    merged["offset_reject_reason"] = reject_reason
    merged.loc[merged["offset_qc_pass"], "offset_reject_reason"] = ""
    merged["offset_low_depth_warning"] = below_floor.astype(bool)
    merged["offset_qc_class"] = np.where(
        qc_pass, "measured_observed_anchor", "rejected_observed_offset"
    )
    merged["offset_anchor_role"] = np.where(qc_pass, "strong_anchor", "rejected")
    merged["offset_anchor_weight"] = np.where(qc_pass, _STRONG_ANCHOR_WEIGHT, 0.0)
    merged["offset_support_class"] = np.where(
        qc_pass, "observed_offset_supported", "rejected_observed_offset"
    )
    merged["offset_confidence"] = np.where(qc_pass, "high", "rejected")
    merged["distance_to_nearest_observed_offset_m"] = np.where(
        merged["offset_qc_pass"], 0.0, np.nan
    )
    merged["upstream_observed_offset_distance_m"] = np.where(
        merged["offset_qc_pass"], 0.0, np.nan
    )
    merged["downstream_observed_offset_distance_m"] = np.where(
        merged["offset_qc_pass"], 0.0, np.nan
    )
    merged["offset_raw_m"] = merged["observed_offset_m"]
    merged["offset_used_m"] = np.where(
        merged["offset_qc_pass"], merged["observed_offset_m"], np.nan
    )
    if len(merged) == 0:
        warnings.append("observed_offset_no_shared_canonical_wse_and_bed_support")
    accepted = int(np.count_nonzero(qc_pass))
    if accepted == 0 and len(merged):
        warnings.append("observed_offset_all_candidates_rejected_by_qc")
    keep_cols = [
        c
        for c in (
            "point_id",
            "station_m",
            "wse_station_downstream_m",
            "component_id",
            "profile_group_id",
            "parent_profile_group_id",
            "source_levelpath_id",
            "levelpath_id",
            "reach_id",
            "edge_id",
            "wse_proxy_z_m",
            "authoritative_bed_z_m",
            "observed_offset_m",
            "offset_observed_m",
            "offset_raw_m",
            "offset_used_m",
            "offset_source",
            "offset_support_class",
            "offset_confidence",
            "offset_qc_pass",
            "offset_qc_class",
            "offset_anchor_role",
            "offset_anchor_weight",
            "bed_model_weight",
            "offset_reject_reason",
            "distance_to_nearest_observed_offset_m",
            "upstream_observed_offset_distance_m",
            "downstream_observed_offset_distance_m",
            "bed_authoritative_support_present",
            "bed_authoritative_source_role",
            "bed_authoritative_source_path",
            "bed_authoritative_support_mask_path",
            "bed_authoritative_bed_sample_method",
            "bed_authoritative_bed_snap_distance_m",
            "bed_canonical_system_id",
            "wse_direction_method",
            "wse_direction_confidence",
            "geometry",
        )
        if c in merged.columns
    ]
    out = gpd.GeoDataFrame(merged[keep_cols].copy(), geometry="geometry", crs=wse.crs)
    sort_cols = [
        c for c in ("component_id", "station_m", "point_id") if c in out.columns
    ]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return out, warnings


def _accepted_observed_offsets(candidates: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if "offset_qc_pass" not in candidates.columns:
        return candidates.copy()
    accepted = candidates.loc[candidates["offset_qc_pass"].astype(bool)].copy()
    if "offset_support_class" not in accepted.columns:
        accepted["offset_support_class"] = "observed_offset_supported"
    if "offset_confidence" not in accepted.columns:
        accepted["offset_confidence"] = "high"
    if "offset_anchor_weight" not in accepted.columns:
        accepted["offset_anchor_weight"] = _STRONG_ANCHOR_WEIGHT
    if "offset_qc_class" not in accepted.columns:
        accepted["offset_qc_class"] = "measured_observed_anchor"
    if "offset_anchor_role" not in accepted.columns:
        accepted["offset_anchor_role"] = "strong_anchor"
    return gpd.GeoDataFrame(accepted, geometry="geometry", crs=candidates.crs)


def run_observed_offset_stage(
    ctx: RiverWorkflowContext,
    wse: gpd.GeoDataFrame,
    authoritative_bed_points_path: Path,
) -> tuple[Path, dict[str, Any]]:
    wse = wse.copy()
    bed = gpd.read_file(authoritative_bed_points_path)
    candidates, warnings = _build_observed_offset_candidates(wse, bed)
    gdf = _accepted_observed_offsets(candidates)
    validation = validate_observed_offsets(gdf)
    if not validation.get("valid"):
        raise RuntimeError(
            f"river_workflow_observed_offset_invalid:{validation}:warnings={warnings}"
        )
    if ctx.paths.centerline_observed_offset_points.exists():
        ctx.paths.centerline_observed_offset_points.unlink()
    gdf.to_file(ctx.paths.centerline_observed_offset_points, driver="GPKG")
    validate_observed_offset_points_gpkg(ctx.paths.centerline_observed_offset_points)
    offsets = (
        pd.to_numeric(gdf["observed_offset_m"], errors="coerce").to_numpy(dtype=float)
        if "observed_offset_m" in gdf.columns
        else np.asarray([], dtype=float)
    )
    finite_offsets = offsets[np.isfinite(offsets)]
    rejected = candidates.loc[~candidates["offset_qc_pass"].astype(bool)].copy()
    rejection_reason_counts = {
        str(key): int(value)
        for key, value in rejected.get("offset_reject_reason", pd.Series(dtype=object))
        .astype(str)
        .value_counts()
        .to_dict()
        .items()
        if str(key)
    }
    return ctx.paths.centerline_observed_offset_points, {
        "candidate_count": int(len(candidates)),
        "retained_count": int(len(gdf)),
        "finite_count": int(validation.get("finite_observed_offset_count", 0)),
        "excluded_count": int(max(0, len(candidates) - len(gdf))),
        "rejection_reasons": rejection_reason_counts,
        "median_m": float(np.nanmedian(finite_offsets))
        if finite_offsets.size
        else None,
    }
