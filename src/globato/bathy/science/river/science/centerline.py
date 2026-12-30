"""Canonical river centerline construction and publication."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import transform as shp_transform

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    validate_centerline_points_gpkg,
    validate_centerline_points_overlap_template,
)
from globato.bathy.science.river.science.centerline_support import (
    canonicalize_centerline_points,
    validate_centerline_points,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.topology import canonical_edge_id_value
from globato.bathy.science.river.science.stage_results import (
    AuthoritativeStageResult,
    GridStageResult,
    SolveDomainStageResult,
)
from globato.bathy.science.shared.coastal_domain import read_aligned_mask


def _sample_distances(length_m: float, spacing_m: float) -> list[float]:
    length_m = float(length_m)
    step = max(float(spacing_m), 1.0)
    if not np.isfinite(length_m) or length_m <= 0.0:
        return []
    dists = list(np.arange(0.0, length_m, step, dtype=float))
    if not dists:
        dists = [0.0]
    if (length_m - dists[-1]) > 0.35 * step:
        dists.append(length_m)
    elif not math.isclose(float(dists[-1]), length_m, rel_tol=0.0, abs_tol=1.0e-6):
        dists.append(length_m)
    return [float(d) for d in dists]


def _iter_line_parts(geom):
    if geom is None or getattr(geom, "is_empty", True):
        return []
    if getattr(geom, "geom_type", "") == "LineString":
        return [geom]
    if getattr(geom, "geom_type", "") == "MultiLineString":
        return [
            part
            for part in geom.geoms
            if part is not None
            and not part.is_empty
            and float(part.length or 0.0) > 0.0
        ]
    return []


def _field_bounds_for_row(
    row,
    *,
    candidates: tuple[tuple[str, str], ...],
    line_len_m: float,
) -> tuple[float | None, float | None]:
    if not np.isfinite(line_len_m) or line_len_m <= 0.0:
        return None, None
    for first, second in candidates:
        if first not in row.index or second not in row.index:
            continue
        left = pd.to_numeric(row.get(first), errors="coerce")
        right = pd.to_numeric(row.get(second), errors="coerce")
        if np.isfinite(left) and np.isfinite(right):
            return float(left), float(right)
    return None, None


def _copy_relevant_fields(row) -> dict[str, Any]:
    required = ("component_id", "edge_id", "levelpath_id", "reach_id")
    missing = [column for column in required if column not in row.index]
    if missing:
        raise ValueError(
            f"river_centerline_noncanonical_flow_fields:{','.join(missing)}"
        )
    out: dict[str, Any] = {
        "component_id": str(row["component_id"]),
        "levelpath_id": row["levelpath_id"],
        "reach_id": row["reach_id"],
        "edge_id": canonical_edge_id_value(row),
    }
    if "stream_order" in row.index:
        out["stream_order"] = row.get("stream_order")
    for col in (
        "mean_width_m",
        "width_m",
        "from_node",
        "to_node",
        "upstream_node_id",
        "downstream_node_id",
        "network_direction_method",
        "network_direction_valid",
        "source_direction_consistent",
        "network_direction_trusted",
        "parent_edge_id",
        "parent_levelpath_id",
        "source_levelpath_id",
        "profile_group_id",
        "parent_profile_group_id",
        "branch_order",
        "downstream_junction_id",
        "upstream_junction_id",
        "downstream_junction_offset_m",
        "upstream_junction_offset_m",
        "network_component_id",
        "component_id_source",
    ):
        if col in row.index and col not in out:
            out[col] = row.get(col)
    return out


def _select_active_numerical_flows(
    flows: gpd.GeoDataFrame,
    *,
    grid_bounds: tuple[float, float, float, float],
    contact_tolerance_m: float,
) -> gpd.GeoDataFrame:
    """Select complete canonical reaches that can affect the active raster solve."""

    canonical = _validated_canonical_flows(flows)
    tolerance = max(0.0, float(contact_tolerance_m))
    footprint: Polygon | MultiPolygon = box(*grid_bounds)
    if tolerance > 0.0:
        footprint = footprint.buffer(tolerance, cap_style="square", join_style="mitre")
    active = canonical.loc[canonical.geometry.intersects(footprint)].copy()
    if active.empty:
        raise RuntimeError(
            "river_structured_centerline_no_flows_in_active_raster_solve"
        )
    return active


def _mask_points_to_grid_bounds(
    points_gdf,
    grid_bounds: tuple[float, float, float, float] | None,
):
    if points_gdf is None or getattr(points_gdf, "empty", True) or grid_bounds is None:
        return points_gdf
    west, south, east, north = [float(value) for value in grid_bounds]
    xs = points_gdf.geometry.x.to_numpy(dtype=float)
    ys = points_gdf.geometry.y.to_numpy(dtype=float)
    keep = (xs >= west) & (xs < east) & (ys > south) & (ys <= north)
    return points_gdf.loc[keep].copy()


def _sample_raster_values(raster_path: str | Path, points_gdf, field: str = "z_m"):
    import rasterio

    out_vals = np.full((len(points_gdf),), np.nan, dtype=np.float32)
    if points_gdf is None or getattr(points_gdf, "empty", True):
        points_gdf[field] = out_vals
        return points_gdf
    with rasterio.open(raster_path) as ds:
        pts_src = points_gdf
        if (
            getattr(points_gdf, "crs", None) is not None
            and ds.crs is not None
            and str(points_gdf.crs) != str(ds.crs)
        ):
            pts_src = points_gdf.to_crs(ds.crs)
        xy = list(
            zip(
                pts_src.geometry.x.to_numpy(dtype=float),
                pts_src.geometry.y.to_numpy(dtype=float),
            )
        )
        vals = []
        for sample in ds.sample(xy):
            val = float(sample[0]) if np.size(sample) else np.nan
            if ds.nodata is not None and np.isfinite(val) and val == float(ds.nodata):
                val = np.nan
            vals.append(val)
        out_vals = np.asarray(vals, dtype=np.float32)
    points_gdf[field] = out_vals
    return points_gdf


def _mask_points_to_allowed(points_gdf, allowed_mask: Optional[np.ndarray], transform):
    if (
        points_gdf is None
        or getattr(points_gdf, "empty", True)
        or allowed_mask is None
        or transform is None
    ):
        return points_gdf
    import rasterio.transform

    mask_bool = np.asarray(allowed_mask, dtype=bool)
    xs = points_gdf.geometry.x.to_numpy(dtype=float)
    ys = points_gdf.geometry.y.to_numpy(dtype=float)
    raster_rows, raster_cols = rasterio.transform.rowcol(transform, xs, ys)
    rows = np.asarray(raster_rows, dtype=int)
    cols = np.asarray(raster_cols, dtype=int)
    keep = (
        (rows >= 0)
        & (rows < mask_bool.shape[0])
        & (cols >= 0)
        & (cols < mask_bool.shape[1])
    )
    keep[keep] &= mask_bool[rows[keep], cols[keep]]
    return points_gdf.loc[keep].copy()


def _collapse_duplicate_centerline_component_station_rows(points_gdf, logger=None):
    if points_gdf is None or getattr(points_gdf, "empty", True):
        return points_gdf, 0
    pts = points_gdf.copy()
    pts["component_id"] = pts.get("component_id", "main")
    pts["component_id"] = pts["component_id"].fillna("main").astype(str)
    pts["station_m"] = pd.to_numeric(pts.get("station_m"), errors="coerce")
    pts = pts.loc[np.isfinite(pts["station_m"])].copy()
    if pts.empty:
        return pts, 0
    pts["_station_key"] = np.round(pts["station_m"].to_numpy(dtype=float), 6)
    profile_column = (
        "profile_group_id"
        if "profile_group_id" in pts.columns
        else "levelpath_id"
        if "levelpath_id" in pts.columns
        else None
    )
    identity_columns = ["component_id"] + ([profile_column] if profile_column else [])
    duplicate_rows = int(
        pts.duplicated(subset=[*identity_columns, "_station_key"], keep=False).sum()
    )
    if duplicate_rows == 0:
        return pts.drop(columns=["_station_key"], errors="ignore"), 0
    geom_name = pts.geometry.name
    rows = []
    for _, grp in pts.groupby(
        [*identity_columns, "_station_key"], sort=False, dropna=False
    ):
        chosen = (
            grp.sort_values(
                ["_line_length_m", "_sample_proj_m"],
                ascending=[False, True],
                kind="mergesort",
            ).iloc[0]
            if {"_line_length_m", "_sample_proj_m"}.issubset(grp.columns)
            else grp.iloc[0]
        )
        rows.append(chosen.drop(labels=["_station_key"], errors="ignore"))
    out = gpd.GeoDataFrame(rows, geometry=geom_name, crs=points_gdf.crs).reset_index(
        drop=True
    )
    removed = int(len(pts) - len(out))
    if removed > 0 and logger is not None:
        logger.warning(
            "[RIVER][CENTERLINE] Collapsed duplicate component/station rows: removed=%d involved=%d",
            removed,
            duplicate_rows,
        )
    return out, removed


def _validated_canonical_flows(flows_gdf):
    if flows_gdf is None or getattr(flows_gdf, "empty", True):
        raise RuntimeError("river_structured_centerline_empty_flows")
    flows = flows_gdf.copy()
    flows = flows[flows.geometry.notnull() & ~flows.geometry.is_empty].copy()
    if flows.empty:
        raise RuntimeError("river_structured_centerline_no_valid_flow_geometry")
    if getattr(flows, "crs", None) is None:
        raise RuntimeError("river_structured_centerline_flows_missing_crs")
    missing = sorted(
        {"component_id", "edge_id", "levelpath_id", "reach_id"}.difference(
            flows.columns
        )
    )
    if missing:
        raise ValueError(
            f"river_centerline_noncanonical_flow_fields:{','.join(missing)}"
        )
    return flows


def _ordered_profile_groups(flows):
    profile_column = (
        "profile_group_id" if "profile_group_id" in flows.columns else "levelpath_id"
    )
    group_keys = (
        flows["component_id"].fillna("unknown").astype(str)
        + "|"
        + flows[profile_column].fillna("unknown").astype(str)
    )
    for _, indexes in group_keys.groupby(group_keys, sort=True).groups.items():
        profile_flows = flows.loc[list(indexes)].copy()
        station_column = (
            "s_m_from"
            if "s_m_from" in profile_flows.columns
            else "s_m_min"
            if "s_m_min" in profile_flows.columns
            else None
        )
        profile_flows["_sort_station"] = (
            pd.to_numeric(profile_flows[station_column], errors="coerce")
            if station_column
            else np.nan
        )
        profile_flows["_sort_key"] = [str(index) for index in profile_flows.index]
        yield profile_flows.sort_values(
            ["_sort_station", "_sort_key"], na_position="last", kind="mergesort"
        )


def _stationize_profile_group(
    profile_flows,
    *,
    spacing_m: float,
    role: str,
    centerline_order: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    cumulative_m = 0.0
    seen_station_keys: set[float] = set()
    station_candidates = (
        ("s_m_from", "s_m_to"),
        ("s_m_min", "s_m_max"),
        ("from_measure", "to_measure"),
        ("measure_from", "measure_to"),
    )
    outlet_candidates = (
        ("distance_to_outlet_from_m", "distance_to_outlet_to_m"),
        ("s_m_from", "s_m_to"),
    )

    for flow_index, rec in profile_flows.iterrows():
        parts = _iter_line_parts(rec.geometry)
        total_length_m = float(sum(float(part.length or 0.0) for part in parts))
        if total_length_m <= 0.0:
            continue
        station_bounds = _field_bounds_for_row(
            rec, candidates=station_candidates, line_len_m=total_length_m
        )
        downstream_bounds = _field_bounds_for_row(
            rec,
            candidates=(("station_downstream_from_m", "station_downstream_to_m"),),
            line_len_m=total_length_m,
        )
        outlet_bounds = _field_bounds_for_row(
            rec, candidates=outlet_candidates, line_len_m=total_length_m
        )
        outlet_start, outlet_end = outlet_bounds
        edge_downstream_m = (
            min(outlet_start, outlet_end)
            if outlet_start is not None and outlet_end is not None
            else float("nan")
        )
        edge_upstream_m = (
            max(outlet_start, outlet_end)
            if outlet_start is not None and outlet_end is not None
            else float("nan")
        )
        downstream_offset = pd.to_numeric(
            rec.get("downstream_junction_offset_m"), errors="coerce"
        )
        upstream_offset = pd.to_numeric(
            rec.get("upstream_junction_offset_m"), errors="coerce"
        )
        base_fields = _copy_relevant_fields(rec)
        part_offset_m = 0.0

        for part_index, line in enumerate(parts):
            part_length_m = float(line.length or 0.0)
            for local_distance_m in _sample_distances(part_length_m, spacing_m):
                row_distance_m = part_offset_m + local_distance_m
                fraction = row_distance_m / total_length_m
                s0, s1 = station_bounds
                station_m = (
                    float(s0 + (s1 - s0) * fraction)
                    if s0 is not None and s1 is not None
                    else float(cumulative_m + row_distance_m)
                )
                station_key = round(station_m, 6)
                if station_key in seen_station_keys:
                    continue
                seen_station_keys.add(station_key)
                downstream_s0, downstream_s1 = downstream_bounds
                outlet_s0, outlet_s1 = outlet_bounds
                station_downstream_m = (
                    float(downstream_s0 + (downstream_s1 - downstream_s0) * fraction)
                    if downstream_s0 is not None and downstream_s1 is not None
                    else float("nan")
                )
                distance_to_outlet_m = (
                    float(outlet_s0 + (outlet_s1 - outlet_s0) * fraction)
                    if outlet_s0 is not None and outlet_s1 is not None
                    else station_m
                )
                distance_to_downstream_junction_m = (
                    float(distance_to_outlet_m - edge_downstream_m + downstream_offset)
                    if np.isfinite(distance_to_outlet_m)
                    and np.isfinite(edge_downstream_m)
                    and np.isfinite(downstream_offset)
                    else float("nan")
                )
                distance_to_upstream_junction_m = (
                    float(edge_upstream_m - distance_to_outlet_m + upstream_offset)
                    if np.isfinite(distance_to_outlet_m)
                    and np.isfinite(edge_upstream_m)
                    and np.isfinite(upstream_offset)
                    else float("nan")
                )
                row = dict(base_fields)
                row.update(
                    {
                        "station_m": station_m,
                        "station_downstream_m": station_downstream_m,
                        "distance_to_outlet_m": distance_to_outlet_m,
                        "distance_to_downstream_junction_m": distance_to_downstream_junction_m,
                        "distance_to_upstream_junction_m": distance_to_upstream_junction_m,
                        "centerline_order": centerline_order,
                        "artifact_role": str(role),
                        "flow_idx": int(flow_index)
                        if isinstance(flow_index, (int, np.integer))
                        else str(flow_index),
                        "part_idx": part_index,
                        "_sample_proj_m": row_distance_m,
                        "_line_length_m": total_length_m,
                        "geometry": line.interpolate(local_distance_m),
                    }
                )
                rows.append(row)
                centerline_order += 1
            part_offset_m += part_length_m
        if station_bounds == (None, None):
            cumulative_m += total_length_m
    return rows, centerline_order


def _apply_centerline_grid_support(
    points_gdf,
    *,
    allowed_mask: Optional[np.ndarray],
    transform,
    raster_path: str | Path | None,
    grid_bounds: tuple[float, float, float, float] | None,
    logger,
):
    out = _mask_points_to_grid_bounds(points_gdf, grid_bounds)
    out = _mask_points_to_allowed(out, allowed_mask, transform)
    out, _ = _collapse_duplicate_centerline_component_station_rows(out, logger=logger)
    if out is None or getattr(out, "empty", True):
        raise RuntimeError("river_structured_centerline_no_points_after_masking")
    profile_column = (
        "profile_group_id"
        if "profile_group_id" in out.columns
        else "levelpath_id"
        if "levelpath_id" in out.columns
        else None
    )
    sort_columns = (
        ["component_id"]
        + ([profile_column] if profile_column else [])
        + ["station_m", "centerline_order"]
    )
    out = out.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    out["point_id"] = [f"cl_{index:07d}" for index in range(len(out))]
    out["centerline_order"] = np.arange(len(out), dtype=int)
    if raster_path is not None and Path(raster_path).exists():
        out = _sample_raster_values(raster_path, out, field="z_m")
    return out


def build_centerline_points(
    flows_gdf,
    *,
    spacing_m: float = 30.0,
    raster_path: str | Path | None = None,
    role: str = "centerline_control",
    allowed_mask: Optional[np.ndarray] = None,
    transform=None,
    grid_bounds: tuple[float, float, float, float] | None = None,
    logger=None,
):
    """Stationize canonical flowlines into deterministic centerline points."""
    flows = _validated_canonical_flows(flows_gdf)
    rows: list[dict[str, Any]] = []
    centerline_order = 0
    for profile_flows in _ordered_profile_groups(flows):
        profile_rows, centerline_order = _stationize_profile_group(
            profile_flows,
            spacing_m=spacing_m,
            role=role,
            centerline_order=centerline_order,
        )
        rows.extend(profile_rows)
    if not rows:
        raise RuntimeError("river_structured_centerline_no_points_built")
    out = _apply_centerline_grid_support(
        gpd.GeoDataFrame(rows, geometry="geometry", crs=flows.crs),
        allowed_mask=allowed_mask,
        transform=transform,
        raster_path=raster_path,
        grid_bounds=grid_bounds,
        logger=logger,
    )
    if logger is not None:
        logger.info(
            "[RIVER][CENTERLINE] Built centerline points: flows=%d points=%d components=%d spacing_m=%.3f",
            len(flows),
            len(out),
            out["component_id"].nunique(),
            float(spacing_m),
        )
    return out


def _read_required_layer(gpkg_path: Path, layer_name: str) -> gpd.GeoDataFrame:
    layers = gpd.list_layers(gpkg_path)
    names = set(layers["name"].tolist())
    if layer_name not in names:
        raise RuntimeError(f"river_workflow_missing_required_layer:{layer_name}")
    gdf = gpd.read_file(gpkg_path, layer=layer_name)
    if gdf is None or gdf.empty:
        raise RuntimeError(f"river_workflow_empty_required_layer:{layer_name}")
    return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()


def _normalize_to_crs(gdf: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
    out = gdf.copy()
    if out.crs is None:
        raise RuntimeError("river_centerline_input_crs_missing")
    if not target_crs:
        raise RuntimeError("river_centerline_target_crs_missing")
    if str(out.crs) == str(target_crs):
        return out
    try:
        src_crs = str(out.crs)
        tx = Transformer.from_crs(src_crs, str(target_crs), always_xy=True)
        out = out.set_geometry(
            out.geometry.apply(
                lambda geom: (
                    shp_transform(tx.transform, geom)
                    if geom is not None and not geom.is_empty
                    else geom
                )
            )
        )
        out = out.set_crs(str(target_crs), allow_override=True)
    except Exception as exc:
        raise RuntimeError("river_centerline_crs_transform_failed") from exc
    return out


def run_centerline_stage(
    ctx: RiverWorkflowContext,
    solve_result: SolveDomainStageResult,
    authoritative_result: AuthoritativeStageResult,
    grid_result: GridStageResult,
    *,
    spacing_m: float = 30.0,
) -> Path:
    """Build centerline points from canonical reaches affecting the active solve grid."""

    centerline_source_path = Path(solve_result.canonical_network_path)
    centerline_source_layer = RIVER_CANONICAL_FLOW_LAYER
    canonical_flows = _normalize_to_crs(
        _read_required_layer(centerline_source_path, centerline_source_layer),
        ctx.projected_crs,
    )
    import rasterio

    with rasterio.open(grid_result.solve_grid_template_path) as grid_ds:
        grid_bounds = (
            float(grid_ds.bounds.left),
            float(grid_ds.bounds.bottom),
            float(grid_ds.bounds.right),
            float(grid_ds.bounds.top),
        )
        grid_resolution_m = float(
            max(abs(float(grid_ds.transform.a)), abs(float(grid_ds.transform.e)))
        )
        guidance_path = ctx.cfg.river_guidance_mask
        if guidance_path is None or not Path(guidance_path).is_file():
            raise RuntimeError(
                "river_workflow_centerline_missing_prepared_guidance_domain"
            )
        guidance_mask = (
            read_aligned_mask(guidance_path, grid_ds, fill_value=0, dtype="uint8") > 0
        )
        transition_path = ctx.cfg.estuary_transition_mask
        transition_mask = (
            read_aligned_mask(transition_path, grid_ds, fill_value=0, dtype="uint8") > 0
            if transition_path is not None and Path(transition_path).is_file()
            else np.zeros((grid_ds.height, grid_ds.width), dtype=bool)
        )
        # River science may retain the short river-side transition solely to
        # condition the downstream profile. True estuary cells remain excluded.
        science_centerline_mask = guidance_mask | transition_mask
        grid_transform = grid_ds.transform
    contact_tolerance_m = max(float(spacing_m), grid_resolution_m * 1.5)
    flows = _select_active_numerical_flows(
        canonical_flows,
        grid_bounds=grid_bounds,
        contact_tolerance_m=contact_tolerance_m,
    )
    # Do not make a second reach-level estuary decision here. Complete active
    # canonical reaches are stationized, and the prepared river/transition mask
    # is the single exact owner of which numerical stations survive. This keeps
    # a head-crossing edge even when the allowed portion misses its midpoint.
    logging.getLogger(ctx.logger_name).info(
        "[RIVER][CENTERLINE] Active numerical network before exact station mask: "
        "canonical_reaches=%d active_reaches=%d canonical_length_m=%.3f "
        "active_length_m=%.3f grid_contact_tolerance_m=%.3f",
        len(canonical_flows),
        len(flows),
        float(canonical_flows.length.sum()),
        float(flows.length.sum()),
        contact_tolerance_m,
    )
    logging.getLogger(ctx.logger_name).info(
        "[RIVER][CENTERLINE] Prepared river/transition science domain: river_pixels=%d "
        "transition_pixels=%d allowed_pixels=%d",
        int(np.count_nonzero(guidance_mask)),
        int(np.count_nonzero(transition_mask)),
        int(np.count_nonzero(science_centerline_mask)),
    )
    canonical_measured = Path(ctx.authoritative_measured_only_path)
    if not canonical_measured.exists():
        raise RuntimeError("river_workflow_centerline_missing_canonical_measured_only")
    if (
        Path(authoritative_result.solve_authoritative_base_measured_only_path).resolve()
        != canonical_measured.resolve()
    ):
        raise RuntimeError(
            f"river_workflow_centerline_noncanonical_measured_source:{authoritative_result.solve_authoritative_base_measured_only_path}:{canonical_measured}"
        )
    centerline = build_centerline_points(
        flows,
        spacing_m=float(spacing_m),
        raster_path=canonical_measured,
        allowed_mask=science_centerline_mask,
        transform=grid_transform,
        grid_bounds=grid_bounds,
        logger=None,
    )
    if centerline is None or getattr(centerline, "empty", True):
        raise RuntimeError("river_workflow_centerline_no_points")
    centerline = canonicalize_centerline_points(centerline)
    validation = validate_centerline_points(centerline)
    if not validation.get("valid"):
        raise RuntimeError(f"river_workflow_centerline_invalid:{validation}")
    # Preserve the complete canonical source identity while recording that
    # numerical stationization is bounded by the active raster solve.
    centerline["centerline_source_path"] = str(centerline_source_path)
    centerline["centerline_source_layer"] = centerline_source_layer

    ctx.paths.centerline_points.parent.mkdir(parents=True, exist_ok=True)
    if ctx.paths.centerline_points.exists():
        ctx.paths.centerline_points.unlink()
    centerline.to_file(ctx.paths.centerline_points, driver="GPKG")
    validate_centerline_points_gpkg(ctx.paths.centerline_points)
    validate_centerline_points_overlap_template(
        path=ctx.paths.centerline_points,
        template_path=grid_result.export_grid_template_path,
        min_points=1,
    )

    return ctx.paths.centerline_points
