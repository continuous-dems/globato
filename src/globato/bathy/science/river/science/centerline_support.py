from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as rio_transform

from globato.bathy.science.shared.raster.nodata import sanitize_array

_CENTERLINE_REQUIRED_FIELDS = (
    "point_id",
    "edge_id",
    "station_m",
    "station_downstream_m",
    "distance_to_outlet_m",
    "network_direction_valid",
    "geometry",
)


def _normalize_point_ids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    if "point_id" not in out.columns:
        out["point_id"] = [f"cl_{i:07d}" for i in range(len(out))]
    else:
        values = out["point_id"].astype(str).str.strip()
        mask = values.eq("") | values.eq("None") | values.eq("nan")
        if mask.any():
            repl = values.copy()
            for pos, idx in enumerate(list(out.index[mask])):
                repl.loc[idx] = f"cl_{pos:07d}"
            values = repl
        out["point_id"] = values
    return out


def canonicalize_centerline_points(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None:
        return gpd.GeoDataFrame(
            columns=list(_CENTERLINE_REQUIRED_FIELDS), geometry="geometry"
        )
    out = gdf.copy()
    if getattr(out, "geometry", None) is None:
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=getattr(gdf, "crs", None))
    if "station_m" not in out.columns:
        raise ValueError("river_centerline_missing_canonical_station_m")
    out["station_m"] = pd.to_numeric(out["station_m"], errors="coerce")
    for column in (
        "station_downstream_m",
        "distance_to_outlet_m",
        "distance_to_downstream_junction_m",
        "distance_to_upstream_junction_m",
        "branch_order",
    ):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    if "network_direction_valid" in out.columns:
        out["network_direction_valid"] = (
            out["network_direction_valid"].fillna(False).astype(bool)
        )
    if "network_direction_trusted" in out.columns:
        out["network_direction_trusted"] = (
            out["network_direction_trusted"].fillna(False).astype(bool)
        )
    out = _normalize_point_ids(out)
    if "edge_id" not in out.columns:
        raise ValueError("river_centerline_missing_canonical_edge_id")
    edge_id = out["edge_id"].astype("string")
    invalid_edge = edge_id.isna() | edge_id.fillna("").str.strip().str.lower().isin(
        {"", "none", "nan", "null", "unknown"}
    )
    if bool(invalid_edge.any()):
        raise ValueError("river_centerline_invalid_canonical_edge_id")
    if "centerline_order" not in out.columns:
        out["centerline_order"] = range(len(out))
    if "stream_order" in out.columns:
        out["stream_order"] = pd.to_numeric(out["stream_order"], errors="coerce")
    if "mean_width_m" in out.columns:
        out["mean_width_m"] = pd.to_numeric(out["mean_width_m"], errors="coerce")
    order = pd.to_numeric(out["centerline_order"], errors="coerce")
    if order.isna().any():
        fallback = pd.Series(range(len(out)), index=out.index, dtype="float64")
        order = order.where(~order.isna(), fallback)
    out["centerline_order"] = order.astype(int)
    if "is_endpoint" not in out.columns:
        out["is_endpoint"] = False
    sort_cols = [
        c
        for c in (
            "profile_group_id",
            "levelpath_id",
            "edge_id",
            "station_m",
            "centerline_order",
        )
        if c in out.columns
    ]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=out.crs)


def validate_centerline_points(gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    missing = [f for f in _CENTERLINE_REQUIRED_FIELDS if f not in gdf.columns]
    record_count = int(len(gdf))
    geometry_valid = (
        bool(
            getattr(gdf, "geometry", None) is not None
            and gdf.geometry.notna().all()
            and gdf.is_valid.all()
        )
        if record_count > 0
        else True
    )
    station = (
        pd.to_numeric(gdf["station_m"], errors="coerce")
        if "station_m" in gdf.columns
        else pd.Series(dtype=float)
    )
    point_id_unique = (
        bool(gdf["point_id"].is_unique) if "point_id" in gdf.columns else False
    )
    downstream_station = (
        pd.to_numeric(gdf["station_downstream_m"], errors="coerce")
        if "station_downstream_m" in gdf.columns
        else pd.Series(dtype=float)
    )
    distance_to_outlet = (
        pd.to_numeric(gdf["distance_to_outlet_m"], errors="coerce")
        if "distance_to_outlet_m" in gdf.columns
        else pd.Series(dtype=float)
    )
    network_direction_valid = (
        bool(gdf["network_direction_valid"].fillna(False).astype(bool).all())
        if "network_direction_valid" in gdf.columns and record_count
        else False
    )
    station_monotonic_by_reach = True
    if record_count > 1 and "station_m" in gdf.columns:
        group_cols = [
            c
            for c in ("profile_group_id", "levelpath_id", "edge_id")
            if c in gdf.columns
        ]
        if group_cols:
            for _, grp in gdf.groupby(group_cols, dropna=False, sort=False):
                sta = pd.to_numeric(grp["station_m"], errors="coerce")
                if sta.isna().any() or not sta.is_monotonic_increasing:
                    station_monotonic_by_reach = False
                    break
        else:
            station_monotonic_by_reach = bool(
                (not station.isna().any()) and station.is_monotonic_increasing
            )
    return {
        "valid": (
            not missing
            and geometry_valid
            and point_id_unique
            and station_monotonic_by_reach
            and network_direction_valid
            and bool(np.isfinite(downstream_station.to_numpy(dtype=float)).all())
            and bool(np.isfinite(distance_to_outlet.to_numpy(dtype=float)).all())
        ),
        "record_count": record_count,
        "required_fields_present": not missing,
        "missing_required_fields": missing,
        "geometry_valid": geometry_valid,
        "point_id_unique": point_id_unique,
        "station_monotonic_by_reach": station_monotonic_by_reach,
        "finite_station_count": int(
            np.count_nonzero(np.isfinite(station.to_numpy(dtype=float)))
        )
        if "station_m" in gdf.columns
        else 0,
        "finite_station_downstream_count": int(
            np.count_nonzero(np.isfinite(downstream_station.to_numpy(dtype=float)))
        )
        if "station_downstream_m" in gdf.columns
        else 0,
        "finite_distance_to_outlet_count": int(
            np.count_nonzero(np.isfinite(distance_to_outlet.to_numpy(dtype=float)))
        )
        if "distance_to_outlet_m" in gdf.columns
        else 0,
        "network_direction_valid": network_direction_valid,
        "duplicate_point_ids": int(
            0 if "point_id" not in gdf.columns else gdf["point_id"].duplicated().sum()
        ),
    }


def sample_raster_to_points(
    gdf: gpd.GeoDataFrame,
    raster_path: Path,
    *,
    search_radius_cells: int = 2,
    band: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample one raster at centerline points with explicit fallback provenance.

    ``sample_method`` is ``exact_cell`` when the containing raster cell is
    finite and ``nearest_measured_cell`` when the bounded sparse-support
    search is used.  ``snap_distance_m`` is zero for exact-cell samples and
    the point-to-selected-cell-center distance for fallback samples.  River
    solve rasters are required elsewhere to use a projected metre CRS.
    """
    with rasterio.open(raster_path) as ds:
        if gdf.crs is None:
            raise RuntimeError("river_workflow_points_missing_crs")
        target_crs = ds.crs
        xs = gdf.geometry.x.to_numpy(dtype=float)
        ys = gdf.geometry.y.to_numpy(dtype=float)
        if target_crs is None:
            raise RuntimeError("river_workflow_raster_missing_crs")
        if str(gdf.crs) != str(target_crs):
            # Rasterio returns two lists when no z coordinates are supplied.
            tx, ty = cast(
                tuple[list[float], list[float]],
                rio_transform(gdf.crs, target_crs, xs.tolist(), ys.tolist()),
            )
            xs = np.asarray(tx, dtype=float)
            ys = np.asarray(ty, dtype=float)
            reprojected = True
        else:
            reprojected = False
        arr = sanitize_array(ds.read(band), ds.nodatavals[band - 1], dtype="float32")
        finite_xy = np.isfinite(xs) & np.isfinite(ys)
        rows = np.full((len(gdf),), np.nan, dtype=float)
        cols = np.full((len(gdf),), np.nan, dtype=float)
        if np.any(finite_xy):
            rr, cc = rasterio.transform.rowcol(
                ds.transform,
                cast(Sequence[float], xs[finite_xy]),
                cast(Sequence[float], ys[finite_xy]),
                op=np.floor,
            )
            rows[finite_xy] = np.asarray(rr, dtype=float)
            cols[finite_xy] = np.asarray(cc, dtype=float)
        in_extent = (
            finite_xy
            & np.isfinite(rows)
            & np.isfinite(cols)
            & (rows >= 0)
            & (rows < ds.height)
            & (cols >= 0)
            & (cols < ds.width)
        )
        vals = np.full((len(gdf),), np.nan, dtype=float)
        sample_method = np.full((len(gdf),), "", dtype=object)
        snap_distance_m = np.full((len(gdf),), np.nan, dtype=float)
        exact_finite_count = 0
        window_fallback_count = 0
        if np.any(in_extent):
            row_i = rows[in_extent].astype(int)
            col_i = cols[in_extent].astype(int)
            direct = arr[row_i, col_i].astype(float)
            vals[in_extent] = direct
            exact_good = np.isfinite(direct)
            in_extent_indexes = np.where(in_extent)[0]
            exact_indexes = in_extent_indexes[exact_good]
            sample_method[exact_indexes] = "exact_cell"
            snap_distance_m[exact_indexes] = 0.0
            exact_finite_count = int(np.count_nonzero(exact_good))
            fallback_locs = np.where(in_extent)[0][~exact_good]
            if fallback_locs.size > 0 and int(search_radius_cells) > 0:
                radius = int(search_radius_cells)
                for idx in fallback_locs.tolist():
                    r0 = int(rows[idx])
                    c0 = int(cols[idx])
                    rmin = max(0, r0 - radius)
                    rmax = min(ds.height, r0 + radius + 1)
                    cmin = max(0, c0 - radius)
                    cmax = min(ds.width, c0 + radius + 1)
                    window = arr[rmin:rmax, cmin:cmax]
                    good = np.isfinite(window)
                    if not np.any(good):
                        continue
                    rrw, ccw = np.where(good)
                    rr_abs = rrw + rmin
                    cc_abs = ccw + cmin
                    dist2 = (rr_abs - r0) ** 2 + (cc_abs - c0) ** 2
                    take = int(np.argmin(dist2))
                    selected_row = int(rr_abs[take])
                    selected_col = int(cc_abs[take])
                    vals[idx] = float(arr[selected_row, selected_col])
                    cell_x, cell_y = cast(
                        tuple[float, float],
                        ds.xy(selected_row, selected_col, offset="center"),
                    )
                    snap_distance_m[idx] = float(
                        np.hypot(
                            float(cell_x) - float(xs[idx]),
                            float(cell_y) - float(ys[idx]),
                        )
                    )
                    sample_method[idx] = "nearest_measured_cell"
                    window_fallback_count += 1
        vals[~np.isfinite(vals)] = np.nan
        diagnostics = {
            "sample_raster_path": str(raster_path),
            "sample_raster_finite_pixel_count": int(np.count_nonzero(np.isfinite(arr))),
            "sample_raster_crs": str(target_crs) if target_crs else None,
            "centerline_crs": str(gdf.crs) if gdf.crs else None,
            "centerline_reprojected_to_raster_crs": bool(reprojected),
            "stations_attempted": int(len(gdf)),
            "stations_in_raster_extent": int(np.count_nonzero(in_extent)),
            "stations_outside_raster_extent": int(
                len(gdf) - np.count_nonzero(in_extent)
            ),
            "sample_rows_min": float(np.nanmin(rows)) if rows.size else None,
            "sample_rows_max": float(np.nanmax(rows)) if rows.size else None,
            "sample_cols_min": float(np.nanmin(cols)) if cols.size else None,
            "sample_cols_max": float(np.nanmax(cols)) if cols.size else None,
            "exact_finite_count": int(exact_finite_count),
            "window_fallback_count": int(window_fallback_count),
            "search_radius_cells": int(search_radius_cells),
        }
        return vals, sample_method, snap_distance_m, diagnostics


def validate_centerline_authoritative_bed(gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    required_fields = ("point_id", "station_m", "authoritative_bed_z_m", "geometry")
    missing = [f for f in required_fields if f not in gdf.columns]
    recs = int(len(gdf))
    bed_vals = (
        pd.to_numeric(gdf["authoritative_bed_z_m"], errors="coerce").to_numpy(
            dtype=float
        )
        if "authoritative_bed_z_m" in gdf.columns
        else np.full((recs,), np.nan)
    )
    finite = int(np.count_nonzero(np.isfinite(bed_vals)))
    geometry_valid = (
        bool(
            getattr(gdf, "geometry", None) is not None
            and gdf.geometry.notna().all()
            and gdf.is_valid.all()
        )
        if recs > 0
        else True
    )
    station_monotonic_by_reach = True
    if recs > 1 and "station_m" in gdf.columns:
        group_cols = [
            c
            for c in ("profile_group_id", "levelpath_id", "edge_id")
            if c in gdf.columns
        ]
        if group_cols:
            for _, grp in gdf.groupby(group_cols, dropna=False, sort=False):
                sta = pd.to_numeric(grp["station_m"], errors="coerce")
                if sta.isna().any() or not sta.is_monotonic_increasing:
                    station_monotonic_by_reach = False
                    break
        else:
            sta = pd.to_numeric(gdf["station_m"], errors="coerce")
            station_monotonic_by_reach = bool(
                (not sta.isna().any()) and sta.is_monotonic_increasing
            )
    point_id_unique = (
        bool(gdf["point_id"].is_unique) if "point_id" in gdf.columns else False
    )
    return {
        "valid": not missing
        and geometry_valid
        and point_id_unique
        and station_monotonic_by_reach,
        "record_count": recs,
        "required_fields_present": not missing,
        "missing_required_fields": missing,
        "finite_authoritative_bed_count": finite,
        "geometry_valid": geometry_valid,
        "station_monotonic_by_reach": station_monotonic_by_reach,
        "point_id_unique": point_id_unique,
        "duplicate_point_ids": int(
            0 if "point_id" not in gdf.columns else gdf["point_id"].duplicated().sum()
        ),
    }


def validate_observed_offsets(gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    required_fields = ("point_id", "station_m", "observed_offset_m", "geometry")
    missing = [f for f in required_fields if f not in gdf.columns]
    recs = int(len(gdf))
    vals = (
        pd.to_numeric(gdf["observed_offset_m"], errors="coerce").to_numpy(dtype=float)
        if "observed_offset_m" in gdf.columns
        else np.full((recs,), np.nan)
    )
    finite = int(np.count_nonzero(np.isfinite(vals)))
    negative = int(np.count_nonzero(np.isfinite(vals) & (vals < 0.0)))
    geometry_valid = (
        bool(
            getattr(gdf, "geometry", None) is not None
            and gdf.geometry.notna().all()
            and gdf.is_valid.all()
        )
        if recs > 0
        else True
    )
    monotonic_by_reach = True
    if recs > 1 and "station_m" in gdf.columns:
        group_cols = [
            c
            for c in ("profile_group_id", "levelpath_id", "edge_id")
            if c in gdf.columns
        ]
        if group_cols:
            for _, grp in gdf.groupby(group_cols, dropna=False, sort=False):
                sta = pd.to_numeric(grp["station_m"], errors="coerce")
                if sta.isna().any() or not sta.is_monotonic_increasing:
                    monotonic_by_reach = False
                    break
        else:
            sta = pd.to_numeric(gdf["station_m"], errors="coerce")
            monotonic_by_reach = bool(
                (not sta.isna().any()) and sta.is_monotonic_increasing
            )
    point_id_unique = (
        bool(gdf["point_id"].is_unique) if "point_id" in gdf.columns else False
    )
    wse_vals = (
        pd.to_numeric(gdf["wse_proxy_z_m"], errors="coerce").to_numpy(dtype=float)
        if "wse_proxy_z_m" in gdf.columns
        else np.full((recs,), np.nan)
    )
    bed_vals = (
        pd.to_numeric(gdf["authoritative_bed_z_m"], errors="coerce").to_numpy(
            dtype=float
        )
        if "authoritative_bed_z_m" in gdf.columns
        else np.full((recs,), np.nan)
    )
    finite_wse = wse_vals[np.isfinite(wse_vals)]
    finite_bed = bed_vals[np.isfinite(bed_vals)]
    finite_off = vals[np.isfinite(vals)]
    wse_unique = int(np.unique(np.round(finite_wse, 6)).size) if finite_wse.size else 0
    bed_unique = int(np.unique(np.round(finite_bed, 6)).size) if finite_bed.size else 0
    offset_unique = (
        int(np.unique(np.round(finite_off, 6)).size) if finite_off.size else 0
    )
    dominant_wse_fraction = 0.0
    dominant_offset_fraction = 0.0
    if finite_wse.size:
        _, counts = np.unique(np.round(finite_wse, 6), return_counts=True)
        dominant_wse_fraction = float(np.max(counts) / max(finite_wse.size, 1))
    if finite_off.size:
        _, counts = np.unique(np.round(finite_off, 6), return_counts=True)
        dominant_offset_fraction = float(np.max(counts) / max(finite_off.size, 1))
    return {
        "valid": not missing
        and geometry_valid
        and monotonic_by_reach
        and point_id_unique,
        "record_count": recs,
        "required_fields_present": not missing,
        "missing_required_fields": missing,
        "finite_observed_offset_count": finite,
        "negative_observed_offset_count": negative,
        "geometry_valid": geometry_valid,
        "station_monotonic_by_reach": monotonic_by_reach,
        "point_id_unique": point_id_unique,
        "duplicate_point_ids": int(
            0 if "point_id" not in gdf.columns else gdf["point_id"].duplicated().sum()
        ),
        "wse_unique_value_count": wse_unique,
        "authoritative_bed_unique_value_count": bed_unique,
        "observed_offset_unique_value_count": offset_unique,
        "dominant_wse_value_fraction": dominant_wse_fraction,
        "dominant_observed_offset_value_fraction": dominant_offset_fraction,
        "wse_dynamic_range_m": float(np.nanmax(finite_wse) - np.nanmin(finite_wse))
        if finite_wse.size
        else float("nan"),
        "observed_offset_dynamic_range_m": float(
            np.nanmax(finite_off) - np.nanmin(finite_off)
        )
        if finite_off.size
        else float("nan"),
        "wse_constant_like": bool(
            finite_wse.size
            and (
                wse_unique <= max(3, int(0.01 * finite_wse.size))
                or dominant_wse_fraction >= 0.5
            )
        ),
        "observed_offset_constant_like": bool(
            finite_off.size
            and (
                offset_unique <= max(3, int(0.01 * finite_off.size))
                or dominant_offset_fraction >= 0.5
            )
        ),
    }
