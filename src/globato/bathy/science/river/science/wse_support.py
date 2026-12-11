"""Measured support preparation for the river WSE stage.

This module owns canonical channel-normal bank sampling and centerline support
preparation. It does not fit longitudinal profiles or apply network continuity.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
import rasterio
from rasterio.windows import Window

from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.wse_bank_support import (
    sample_channel_normal_bank_support,
)


@dataclass(frozen=True)
class WSESupportPreparation:
    centerline: gpd.GeoDataFrame
    frame: gpd.GeoDataFrame
    canonical_measured: Path
    centerline_support_reference: np.ndarray
    support_source_meta: dict[str, Any]


_WSE_OUTER_RADIUS_M = 80.0
_WSE_QUANTILE = 0.25


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _point_xy_in_raster_crs(gdf: gpd.GeoDataFrame, raster_crs) -> np.ndarray:
    """Return point coordinates transformed into the raster CRS for sampling."""
    if gdf.crs is None or raster_crs is None:
        raise RuntimeError("river_wse_sampling_crs_missing")
    xs = gdf.geometry.x.to_numpy(dtype=float)
    ys = gdf.geometry.y.to_numpy(dtype=float)
    try:
        src = CRS.from_user_input(gdf.crs)
        dst = CRS.from_user_input(raster_crs)
        if src != dst:
            transformer = Transformer.from_crs(src, dst, always_xy=True)
            xs, ys = transformer.transform(xs, ys)
    except (ProjError, ValueError, TypeError) as exc:
        raise RuntimeError("river_wse_sampling_crs_transform_failed") from exc
    return np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])


def _sample_centerline_raster_values(
    centerline: gpd.GeoDataFrame,
    raster_path: Path,
    *,
    positions: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample exact measured values with one raster read per touched block."""

    values = np.full(len(centerline), np.nan, dtype=float)
    sample_positions = (
        np.arange(len(centerline), dtype=np.int64)
        if positions is None
        else np.asarray(positions, dtype=np.int64)
    )
    meta: dict[str, Any] = {
        "support_source": "canonical_measured_support_centerline_reference",
        "raster_path": str(raster_path),
        "sampled_point_count": int(sample_positions.size),
        "finite_count": 0,
        "record_count": int(len(centerline)),
        "raster_block_read_count": 0,
    }
    path = Path(raster_path)
    if not path.is_file():
        raise RuntimeError(f"river_wse_required_measured_raster_missing:{path}")
    if sample_positions.size == 0:
        meta["status"] = "ok"
        return values, meta

    try:
        with rasterio.open(path) as ds:
            subset = centerline.iloc[sample_positions]
            xy = _point_xy_in_raster_crs(subset, ds.crs)
            inverse = ~ds.transform
            cols_float = inverse.a * xy[:, 0] + inverse.b * xy[:, 1] + inverse.c
            rows_float = inverse.d * xy[:, 0] + inverse.e * xy[:, 1] + inverse.f
            rows = np.floor(rows_float).astype(np.int64)
            cols = np.floor(cols_float).astype(np.int64)
            inside = (
                np.isfinite(xy).all(axis=1)
                & (rows >= 0)
                & (rows < int(ds.height))
                & (cols >= 0)
                & (cols < int(ds.width))
            )
            if not np.any(inside):
                meta["status"] = "ok"
                return values, meta

            local_positions = np.flatnonzero(inside)
            valid_rows = rows[inside]
            valid_cols = cols[inside]
            if ds.block_shapes:
                block_height, block_width = ds.block_shapes[0]
            else:
                block_height = block_width = 512
            block_columns = max(1, int(np.ceil(ds.width / float(block_width))))
            block_keys = (valid_rows // int(block_height)) * block_columns + (
                valid_cols // int(block_width)
            )
            order = np.argsort(block_keys, kind="stable")
            ordered_keys = block_keys[order]
            split_at = np.flatnonzero(np.diff(ordered_keys)) + 1
            groups = np.split(order, split_at)

            for group in groups:
                first = int(group[0])
                block_row = int(valid_rows[first] // int(block_height))
                block_col = int(valid_cols[first] // int(block_width))
                row0 = block_row * int(block_height)
                col0 = block_col * int(block_width)
                window = Window(
                    col_off=col0,
                    row_off=row0,
                    width=min(int(block_width), int(ds.width) - col0),
                    height=min(int(block_height), int(ds.height) - row0),
                )
                masked = cast(np.ma.MaskedArray, ds.read(1, window=window, masked=True))
                data = masked.filled(np.nan)
                rr = valid_rows[group] - row0
                cc = valid_cols[group] - col0
                sampled = np.asarray(data[rr, cc], dtype=float)
                sampled[~np.isfinite(sampled)] = np.nan
                output_positions = sample_positions[local_positions[group]]
                values[output_positions] = sampled

            meta["raster_block_read_count"] = int(len(groups))
            meta["finite_count"] = int(np.count_nonzero(np.isfinite(values)))
            meta["status"] = "ok"
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        raise RuntimeError(f"river_wse_measured_raster_sampling_failed:{path}") from exc
    return values, meta


def _internal_areal_routing_path_ids(
    centerline: gpd.GeoDataFrame,
    associated_flows: gpd.GeoDataFrame,
    channel_width_m: np.ndarray,
) -> tuple[set[str], dict[str, Any]]:
    """Identify short internal NHD routing paths that cannot define a 2-D axis.

    NHD Artificial Paths can cross an areal waterbody laterally simply to carry
    network topology.  Treating those lines as independent bathymetric branches
    creates triangular junction wedges.  Only child NHD Artificial Paths are
    screened: they must extend at least one median local channel width to establish
    an independent longitudinal axis.  Root paths and non-Artificial-Path reaches
    are never rejected by this screen.
    """

    required = {"source_levelpath_id"}
    if not required.issubset(centerline.columns) or not required.issubset(
        associated_flows.columns
    ):
        return set(), {"status": "unavailable_missing_source_levelpath_id"}

    flow_work = associated_flows.copy()
    flow_work["_source_path"] = flow_work["source_levelpath_id"].astype(str)
    flow_work["_length_m"] = flow_work.geometry.length.astype(float)
    ftype = (
        pd.to_numeric(flow_work["ftype"], errors="coerce")
        if "ftype" in flow_work.columns
        else pd.Series(np.nan, index=flow_work.index)
    )
    fcode = (
        pd.to_numeric(flow_work["fcode"], errors="coerce")
        if "fcode" in flow_work.columns
        else pd.Series(np.nan, index=flow_work.index)
    )
    flow_work["_is_artificial_path"] = (ftype == 558) | (fcode == 55800)
    path_length = flow_work.groupby("_source_path", sort=False)["_length_m"].sum()
    artificial_path = flow_work.groupby("_source_path", sort=False)[
        "_is_artificial_path"
    ].all()

    point_paths = centerline["source_levelpath_id"].astype(str)
    widths = pd.Series(np.asarray(channel_width_m, dtype=float), index=centerline.index)
    unsupported: set[str] = set()
    evaluated = 0
    for source_path, indexes in point_paths.groupby(
        point_paths, sort=False
    ).groups.items():
        positions = list(indexes)
        finite_width = widths.loc[positions].to_numpy(dtype=float)
        finite_width = finite_width[np.isfinite(finite_width) & (finite_width > 0.0)]
        if finite_width.size < 2:
            continue
        length_m = float(path_length.get(str(source_path), np.nan))
        if not np.isfinite(length_m) or length_m <= 0.0:
            continue
        parent_values = (
            centerline.loc[positions, "parent_levelpath_id"].dropna().astype(str)
            if "parent_levelpath_id" in centerline.columns
            else pd.Series(dtype=str)
        )
        has_downstream_parent = bool(
            parent_values.size
            and np.any(parent_values.to_numpy(dtype=object) != str(source_path))
        )
        if not has_downstream_parent:
            continue
        if not bool(artificial_path.get(str(source_path), False)):
            continue
        evaluated += 1
        median_width_m = float(np.nanmedian(finite_width))
        if length_m < median_width_m:
            unsupported.add(str(source_path))

    return unsupported, {
        "status": "ok",
        "evaluated_child_artificial_path_count": int(evaluated),
        "unsupported_internal_routing_path_count": int(len(unsupported)),
        "criterion": (
            "child_artificial_path_length_lt_median_local_cross_section_width"
        ),
    }


def _sample_wse_support(
    centerline: gpd.GeoDataFrame,
    measured_path: Path,
    *,
    network_gpkg_path: Path,
    outer_radius_m: float = _WSE_OUTER_RADIUS_M,
    quantile: float = _WSE_QUANTILE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Assemble exact centerline reference and channel-normal WSE evidence."""

    support_positions = np.arange(len(centerline), dtype=np.int64)
    centerline_reference, centerline_meta = _sample_centerline_raster_values(
        centerline,
        measured_path,
        positions=support_positions,
    )
    (
        support,
        support_distance,
        cross_section_widths,
        metadata,
        associated_flows,
    ) = sample_channel_normal_bank_support(
        centerline,
        measured_path,
        network_gpkg_path=network_gpkg_path,
        outer_radius_m=outer_radius_m,
        quantile=quantile,
    )
    metadata["centerline_support_reference"] = _jsonable(centerline_meta)
    if support_positions.size == 0:
        return (
            support,
            support_distance,
            centerline_reference,
            cross_section_widths,
            metadata,
        )
    if associated_flows is None:
        raise RuntimeError("river_wse_missing_canonical_flow_association")
    unsupported_paths, axis_meta = _internal_areal_routing_path_ids(
        centerline, associated_flows, cross_section_widths
    )
    metadata["channel_axis_screen"] = axis_meta
    metadata["unsupported_source_levelpath_ids"] = sorted(unsupported_paths)
    return (
        support,
        support_distance,
        centerline_reference,
        cross_section_widths,
        metadata,
    )


def prepare_wse_support(
    ctx: RiverWorkflowContext,
    centerline_points_path: Path,
) -> WSESupportPreparation:
    centerline = gpd.read_file(centerline_points_path)
    canonical_measured = Path(ctx.authoritative_measured_only_path)
    if not canonical_measured.exists():
        raise RuntimeError("river_workflow_wse_missing_canonical_measured_only")
    wse_support = canonical_measured
    if not wse_support.exists():
        raise RuntimeError(f"river_workflow_wse_support_missing:{wse_support}")

    logger = logging.getLogger(ctx.logger_name)
    logger.info(
        "[RIVER][WSE] Sampling channel-normal measured support: centerline_points=%s",
        int(len(centerline)),
    )
    (
        raw,
        dist,
        centerline_support_reference,
        channel_width_m,
        support_source_meta,
    ) = _sample_wse_support(
        centerline,
        wse_support,
        network_gpkg_path=ctx.paths.canonical_solve_network,
    )
    unsupported_paths = {
        str(value)
        for value in (support_source_meta or {}).get(
            "unsupported_source_levelpath_ids", []
        )
    }
    if unsupported_paths and "source_levelpath_id" in centerline.columns:
        axis_supported = ~centerline["source_levelpath_id"].astype(str).isin(
            unsupported_paths
        ).to_numpy(dtype=bool)
        raw = np.where(axis_supported, raw, np.nan)
        centerline_support_reference = np.where(
            axis_supported, centerline_support_reference, np.nan
        )
    else:
        axis_supported = np.ones(len(centerline), dtype=bool)
    logger.info(
        "[RIVER][WSE] Channel-axis screen: supported_points=%s/%s "
        "internal_routing_paths_excluded=%s",
        int(np.count_nonzero(axis_supported)),
        int(len(centerline)),
        len(unsupported_paths),
    )

    logger.info(
        "[RIVER][WSE] Channel-normal bank support prepared: valid_sections=%s "
        "two_sided=%s one_sided=%s outside_bank=%s fallback=%s "
        "candidate_cells=%s block_reads=%s centerline_supported=%s/%s "
        "sampled_points=%s local_polygon_overrides=%s missing_local_polygons=%s "
        "flow_polygon_assoc=%s/%s preferred_missing=%s source=%s",
        (support_source_meta or {}).get("cross_section_valid_count"),
        (support_source_meta or {}).get("two_sided_support_count"),
        (support_source_meta or {}).get("one_sided_support_count"),
        (support_source_meta or {}).get("outside_bank_centerline_support_count"),
        (support_source_meta or {}).get("boundary_fallback_centerline_support_count"),
        (support_source_meta or {}).get("candidate_cell_count"),
        (support_source_meta or {}).get("bank_raster_block_read_count"),
        int(np.count_nonzero(np.isfinite(raw))),
        int(len(centerline)),
        (support_source_meta or {}).get("support_sample_point_count"),
        (support_source_meta or {}).get("centerline_local_polygon_override_count"),
        (support_source_meta or {}).get("centerline_missing_local_polygon_count"),
        (support_source_meta or {}).get("flow_polygon_association_count"),
        (support_source_meta or {}).get("polygon_count"),
        (support_source_meta or {}).get(
            "centerline_missing_preferred_polygon_association_count"
        ),
        (support_source_meta or {}).get("support_source"),
    )
    support_source_meta = dict(support_source_meta or {})

    out = centerline.copy()
    out["wse_support_z_m"] = raw
    out["support_distance_m"] = dist
    out["wse_support_distance_m"] = dist
    out["channel_width_m"] = np.asarray(channel_width_m, dtype=float)
    out["channel_axis_supported"] = np.asarray(axis_supported, dtype=bool)
    out["channel_axis_status"] = np.where(
        np.asarray(axis_supported, dtype=bool),
        "supported_longitudinal_channel_axis",
        "excluded_internal_areal_routing_path",
    )
    canonical_station = (
        pd.to_numeric(out["station_downstream_m"], errors="coerce")
        if "station_downstream_m" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    canonical_direction_valid = (
        out.get("network_direction_valid", pd.Series(False, index=out.index))
        .fillna(False)
        .astype(bool)
    )
    canonical_station_values = canonical_station.to_numpy(dtype=float)
    out["station_downstream_m"] = canonical_station_values
    valid_direction = canonical_direction_valid & np.isfinite(canonical_station_values)
    out["station_direction"] = np.where(
        valid_direction,
        "canonical_station_downstream_m_increases_downstream",
        "unresolved",
    )
    out["wse_direction_method"] = np.where(
        valid_direction,
        "canonical_network_topology",
        "unresolved",
    )
    out["wse_direction_confidence"] = np.where(valid_direction, 1.0, np.nan)

    return WSESupportPreparation(
        centerline=centerline,
        frame=out,
        canonical_measured=wse_support,
        centerline_support_reference=np.asarray(
            centerline_support_reference, dtype=float
        ),
        support_source_meta=support_source_meta,
    )


__all__ = [
    "WSESupportPreparation",
    "prepare_wse_support",
]
