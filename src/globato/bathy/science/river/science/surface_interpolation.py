"""Translate the solved river-network backbone into the corridor raster.

This module owns only numerical array science. Longitudinal values have already
been solved in river-network space and rasterized continuously on the canonical
flowlines before they enter this module. The remaining work is to associate each
corridor cell with that continuous centerline and apply the existing lateral
bed-to-WSE shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import geopandas as gpd

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from shapely import STRtree
from shapely.geometry import GeometryCollection, LineString, MultiLineString, box
from shapely.geometry.base import BaseGeometry
from scipy.ndimage import distance_transform_edt, find_objects, label

from globato.bathy.science.river.science.nhdarea_association import ZONE_COLUMN
from globato.bathy.science.river.science.stage_results import (
    SURFACE_BACKBONE_REQUIRED_COLUMNS,
)
from globato.bathy.science.river.science.topology import (
    parent_by_profile_group,
    profile_group_depth,
    profile_group_key,
)


@dataclass(frozen=True)
class PrimarySurfaceKernelInput:
    corridor: np.ndarray
    centerline_bed_values: np.ndarray
    centerline_wse_values: np.ndarray
    centerline_support_confidence_values: np.ndarray
    centerline_uncertainty_values: np.ndarray
    centerline_mask: np.ndarray
    association_zone_labels: np.ndarray
    pixel_size_x_m: float
    pixel_size_y_m: float


@dataclass(frozen=True)
class PrimarySurfaceKernelResult:
    surface: np.ndarray
    support_confidence: np.ndarray
    surface_uncertainty: np.ndarray
    summary: dict[str, Any]


def _map_continuous_centerline_by_nhdarea_zone(
    *,
    corridor: np.ndarray,
    centerline_mask: np.ndarray,
    association_zone_labels: np.ndarray,
    bed_values: np.ndarray,
    wse_values: np.ndarray,
    confidence_values: np.ndarray,
    uncertainty_values: np.ndarray,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map each corridor cell to a centerline within its NHDArea zone.

    Longitudinal values are already solved continuously in network space, and
    upstream rasterization has admitted centerline samples from only one owning
    profile per NHDArea polygon. The zone is therefore the 2-D translation
    boundary; the numerical kernel never has to choose between a tributary and
    main-stem axis inside one polygon.
    """

    corridor_bool = np.asarray(corridor, dtype=bool)
    centerline_bool = np.asarray(centerline_mask, dtype=bool)
    zones = np.asarray(association_zone_labels, dtype=np.int32)
    if zones.shape != corridor_bool.shape:
        raise ValueError("river_surface_association_zone_shape_mismatch")
    if np.any(corridor_bool & (zones <= 0)):
        raise ValueError("river_surface_corridor_missing_association_zone")

    shape = corridor_bool.shape
    mapped_bed = np.full(shape, np.nan, dtype=np.float32)
    mapped_wse = np.full(shape, np.nan, dtype=np.float32)
    mapped_confidence = np.zeros(shape, dtype=np.float32)
    mapped_uncertainty = np.full(shape, np.nan, dtype=np.float32)
    distance_to_centerline = np.full(shape, np.inf, dtype=np.float32)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    zone_slices = find_objects(zones)
    for zone_id, zone_slice in enumerate(zone_slices, start=1):
        if zone_slice is None:
            continue
        local_zone = corridor_bool[zone_slice] & (zones[zone_slice] == zone_id)
        if not np.any(local_zone):
            continue
        local_components, component_count = label(local_zone, structure=structure)
        for component_id in range(1, int(component_count) + 1):
            local_component = local_components == component_id
            local_centerline = local_component & centerline_bool[zone_slice]
            if not np.any(local_centerline):
                continue

            local_distance, local_indices = distance_transform_edt(
                ~local_centerline,
                sampling=(pixel_size_y_m, pixel_size_x_m),
                return_indices=True,
            )
            nearest_rows = local_indices[0]
            nearest_cols = local_indices[1]
            local_bed_source = np.asarray(bed_values[zone_slice], dtype=np.float32)
            local_wse_source = np.asarray(wse_values[zone_slice], dtype=np.float32)
            local_confidence_source = np.asarray(
                confidence_values[zone_slice], dtype=np.float32
            )
            local_uncertainty_source = np.asarray(
                uncertainty_values[zone_slice], dtype=np.float32
            )

            local_bed = local_bed_source[nearest_rows, nearest_cols]
            local_wse = local_wse_source[nearest_rows, nearest_cols]
            local_confidence = local_confidence_source[nearest_rows, nearest_cols]
            local_uncertainty = local_uncertainty_source[nearest_rows, nearest_cols]

            view_bed = mapped_bed[zone_slice]
            view_wse = mapped_wse[zone_slice]
            view_confidence = mapped_confidence[zone_slice]
            view_uncertainty = mapped_uncertainty[zone_slice]
            view_distance = distance_to_centerline[zone_slice]
            view_bed[local_component] = local_bed[local_component]
            view_wse[local_component] = local_wse[local_component]
            view_confidence[local_component] = np.clip(
                local_confidence[local_component], 0.0, 1.0
            )
            view_uncertainty[local_component] = local_uncertainty[local_component]
            view_distance[local_component] = local_distance[local_component].astype(
                np.float32
            )

    return (
        mapped_bed,
        mapped_wse,
        mapped_confidence,
        mapped_uncertainty,
        distance_to_centerline,
    )


def _surface_quality_summary(
    *,
    out: np.ndarray,
    nodata: np.float32,
    corridor: np.ndarray,
    centerline_mask: np.ndarray,
    lateral_fraction: np.ndarray,
    processing_mode: str,
) -> dict[str, float | int | str | None | bool]:
    finite = np.isfinite(out) & (out != nodata)
    values = out[finite]
    if values.size:
        rounded = np.round(values.astype(np.float64), 2)
        _, counts = np.unique(rounded, return_counts=True)
        dominant_fraction = float(counts.max() / counts.sum()) if counts.sum() else None
        value_min = float(np.nanmin(values))
        value_max = float(np.nanmax(values))
    else:
        dominant_fraction = None
        value_min = None
        value_max = None
    abrupt_step_count = 0
    if np.any(finite):
        horizontal = (
            finite[:, 1:] & finite[:, :-1] & (np.abs(out[:, 1:] - out[:, :-1]) > 1.0)
        )
        vertical = (
            finite[1:, :] & finite[:-1, :] & (np.abs(out[1:, :] - out[:-1, :]) > 1.0)
        )
        abrupt_step_count = int(
            np.count_nonzero(horizontal) + np.count_nonzero(vertical)
        )
    return {
        "corridor_pixel_count": int(np.count_nonzero(corridor)),
        "continuous_centerline_pixel_count": int(np.count_nonzero(centerline_mask)),
        "finite_surface_count": int(np.count_nonzero(finite)),
        "channel_shape_pixel_count": int(
            np.count_nonzero(finite & (lateral_fraction > 0.0))
        ),
        "dominant_value_fraction": dominant_fraction,
        "surface_min_m": value_min,
        "surface_max_m": value_max,
        "abrupt_step_count_gt_1m": abrupt_step_count,
        "surface_method": "network_station_centerline_plus_smoothstep_lateral_taper",
        "topology_partition": "nhdarea_association_zone",
        "processing_mode": processing_mode,
        "bounded_memory_stage12": True,
    }


def _channel_shape_surface(
    *,
    corridor: np.ndarray,
    bed_centerline: np.ndarray,
    wse_centerline: np.ndarray,
    distance_to_centerline: np.ndarray,
    centerline_mask: np.ndarray,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    processing_mode: str,
) -> tuple[
    np.ndarray,
    dict[str, float | int | str | None | bool],
    np.ndarray,
]:
    distance_to_bank = distance_transform_edt(
        corridor,
        sampling=(pixel_size_y_m, pixel_size_x_m),
    ).astype(np.float32)
    denom = distance_to_centerline + distance_to_bank
    lateral_fraction = np.zeros(corridor.shape, dtype=np.float32)
    valid_fraction = (
        corridor
        & np.isfinite(distance_to_centerline)
        & np.isfinite(denom)
        & (denom > 0.0)
    )
    np.divide(
        distance_to_centerline,
        denom,
        out=lateral_fraction,
        where=valid_fraction,
    )
    np.clip(lateral_fraction, 0.0, 1.0, out=lateral_fraction)

    bed = bed_centerline.astype(np.float32)
    wse = np.where(np.isfinite(wse_centerline), wse_centerline, bed).astype(np.float32)
    relief = wse - bed
    relief = np.where(np.isfinite(relief) & (relief > 0.0), relief, 0.0).astype(
        np.float32
    )
    lf = np.clip(lateral_fraction.astype(np.float32), 0.0, 1.0)
    taper = (lf * lf * (np.float32(3.0) - np.float32(2.0) * lf)).astype(np.float32)
    lf3 = lf**3
    shaped = bed + relief * (lf3 * lf3 * (np.float32(3.0) - np.float32(2.0) * lf3))
    out = np.full(corridor.shape, np.float32(-9999.0), dtype=np.float32)
    take = corridor & np.isfinite(shaped)
    out[take] = shaped[take].astype(np.float32)
    summary = _surface_quality_summary(
        out=out,
        nodata=np.float32(-9999.0),
        corridor=corridor,
        centerline_mask=centerline_mask,
        lateral_fraction=lateral_fraction,
        processing_mode=processing_mode,
    )
    # Confidence decreases toward the channel edge. Reuse the taper array so
    # the kernel returns only the one lateral array required by the caller.
    np.subtract(np.float32(1.0), taper, out=taper)
    np.clip(taper, 0.0, 1.0, out=taper)
    return out, summary, taper


def _iter_line_parts(geometry) -> list[LineString]:
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, (MultiLineString, GeometryCollection)):
        parts: list[LineString] = []
        for item in geometry.geoms:
            parts.extend(_iter_line_parts(item))
        return parts
    return []


def _network_profile_values(backbone: gpd.GeoDataFrame) -> dict[str, pd.DataFrame]:
    """Return one station-ordered value table for each existing profile group."""

    required = set(SURFACE_BACKBONE_REQUIRED_COLUMNS)
    missing = sorted(required.difference(backbone.columns))
    if missing:
        raise ValueError("river_backbone_missing_required_columns:" + ",".join(missing))
    work = backbone.copy()
    work["_profile_key"] = profile_group_key(work).to_numpy(dtype=object)
    work["_station"] = pd.to_numeric(work["station_downstream_m"], errors="coerce")
    work["_distance_to_outlet"] = pd.to_numeric(
        work["distance_to_outlet_m"], errors="coerce"
    )
    work["_bed"] = pd.to_numeric(work["bed_backbone_z_m"], errors="coerce")
    work["_wse"] = pd.to_numeric(work["wse_proxy_z_m"], errors="coerce")
    work["_confidence"] = (
        pd.to_numeric(work["river_support_confidence"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
    )
    work["_uncertainty"] = pd.to_numeric(
        work["river_surface_uncertainty_m"], errors="coerce"
    )
    valid_profile_row = np.isfinite(work["_station"]) & np.isfinite(work["_bed"])
    missing_outlet_distance = valid_profile_row & ~np.isfinite(
        work["_distance_to_outlet"]
    )
    if bool(np.any(missing_outlet_distance)):
        raise RuntimeError("river_surface_backbone_missing_distance_to_outlet")
    work = work[valid_profile_row].copy()
    profiles: dict[str, pd.DataFrame] = {}
    for key, group in work.groupby("_profile_key", sort=True):
        raw_origin = group["_station"].to_numpy(dtype=float) + group[
            "_distance_to_outlet"
        ].to_numpy(dtype=float)
        finite_origin = raw_origin[np.isfinite(raw_origin)]
        if finite_origin.size == 0:
            continue
        profile_origin = float(finite_origin[0])
        if not bool(np.allclose(finite_origin, profile_origin, rtol=0.0, atol=1.0e-3)):
            raise RuntimeError(
                f"river_surface_inconsistent_profile_station_origin:{key}"
            )

        ordered = (
            group[
                [
                    "_station",
                    "_distance_to_outlet",
                    "_bed",
                    "_wse",
                    "_confidence",
                    "_uncertainty",
                ]
            ]
            .groupby("_station", sort=True, as_index=False)
            .mean(numeric_only=True)
            .sort_values("_station", kind="mergesort")
            .reset_index(drop=True)
        )
        if ordered.empty:
            continue
        ordered["_station_origin_m"] = profile_origin
        profiles[str(key)] = ordered
    return profiles


def _interpolate_profile_column(
    profile: pd.DataFrame,
    stations: np.ndarray,
    column: str,
) -> np.ndarray:
    source_stations = profile["_station"].to_numpy(dtype=float)
    source_values = profile[column].to_numpy(dtype=float)
    finite = np.isfinite(source_stations) & np.isfinite(source_values)
    if not np.any(finite):
        return np.full(stations.shape, np.nan, dtype=np.float64)
    return np.interp(
        stations,
        source_stations[finite],
        source_values[finite],
    ).astype(np.float64)


def _surface_owner_profile_by_zone(
    flows: gpd.GeoDataFrame,
    polygon_parts: gpd.GeoDataFrame,
) -> dict[int, str]:
    """Choose one longitudinal profile to own each NHDArea polygon part.

    A connected network may contain a child/tributary axis that enters a wider
    parent NHDArea polygon.  Allowing both profiles to seed that same polygon
    makes the later nearest-centerline lookup a Voronoi partition and creates
    triangular junction wedges.  Surface ownership is therefore polygon-local:
    the profile with the greatest interior traversal owns the polygon.  Network
    parent depth is only a deterministic mainstem tie-breaker.
    """

    if flows.empty or polygon_parts.empty:
        return {}
    if ZONE_COLUMN not in polygon_parts.columns:
        raise ValueError("river_surface_owner_missing_nhdarea_zone_id")

    work = flows.loc[flows.geometry.notnull() & ~flows.geometry.is_empty].copy()
    parts = polygon_parts.loc[
        polygon_parts.geometry.notnull() & ~polygon_parts.geometry.is_empty
    ].copy()
    if work.empty or parts.empty:
        return {}
    if work.crs is None or parts.crs is None:
        raise RuntimeError("river_surface_owner_missing_crs")
    if work.crs != parts.crs:
        parts = parts.to_crs(work.crs)

    work["surface_owner_profile_key"] = profile_group_key(work).astype(str)
    profile_depth: dict[str, int] = {
        str(key): 0 for key in work["surface_owner_profile_key"].unique()
    }
    if "parent_profile_group_id" in work.columns:
        _groups, parent_by_group = parent_by_profile_group(work)
        profile_depth = {
            str(key): profile_group_depth(str(key), parent_by_group)
            for key in parent_by_group
        }

    part_geometries = tuple(parts.geometry)
    part_zone_ids = parts[ZONE_COLUMN].to_numpy(dtype=np.int32)
    tree = STRtree(part_geometries)
    traversal_by_zone: dict[int, dict[str, float]] = {}

    for record in work.itertuples(index=False):
        geometry = cast(BaseGeometry, record.geometry)
        profile_key = str(record.surface_owner_profile_key)
        candidates = np.asarray(
            tree.query(geometry, predicate="intersects"), dtype=np.int64
        )
        for candidate in candidates:
            index = int(candidate)
            polygon = part_geometries[index]
            if not geometry.relate_pattern(polygon, "1********"):
                continue
            interior_length = float(geometry.intersection(polygon).length)
            if not np.isfinite(interior_length) or interior_length <= 0.0:
                continue
            zone_id = int(part_zone_ids[index])
            by_profile = traversal_by_zone.setdefault(zone_id, {})
            by_profile[profile_key] = (
                float(by_profile.get(profile_key, 0.0)) + interior_length
            )

    owners: dict[int, str] = {}
    for zone_id, by_profile in traversal_by_zone.items():
        owners[int(zone_id)] = min(
            by_profile,
            key=lambda key: (
                -float(by_profile[key]),
                int(profile_depth.get(str(key), 0)),
                str(key),
            ),
        )
    return owners


def _prepare_surface_rasterization_flows(
    canonical_flows: gpd.GeoDataFrame,
    polygon_parts: gpd.GeoDataFrame,
    profiles: dict[str, pd.DataFrame],
    *,
    grid_ds,
    active_window: Window,
) -> tuple[gpd.GeoDataFrame, dict[int, str], dict[int, BaseGeometry]]:
    """Prepare solved flow geometry and one 2-D profile owner per NHDArea zone."""

    required = {
        "component_id",
        "profile_group_id",
        "distance_to_outlet_from_m",
        "distance_to_outlet_to_m",
        ZONE_COLUMN,
    }
    missing = sorted(required.difference(canonical_flows.columns))
    if missing:
        raise ValueError(
            "river_surface_canonical_flow_missing_fields:" + ",".join(missing)
        )
    if polygon_parts.empty or ZONE_COLUMN not in polygon_parts.columns:
        raise ValueError("river_surface_missing_nhdarea_polygon_parts")
    polygon_parts = polygon_parts.loc[
        polygon_parts.geometry.notnull() & ~polygon_parts.geometry.is_empty
    ].copy()
    if polygon_parts.empty:
        raise ValueError("river_surface_empty_nhdarea_polygon_parts")
    zone_geometry = {
        int(getattr(record, ZONE_COLUMN)): cast(BaseGeometry, record.geometry)
        for record in polygon_parts.itertuples(index=False)
    }

    flows = canonical_flows
    if flows.crs is None:
        raise RuntimeError("river_surface_canonical_flows_missing_crs")
    if grid_ds.crs is not None and flows.crs != grid_ds.crs:
        flows = flows.to_crs(grid_ds.crs)
    active_bounds = box(*grid_ds.window_bounds(active_window))
    flows = flows[
        flows.geometry.notnull()
        & ~flows.geometry.is_empty
        & flows.geometry.intersects(active_bounds)
    ].copy()
    flows["surface_profile_key"] = profile_group_key(flows).to_numpy(dtype=object)
    flows["surface_outlet_from"] = pd.to_numeric(
        flows["distance_to_outlet_from_m"], errors="coerce"
    )
    flows["surface_outlet_to"] = pd.to_numeric(
        flows["distance_to_outlet_to_m"], errors="coerce"
    )
    flows = flows.loc[flows["surface_profile_key"].astype(str).isin(profiles)].copy()
    surface_owner_by_zone = _surface_owner_profile_by_zone(flows, polygon_parts)
    invalid_outlet = ~np.isfinite(
        flows["surface_outlet_from"].to_numpy(dtype=float)
    ) | ~np.isfinite(flows["surface_outlet_to"].to_numpy(dtype=float))
    if bool(np.any(invalid_outlet)):
        raise RuntimeError("river_surface_canonical_flow_invalid_outlet_distance")
    profile_origins = {
        key: float(profile["_station_origin_m"].iloc[0])
        for key, profile in profiles.items()
    }
    flows["surface_station_origin"] = (
        flows["surface_profile_key"].astype(str).map(profile_origins)
    )
    flows["surface_station_min"] = flows["surface_station_origin"] - flows[
        ["surface_outlet_from", "surface_outlet_to"]
    ].max(axis=1)
    flows = flows.sort_values(
        ["surface_profile_key", "surface_station_min"],
        kind="mergesort",
        na_position="last",
    )
    return flows, surface_owner_by_zone, zone_geometry


def _rasterize_profile_flow(
    record,
    profile: pd.DataFrame,
    *,
    shape: tuple[int, int],
    spacing_m: float,
    active_transform,
    association_zone_labels: np.ndarray,
    surface_owner_by_zone: dict[int, str],
    zone_geometry: dict[int, BaseGeometry],
    bed_values: np.ndarray,
    wse_values: np.ndarray,
    confidence_values: np.ndarray,
    uncertainty_values: np.ndarray,
    centerline_mask: np.ndarray,
    best_cell_distance_sq: np.ndarray,
) -> None:
    """Rasterize one solved profile on its canonical flow parts and owned zones."""

    outlet_start = float(record.surface_outlet_from)
    outlet_stop = float(record.surface_outlet_to)
    station_origin = float(record.surface_station_origin)
    parts = _iter_line_parts(record.geometry)
    total_length = float(sum(float(part.length) for part in parts))
    if total_length <= 0.0:
        return
    offset = 0.0
    for part in parts:
        part_length = float(part.length)
        if part_length <= 0.0:
            continue
        local_distances = np.arange(
            0.0, part_length, max(float(spacing_m), 1.0e-6), dtype=np.float64
        )
        if local_distances.size == 0 or not np.isclose(
            local_distances[-1], part_length
        ):
            local_distances = np.append(local_distances, part_length)
        profile_fraction = (offset + local_distances) / total_length
        sample_outlet_distance = (
            outlet_start + (outlet_stop - outlet_start) * profile_fraction
        )
        sample_stations = station_origin - sample_outlet_distance
        points = [part.interpolate(float(distance)) for distance in local_distances]
        xs = np.asarray([point.x for point in points], dtype=np.float64)
        ys = np.asarray([point.y for point in points], dtype=np.float64)
        raster_rows, raster_cols = rasterio.transform.rowcol(
            active_transform, cast(Sequence[float], xs), cast(Sequence[float], ys)
        )
        sample_rows = np.asarray(raster_rows, dtype=np.int64)
        sample_cols = np.asarray(raster_cols, dtype=np.int64)
        inside = (
            (sample_rows >= 0)
            & (sample_rows < shape[0])
            & (sample_cols >= 0)
            & (sample_cols < shape[1])
        )
        if np.any(inside):
            valid_positions = np.flatnonzero(inside)
            preferred_zone = int(getattr(record, ZONE_COLUMN))
            profile_key = str(record.surface_profile_key)
            valid_rows = sample_rows[valid_positions]
            valid_cols = sample_cols[valid_positions]
            cell_zones = association_zone_labels[valid_rows, valid_cols].astype(
                np.int32, copy=False
            )
            local_ok = np.zeros(cell_zones.shape, dtype=bool)
            for zone_id in np.unique(cell_zones[cell_zones > 0]):
                if surface_owner_by_zone.get(int(zone_id)) == profile_key:
                    local_ok[cell_zones == int(zone_id)] = True
            mismatch_positions = np.flatnonzero(
                local_ok & (cell_zones != preferred_zone) & (cell_zones > 0)
            )
            for mismatch in mismatch_positions:
                target_zone = int(cell_zones[int(mismatch)])
                target_polygon = zone_geometry.get(target_zone)
                if target_polygon is None or not record.geometry.relate_pattern(
                    target_polygon, "1********"
                ):
                    local_ok[int(mismatch)] = False
            inside[valid_positions] &= local_ok
        if not np.any(inside):
            offset += part_length
            continue

        rows = sample_rows[inside]
        cols = sample_cols[inside]
        x = xs[inside]
        y = ys[inside]
        stations = sample_stations[inside]
        cell_x, cell_y = rasterio.transform.xy(
            active_transform,
            cast(Sequence[int], rows),
            cast(Sequence[int], cols),
            offset="center",
        )
        distance_sq = (x - np.asarray(cell_x, dtype=np.float64)) ** 2 + (
            y - np.asarray(cell_y, dtype=np.float64)
        ) ** 2
        flat = rows * shape[1] + cols
        order = np.lexsort((np.arange(flat.size), distance_sq, flat))
        ordered_flat = flat[order]
        first = np.empty(ordered_flat.size, dtype=bool)
        first[0] = True
        first[1:] = ordered_flat[1:] != ordered_flat[:-1]
        selected = order[first]
        rows = rows[selected]
        cols = cols[selected]
        stations = stations[selected]
        distance_sq = distance_sq[selected]

        closer = distance_sq < best_cell_distance_sq[rows, cols]
        if np.any(closer):
            rows = rows[closer]
            cols = cols[closer]
            stations = stations[closer]
            distance_sq = distance_sq[closer]
            bed_values[rows, cols] = _interpolate_profile_column(
                profile, stations, "_bed"
            ).astype(np.float32)
            wse_values[rows, cols] = _interpolate_profile_column(
                profile, stations, "_wse"
            ).astype(np.float32)
            confidence_values[rows, cols] = np.clip(
                _interpolate_profile_column(profile, stations, "_confidence"), 0.0, 1.0
            ).astype(np.float32)
            uncertainty_values[rows, cols] = _interpolate_profile_column(
                profile, stations, "_uncertainty"
            ).astype(np.float32)
            best_cell_distance_sq[rows, cols] = distance_sq.astype(np.float32)
            centerline_mask[rows, cols] = np.isfinite(bed_values[rows, cols])
        offset += part_length


def rasterize_network_backbone(
    *,
    backbone: gpd.GeoDataFrame,
    canonical_flows: gpd.GeoDataFrame,
    association_zone_labels: np.ndarray,
    association_polygon_parts: gpd.GeoDataFrame,
    grid_path: Path,
    active_window: Window,
    spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate solved profiles continuously on each polygon-owner flow geometry."""

    profiles = _network_profile_values(backbone)
    shape = (int(active_window.height), int(active_window.width))
    bed_values = np.full(shape, np.nan, dtype=np.float32)
    wse_values = np.full(shape, np.nan, dtype=np.float32)
    confidence_values = np.zeros(shape, dtype=np.float32)
    uncertainty_values = np.full(shape, np.nan, dtype=np.float32)
    centerline_mask = np.zeros(shape, dtype=bool)
    if not profiles:
        return (
            bed_values,
            wse_values,
            confidence_values,
            uncertainty_values,
            centerline_mask,
        )
    best_cell_distance_sq = np.full(shape, np.inf, dtype=np.float32)

    with rasterio.open(grid_path) as ds:
        flows, surface_owner_by_zone, zone_geometry = (
            _prepare_surface_rasterization_flows(
                canonical_flows,
                association_polygon_parts,
                profiles,
                grid_ds=ds,
                active_window=active_window,
            )
        )
        active_transform = ds.window_transform(active_window)
        for record in flows.itertuples(index=False):
            _rasterize_profile_flow(
                record,
                profiles[str(record.surface_profile_key)],
                shape=shape,
                spacing_m=spacing_m,
                active_transform=active_transform,
                association_zone_labels=association_zone_labels,
                surface_owner_by_zone=surface_owner_by_zone,
                zone_geometry=zone_geometry,
                bed_values=bed_values,
                wse_values=wse_values,
                confidence_values=confidence_values,
                uncertainty_values=uncertainty_values,
                centerline_mask=centerline_mask,
                best_cell_distance_sq=best_cell_distance_sq,
            )
    return (
        bed_values,
        wse_values,
        confidence_values,
        uncertainty_values,
        centerline_mask,
    )


def build_primary_surface_arrays(
    inputs: PrimarySurfaceKernelInput,
) -> PrimarySurfaceKernelResult:
    """Translate a continuous network-space centerline across one corridor window."""

    (
        bed_centerline,
        wse_centerline,
        longitudinal_confidence,
        surface_uncertainty,
        distance_to_centerline,
    ) = _map_continuous_centerline_by_nhdarea_zone(
        corridor=inputs.corridor,
        centerline_mask=inputs.centerline_mask,
        association_zone_labels=inputs.association_zone_labels,
        bed_values=inputs.centerline_bed_values,
        wse_values=inputs.centerline_wse_values,
        confidence_values=inputs.centerline_support_confidence_values,
        uncertainty_values=inputs.centerline_uncertainty_values,
        pixel_size_x_m=inputs.pixel_size_x_m,
        pixel_size_y_m=inputs.pixel_size_y_m,
    )

    surface, summary, lateral_support_weight = _channel_shape_surface(
        corridor=inputs.corridor,
        bed_centerline=bed_centerline,
        wse_centerline=wse_centerline,
        distance_to_centerline=distance_to_centerline,
        centerline_mask=inputs.centerline_mask,
        pixel_size_x_m=inputs.pixel_size_x_m,
        pixel_size_y_m=inputs.pixel_size_y_m,
        processing_mode="active_corridor_window_network_station_translation",
    )
    finite_surface = (
        inputs.corridor & np.isfinite(surface) & (surface != np.float32(-9999.0))
    )
    support_confidence = np.zeros(inputs.corridor.shape, dtype=np.float32)
    support_confidence[finite_surface] = np.clip(
        longitudinal_confidence[finite_surface]
        * lateral_support_weight[finite_surface],
        0.0,
        1.0,
    ).astype(np.float32)
    surface_uncertainty[~finite_surface] = np.nan
    finite_uncertainty = surface_uncertainty[np.isfinite(surface_uncertainty)]
    summary.update(
        {
            "positive_support_confidence_pixel_count": int(
                np.count_nonzero(support_confidence > 0.0)
            ),
            "zero_support_confidence_corridor_pixel_count": int(
                np.count_nonzero(inputs.corridor & (support_confidence <= 0.0))
            ),
            "support_confidence_method": "network_station_support_times_bank_position;QC_only",
            "finite_surface_uncertainty_pixel_count": int(finite_uncertainty.size),
            "surface_uncertainty_median_m": (
                float(np.nanmedian(finite_uncertainty))
                if finite_uncertainty.size
                else None
            ),
            "surface_uncertainty_p95_m": (
                float(np.nanpercentile(finite_uncertainty, 95.0))
                if finite_uncertainty.size
                else None
            ),
            "surface_uncertainty_method": "network_station_interpolated_empirical_uncertainty;QC_only",
            "elevation_interpolation_domain": "continuous_canonical_flowline_within_nhdarea_association_zone",
            "cross_nhdarea_zone_elevation_borrowing": False,
            "association_zone_count": int(
                np.unique(inputs.association_zone_labels[inputs.corridor]).size
            ),
        }
    )
    return PrimarySurfaceKernelResult(
        surface=surface,
        support_confidence=support_confidence,
        surface_uncertainty=surface_uncertainty,
        summary=summary,
    )


__all__ = [
    "PrimarySurfaceKernelInput",
    "PrimarySurfaceKernelResult",
    "build_primary_surface_arrays",
]
