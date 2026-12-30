"""Canonical channel-normal bank evidence for river WSE support.

This module owns the geometric question: which canonical channel cross-section
and authoritative bank measurements support each centerline station. It does
not assemble longitudinal WSE profiles or apply network continuity.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
import rasterio
from rasterio.windows import Window
from shapely import STRtree, covers, points
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    RIVER_CANONICAL_POLYGON_LAYER,
)
from globato.bathy.science.river.science.nhdarea_association import (
    ZONE_COLUMN,
    associate_flows_to_nhdarea,
    centerline_zone_ids,
)
from globato.bathy.science.river.science.topology import profile_group_indices
from globato.bathy.science.shared.spatial import require_projected_metre_crs


_WSE_BANK_EDGE_DISTANCE_M = 18.0
_WSE_BANK_SUPPORT_MIN_RADIUS_M = 120.0
_WSE_CROSS_SECTION_MIN_HALF_LENGTH_M = 240.0
_WSE_CROSS_SECTION_BANK_DISTANCE_FACTOR = 4.0


def _finite_stats(values: np.ndarray) -> dict[str, float | int | None]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"count": 0, "min": None, "max": None, "median": None}
    return {
        "count": int(vals.size),
        "min": float(np.nanmin(vals)),
        "max": float(np.nanmax(vals)),
        "median": float(np.nanmedian(vals)),
    }


def _transform_xy(
    xy: np.ndarray,
    *,
    source_crs: Any,
    target_crs: Any,
    failure_reason: str,
) -> np.ndarray:
    """Transform XY coordinates exactly; distance science never guesses units."""

    arr = np.asarray(xy, dtype=float)
    if arr.size == 0:
        return np.empty((0, 2), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        arr = arr.reshape((-1, 2))
    if source_crs is None or target_crs is None:
        raise RuntimeError(f"{failure_reason}:crs_missing")
    try:
        src = CRS.from_user_input(source_crs)
        dst = CRS.from_user_input(target_crs)
        if src == dst:
            return arr
        transformer = Transformer.from_crs(src, dst, always_xy=True)
        x, y = transformer.transform(arr[:, 0], arr[:, 1])
    except (ProjError, ValueError, TypeError) as exc:
        raise RuntimeError(failure_reason) from exc
    transformed = np.column_stack(
        [np.asarray(x, dtype=float), np.asarray(y, dtype=float)]
    )
    if not np.isfinite(transformed).all():
        raise RuntimeError(f"{failure_reason}:nonfinite")
    return transformed


def _read_canonical_layer(
    network_gpkg_path: Path,
    *,
    layer_name: str,
    target_crs: Any,
) -> gpd.GeoDataFrame:
    path = Path(network_gpkg_path)
    if not path.is_file():
        raise RuntimeError(f"river_wse_canonical_network_missing:{path}")
    try:
        layer_names = set(gpd.list_layers(path)["name"].astype(str).tolist())
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"river_wse_canonical_network_unreadable:{path}") from exc
    if layer_name not in layer_names:
        raise RuntimeError(f"river_wse_missing_canonical_layer:{layer_name}:{path}")
    try:
        features = gpd.read_file(path, layer=layer_name)
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"river_wse_canonical_layer_unreadable:{layer_name}:{path}"
        ) from exc
    if features is None or "geometry" not in features.columns:
        raise RuntimeError(f"river_wse_invalid_canonical_layer:{layer_name}:{path}")
    features = features.loc[
        features.geometry.notnull() & ~features.geometry.is_empty
    ].copy()
    if features.empty:
        raise RuntimeError(f"river_wse_empty_canonical_layer:{layer_name}:{path}")
    if target_crs is None or features.crs is None:
        raise RuntimeError(
            f"river_wse_missing_crs_for_canonical_layer:{layer_name}:{path}"
        )
    try:
        dst = CRS.from_user_input(target_crs)
        src = CRS.from_user_input(features.crs)
        if src != dst:
            features = features.to_crs(dst)
    except (ProjError, ValueError, TypeError, RuntimeError) as exc:
        raise RuntimeError(
            f"river_wse_canonical_layer_crs_transform_failed:{layer_name}:{path}"
        ) from exc
    return features


def _read_canonical_polygons(
    network_gpkg_path: Path, target_crs: Any
) -> gpd.GeoDataFrame:
    return _read_canonical_layer(
        network_gpkg_path,
        layer_name=RIVER_CANONICAL_POLYGON_LAYER,
        target_crs=target_crs,
    )


def _read_canonical_flows(network_gpkg_path: Path, target_crs: Any) -> gpd.GeoDataFrame:
    return _read_canonical_layer(
        network_gpkg_path, layer_name=RIVER_CANONICAL_FLOW_LAYER, target_crs=target_crs
    )


def _bounded_window(
    row: int,
    col: int,
    radius_px: int,
    height: int,
    width: int,
) -> Window | None:
    row0 = max(0, int(row) - int(radius_px))
    row1 = min(int(height), int(row) + int(radius_px) + 1)
    col0 = max(0, int(col) - int(radius_px))
    col1 = min(int(width), int(col) + int(radius_px) + 1)
    if row1 <= row0 or col1 <= col0:
        return None
    return Window(col_off=col0, row_off=row0, width=col1 - col0, height=row1 - row0)


def _window_resolution_m(ds, *, metric_crs: Any) -> float:
    """Return the authoritative raster pixel size in the river metric CRS."""

    if ds.crs is None:
        raise RuntimeError("river_wse_measured_raster_crs_missing")
    row = max(int(ds.height) // 2, 0)
    col = max(int(ds.width) // 2, 0)
    xs, ys = rasterio.transform.xy(
        ds.transform,
        [row, row, row + 1],
        [col, col + 1, col],
        offset="center",
    )
    transformed = _transform_xy(
        np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)]),
        source_crs=ds.crs,
        target_crs=metric_crs,
        failure_reason="river_wse_measured_raster_pixel_size_transform_failed",
    )
    x_size = float(np.linalg.norm(transformed[1] - transformed[0]))
    y_size = float(np.linalg.norm(transformed[2] - transformed[0]))
    resolution = max(x_size, y_size)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise RuntimeError("river_wse_measured_raster_pixel_size_invalid")
    return float(resolution)


def _centerline_group_positions(centerline: gpd.GeoDataFrame) -> list[np.ndarray]:
    """Return canonical profile positions, or one ordered group for a bare fixture."""

    if {"component_id", "profile_group_id"}.issubset(centerline.columns):
        return list(profile_group_indices(centerline).values())
    return [np.arange(len(centerline), dtype=np.int64)]


def _ordered_group_positions(
    centerline: gpd.GeoDataFrame,
    positions: np.ndarray,
) -> np.ndarray:
    for column in ("station_downstream_m", "station_m"):
        if column in centerline.columns:
            station = pd.to_numeric(
                centerline.iloc[positions][column], errors="coerce"
            ).to_numpy(dtype=float)
            if np.count_nonzero(np.isfinite(station)) >= 2:
                finite = station[np.isfinite(station)]
                fallback = np.arange(len(positions), dtype=float)
                key = np.where(
                    np.isfinite(station),
                    station,
                    float(np.nanmax(finite)) + 1.0 + fallback,
                )
                return positions[np.argsort(key, kind="stable")]
    return positions


def _local_tangent_vectors(
    centerline: gpd.GeoDataFrame,
    point_xy_metric: np.ndarray,
) -> np.ndarray:
    tangents = np.full((len(centerline), 2), np.nan, dtype=float)
    for positions in _centerline_group_positions(centerline):
        ordered = _ordered_group_positions(centerline, positions)
        if len(ordered) < 2:
            continue
        coordinates = point_xy_metric[ordered]
        vectors = np.empty_like(coordinates, dtype=float)
        vectors[0] = coordinates[1] - coordinates[0]
        vectors[-1] = coordinates[-1] - coordinates[-2]
        if len(ordered) > 2:
            vectors[1:-1] = coordinates[2:] - coordinates[:-2]
        lengths = np.linalg.norm(vectors, axis=1)
        valid = (
            np.isfinite(vectors).all(axis=1) & np.isfinite(lengths) & (lengths > 1.0e-9)
        )
        tangents[ordered[valid]] = vectors[valid] / lengths[valid, None]
    return tangents


def _iter_line_parts(geometry):
    if geometry is None or geometry.is_empty:
        return
    geometry_type = getattr(geometry, "geom_type", "")
    if geometry_type == "LineString":
        yield geometry
    elif geometry_type in ("MultiLineString", "GeometryCollection"):
        for part in geometry.geoms:
            yield from _iter_line_parts(part)


def _select_connected_cross_section(
    *,
    point_xy_metric: np.ndarray,
    tangent: np.ndarray,
    component,
    snap_tolerance_m: float,
) -> tuple[LineString | None, Any | None, bool, bool]:
    point = Point(float(point_xy_metric[0]), float(point_xy_metric[1]))
    polygon_distance = float(point.distance(component))
    inside = polygon_distance <= 1.0e-9
    snapped = False
    anchor = point
    if not inside:
        if polygon_distance > float(snap_tolerance_m):
            return None, None, False, False
        anchor = nearest_points(point, component)[1]
        snapped = True

    normal = np.asarray([-float(tangent[1]), float(tangent[0])], dtype=float)
    if not np.isfinite(normal).all() or np.linalg.norm(normal) <= 1.0e-9:
        return None, component, inside, snapped
    anchor_xy = np.asarray(anchor.coords[0], dtype=float)
    minx, miny, maxx, maxy = component.bounds
    bounds_corners = np.asarray(
        [[minx, miny], [minx, maxy], [maxx, miny], [maxx, maxy]],
        dtype=float,
    )
    normal_extent = float(np.nanmax(np.abs((bounds_corners - anchor_xy) @ normal)))
    nearest_bank_distance = float(anchor.distance(component.boundary))
    half_length = max(
        float(_WSE_CROSS_SECTION_MIN_HALF_LENGTH_M),
        2.0 * float(snap_tolerance_m),
        normal_extent + float(_WSE_BANK_EDGE_DISTANCE_M),
        float(_WSE_CROSS_SECTION_BANK_DISTANCE_FACTOR) * nearest_bank_distance
        + 2.0 * float(_WSE_BANK_EDGE_DISTANCE_M),
    )
    start = anchor_xy - normal * half_length
    end = anchor_xy + normal * half_length
    intersection = LineString([tuple(start), tuple(end)]).intersection(component)
    parts = [
        part for part in _iter_line_parts(intersection) if float(part.length) > 1.0e-9
    ]
    if not parts:
        return None, component, inside, snapped
    anchor_tolerance = 1.0e-6
    connected = [
        part for part in parts if float(part.distance(anchor)) <= anchor_tolerance
    ]
    if not connected:
        min_distance = min(float(part.distance(anchor)) for part in parts)
        if min_distance > max(anchor_tolerance, float(snap_tolerance_m) * 0.05):
            return None, component, inside, snapped
        connected = [
            part
            for part in parts
            if np.isclose(float(part.distance(anchor)), min_distance)
        ]
    return (
        max(connected, key=lambda part: float(part.length)),
        component,
        inside,
        snapped,
    )


def _cross_section_endpoints(segment: LineString) -> np.ndarray:
    coordinates = np.asarray(segment.coords, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[0] < 2:
        return np.empty((0, 2), dtype=float)
    return np.vstack([coordinates[0, :2], coordinates[-1, :2]])


def _sample_bank_endpoints_by_block(
    *,
    ds,
    endpoint_xy_metric: np.ndarray,
    centerline_xy_metric: np.ndarray,
    selected_components: tuple[Any, ...],
    channel,
    metric_crs: Any,
    raster_resolution_m: float,
    edge_distance_m: float,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Sample bank endpoints, preferring authoritative cells outside the channel.

    Cells inside the selected channel polygon are used only when no finite
    outside-bank support exists for that endpoint. Cells belonging only to a
    different channel polygon remain excluded.
    """

    endpoint_xy_metric = np.asarray(endpoint_xy_metric, dtype=float)
    centerline_xy_metric = np.asarray(centerline_xy_metric, dtype=float)
    count = int(len(endpoint_xy_metric))
    values = np.full(count, np.nan, dtype=float)
    distances = np.full(count, np.nan, dtype=float)
    candidate_counts = np.zeros(count, dtype=np.int64)
    source_codes = np.zeros(count, dtype=np.uint8)
    if count == 0:
        return values, distances, candidate_counts, source_codes, 0

    endpoint_raster = _transform_xy(
        endpoint_xy_metric,
        source_crs=metric_crs,
        target_crs=ds.crs,
        failure_reason="river_wse_bank_endpoint_raster_transform_failed",
    )
    raster_rows, raster_cols = rasterio.transform.rowcol(
        ds.transform,
        cast(Sequence[float], endpoint_raster[:, 0]),
        cast(Sequence[float], endpoint_raster[:, 1]),
        op=np.floor,
    )
    rows = np.asarray(raster_rows, dtype=np.int64)
    cols = np.asarray(raster_cols, dtype=np.int64)
    valid = (
        np.isfinite(endpoint_raster).all(axis=1)
        & (rows >= 0)
        & (rows < int(ds.height))
        & (cols >= 0)
        & (cols < int(ds.width))
    )
    if not np.any(valid):
        return values, distances, candidate_counts, source_codes, 0

    radius_px = max(
        1, int(np.ceil(float(edge_distance_m) / float(raster_resolution_m)))
    )
    if ds.block_shapes:
        block_height, block_width = ds.block_shapes[0]
    else:
        block_height = block_width = 512
    block_columns = max(1, int(np.ceil(ds.width / float(block_width))))

    valid_indices = np.flatnonzero(valid)
    block_keys = (rows[valid] // int(block_height)) * block_columns + (
        cols[valid] // int(block_width)
    )
    order = np.argsort(block_keys, kind="stable")
    ordered_keys = block_keys[order]
    split_at = np.flatnonzero(np.diff(ordered_keys)) + 1
    groups = np.split(order, split_at)

    for group in groups:
        endpoint_indices = valid_indices[group]
        first = int(endpoint_indices[0])
        block_row = int(rows[first] // int(block_height))
        block_col = int(cols[first] // int(block_width))
        core_row0 = block_row * int(block_height)
        core_col0 = block_col * int(block_width)
        row0 = max(0, core_row0 - radius_px)
        col0 = max(0, core_col0 - radius_px)
        row1 = min(int(ds.height), core_row0 + int(block_height) + radius_px)
        col1 = min(int(ds.width), core_col0 + int(block_width) + radius_px)
        window = Window(
            col_off=col0,
            row_off=row0,
            width=col1 - col0,
            height=row1 - row0,
        )
        block_data = ds.read(1, window=window, masked=True).filled(np.nan)

        for endpoint_index in endpoint_indices:
            exact_window = _bounded_window(
                int(rows[endpoint_index]),
                int(cols[endpoint_index]),
                radius_px,
                int(ds.height),
                int(ds.width),
            )
            if exact_window is None:
                continue
            local_row0 = int(exact_window.row_off) - row0
            local_col0 = int(exact_window.col_off) - col0
            local_row1 = local_row0 + int(exact_window.height)
            local_col1 = local_col0 + int(exact_window.width)
            data = block_data[local_row0:local_row1, local_col0:local_col1]
            rr, cc = np.where(np.isfinite(data))
            if rr.size == 0:
                continue

            abs_rows = rr + int(exact_window.row_off)
            abs_cols = cc + int(exact_window.col_off)
            xs, ys = rasterio.transform.xy(
                ds.transform,
                cast(Sequence[int], abs_rows),
                cast(Sequence[int], abs_cols),
                offset="center",
            )
            candidate_raster = np.column_stack(
                [np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)]
            )
            candidate_metric = _transform_xy(
                candidate_raster,
                source_crs=ds.crs,
                target_crs=metric_crs,
                failure_reason="river_wse_candidate_metric_transform_failed",
            )
            endpoint_distance = np.linalg.norm(
                candidate_metric - endpoint_xy_metric[endpoint_index], axis=1
            )
            near = np.isfinite(endpoint_distance) & (
                endpoint_distance <= float(edge_distance_m)
            )
            if not np.any(near):
                continue

            candidate_points = points(candidate_metric[:, 0], candidate_metric[:, 1])
            selected_component = selected_components[int(endpoint_index)]
            inside_channel = covers(channel, candidate_points)
            inside_selected = covers(selected_component, candidate_points)

            # Bank-side authoritative terrain is the preferred WSE evidence.
            # Near-bank cells inside this channel are a fallback only; cells
            # inside another channel polygon are never borrowed.
            outside_bank = near & ~inside_channel
            boundary_fallback = near & inside_selected
            if np.any(outside_bank):
                selected = np.flatnonzero(outside_bank)
                source_codes[endpoint_index] = 1
            elif np.any(boundary_fallback):
                selected = np.flatnonzero(boundary_fallback)
                source_codes[endpoint_index] = 2
            else:
                continue

            selected_values = data[rr[selected], cc[selected]].astype(float)
            values[endpoint_index] = float(
                np.nanquantile(selected_values, float(quantile))
            )
            distances[endpoint_index] = float(
                np.nanmin(
                    np.linalg.norm(
                        candidate_metric[selected]
                        - centerline_xy_metric[endpoint_index],
                        axis=1,
                    )
                )
            )
            candidate_counts[endpoint_index] = int(len(selected))

    return values, distances, candidate_counts, source_codes, int(len(groups))


def _prepare_local_channel_geometry(
    centerline: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    flows: gpd.GeoDataFrame,
    *,
    metric_crs: Any,
    outer_radius_m: float,
    raster_resolution_m: float,
):
    """Associate canonical flows/polygons and retain only local channel parts."""

    try:
        association = associate_flows_to_nhdarea(flows, polygons)
        preferred_zone_ids = centerline_zone_ids(centerline, association.flows)
        centerline_metric_xy = _transform_xy(
            np.column_stack(
                [
                    centerline.geometry.x.to_numpy(dtype=float),
                    centerline.geometry.y.to_numpy(dtype=float),
                ]
            ),
            source_crs=centerline.crs,
            target_crs=metric_crs,
            failure_reason="river_wse_centerline_metric_transform_failed",
        )
        polygon_parts = association.polygon_parts
        if centerline_metric_xy.size:
            local_contact_m = max(
                float(outer_radius_m), float(raster_resolution_m) * 2.0
            )
            local_footprint = box(
                float(np.nanmin(centerline_metric_xy[:, 0])),
                float(np.nanmin(centerline_metric_xy[:, 1])),
                float(np.nanmax(centerline_metric_xy[:, 0])),
                float(np.nanmax(centerline_metric_xy[:, 1])),
            ).buffer(local_contact_m, cap_style="square", join_style="mitre")
            polygon_parts = polygon_parts.loc[
                polygon_parts.geometry.intersects(local_footprint)
            ].copy()
        channel = polygon_parts.geometry.union_all()
    except (ProjError, ValueError, TypeError, RuntimeError) as exc:
        raise RuntimeError("river_wse_canonical_geometry_association_failed") from exc
    if channel is None or channel.is_empty or polygon_parts.empty:
        raise RuntimeError("river_wse_canonical_polygons_do_not_cover_centerline")
    return association, preferred_zone_ids, centerline_metric_xy, polygon_parts, channel


def _select_station_channel_components(
    centerline: gpd.GeoDataFrame,
    *,
    associated_flows: gpd.GeoDataFrame,
    polygon_parts: gpd.GeoDataFrame,
    preferred_zone_ids: np.ndarray,
    centerline_metric_xy: np.ndarray,
    snap_tolerance: np.ndarray,
) -> tuple[list[Any | None], dict[str, int]]:
    """Choose only channel polygons genuinely traversed by each station's edge."""

    part_geometries = tuple(polygon_parts.geometry)
    part_zone_ids = polygon_parts[ZONE_COLUMN].to_numpy(dtype=np.int32)
    part_areas = np.asarray([float(geometry.area) for geometry in part_geometries])
    part_tree = STRtree(part_geometries)
    part_index_by_zone = {
        int(zone_id): int(index) for index, zone_id in enumerate(part_zone_ids)
    }
    if "edge_id" not in associated_flows.columns or "edge_id" not in centerline.columns:
        raise RuntimeError(
            "river_wse_missing_canonical_edge_id_for_polygon_association"
        )
    flow_geometry_by_edge = {
        str(row.edge_id): cast(BaseGeometry | None, row.geometry)
        for row in associated_flows[["edge_id", "geometry"]].itertuples(index=False)
    }
    local_components: list[Any | None] = [None] * len(centerline)
    preferred_component_count = 0
    local_component_override_count = 0
    preferred_polygon_snap_count = 0
    missing_local_component_count = 0
    centerline_edge_ids = centerline["edge_id"].astype(str).to_numpy(dtype=object)
    for position, point_xy in enumerate(centerline_metric_xy):
        point = Point(float(point_xy[0]), float(point_xy[1]))
        edge_geometry = flow_geometry_by_edge.get(str(centerline_edge_ids[position]))
        if edge_geometry is None or edge_geometry.is_empty:
            missing_local_component_count += 1
            continue
        candidates = np.asarray(
            part_tree.query(point, predicate="intersects"), dtype=np.int64
        )
        traversed_candidates = np.asarray(
            [
                int(index)
                for index in candidates
                if edge_geometry.relate_pattern(
                    part_geometries[int(index)], "1********"
                )
            ],
            dtype=np.int64,
        )
        selected_index: int | None = None
        preferred_zone = int(preferred_zone_ids[position])
        if traversed_candidates.size:
            if preferred_zone > 0:
                preferred = traversed_candidates[
                    part_zone_ids[traversed_candidates] == preferred_zone
                ]
                if preferred.size:
                    selected_index = int(preferred[0])
                    preferred_component_count += 1
            if selected_index is None:
                selected_index = int(
                    traversed_candidates[
                        int(np.argmin(part_areas[traversed_candidates]))
                    ]
                )
                if preferred_zone > 0:
                    local_component_override_count += 1
        else:
            preferred_index = part_index_by_zone.get(preferred_zone)
            if preferred_index is not None:
                preferred_distance = float(
                    point.distance(part_geometries[preferred_index])
                )
                if preferred_distance <= float(snap_tolerance[position]):
                    selected_index = int(preferred_index)
                    preferred_component_count += 1
                    preferred_polygon_snap_count += 1
        if selected_index is None:
            missing_local_component_count += 1
            continue
        local_components[position] = part_geometries[selected_index]
    return local_components, {
        "centerline_preferred_polygon_used_count": int(preferred_component_count),
        "centerline_local_polygon_override_count": int(local_component_override_count),
        "centerline_preferred_polygon_snap_count": int(preferred_polygon_snap_count),
        "centerline_missing_local_polygon_count": int(missing_local_component_count),
    }


def _build_cross_section_endpoints(
    centerline_metric_xy: np.ndarray,
    tangents: np.ndarray,
    local_components: list[Any | None],
    snap_tolerance: np.ndarray,
) -> tuple[
    np.ndarray, list[int], np.ndarray, np.ndarray, tuple[Any, ...], dict[str, int]
]:
    """Construct valid channel-normal sections and their two bank endpoints."""

    cross_section_widths = np.full(len(centerline_metric_xy), np.nan, dtype=float)
    endpoint_positions: list[int] = []
    endpoint_xy: list[np.ndarray] = []
    endpoint_centerline_xy: list[np.ndarray] = []
    endpoint_components: list[Any] = []
    inside_count = snapped_count = valid_section_count = 0
    for position in range(len(centerline_metric_xy)):
        tangent = tangents[position]
        if not np.isfinite(tangent).all():
            continue
        component = local_components[position]
        if component is None or component.is_empty:
            continue
        section, selected_component, inside, snapped = _select_connected_cross_section(
            point_xy_metric=centerline_metric_xy[position],
            tangent=tangent,
            component=component,
            snap_tolerance_m=float(snap_tolerance[position]),
        )
        inside_count += int(inside)
        snapped_count += int(snapped)
        if section is None:
            continue
        endpoints = _cross_section_endpoints(section)
        if len(endpoints) != 2:
            continue
        valid_section_count += 1
        cross_section_widths[position] = float(section.length)
        for endpoint in endpoints:
            endpoint_positions.append(int(position))
            endpoint_xy.append(np.asarray(endpoint, dtype=float))
            endpoint_centerline_xy.append(
                np.asarray(centerline_metric_xy[position], dtype=float)
            )
            endpoint_components.append(selected_component)
    return (
        cross_section_widths,
        endpoint_positions,
        np.asarray(endpoint_xy, dtype=float).reshape((-1, 2)),
        np.asarray(endpoint_centerline_xy, dtype=float).reshape((-1, 2)),
        tuple(endpoint_components),
        {
            "centerline_inside_channel_polygon_count": int(inside_count),
            "centerline_snapped_to_channel_polygon_count": int(snapped_count),
            "cross_section_valid_count": int(valid_section_count),
        },
    )


def _aggregate_bank_endpoint_support(
    centerline_count: int,
    endpoint_positions: list[int],
    endpoint_values: np.ndarray,
    endpoint_distances: np.ndarray,
    endpoint_source_codes: np.ndarray,
    *,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Collapse two bank endpoints into one preferred station WSE support value."""

    support = np.full(centerline_count, np.nan, dtype=float)
    support_distance = np.full(centerline_count, np.nan, dtype=float)
    side_values_by_position: dict[int, list[tuple[float, float, int]]] = {}
    for endpoint_index, position in enumerate(endpoint_positions):
        value = endpoint_values[endpoint_index]
        source_code = int(endpoint_source_codes[endpoint_index])
        if not np.isfinite(value) or source_code == 0:
            continue
        side_values_by_position.setdefault(position, []).append(
            (float(value), float(endpoint_distances[endpoint_index]), source_code)
        )
    outside_count = fallback_count = two_sided_count = one_sided_count = 0
    for position, side_support in side_values_by_position.items():
        preferred = [item for item in side_support if item[2] == 1]
        selected_support = (
            preferred if preferred else [item for item in side_support if item[2] == 2]
        )
        if not selected_support:
            continue
        support[position] = float(
            np.nanquantile(
                np.asarray([item[0] for item in selected_support], dtype=float),
                float(quantile),
            )
        )
        support_distance[position] = float(
            np.nanmin(np.asarray([item[1] for item in selected_support], dtype=float))
        )
        outside_count += int(bool(preferred))
        fallback_count += int(not preferred)
        two_sided_count += int(len(selected_support) >= 2)
        one_sided_count += int(len(selected_support) < 2)
    return (
        support,
        support_distance,
        {
            "outside_bank_centerline_support_count": int(outside_count),
            "boundary_fallback_centerline_support_count": int(fallback_count),
            "two_sided_support_count": int(two_sided_count),
            "one_sided_support_count": int(one_sided_count),
        },
    )


def sample_channel_normal_bank_support(
    centerline: gpd.GeoDataFrame,
    measured_path: Path,
    *,
    network_gpkg_path: Path,
    outer_radius_m: float,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], gpd.GeoDataFrame | None]:
    """Sample canonical channel-normal bank evidence for each centerline station."""

    count = len(centerline)
    support = np.full(count, np.nan, dtype=float)
    support_distance = np.full(count, np.nan, dtype=float)
    cross_section_widths = np.full(count, np.nan, dtype=float)
    with rasterio.open(measured_path) as ds:
        try:
            metric_crs = require_projected_metre_crs(str(centerline.crs))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "river_wse_centerline_requires_projected_metre_crs"
            ) from exc
        raster_resolution_m = _window_resolution_m(ds, metric_crs=metric_crs)
        polygons = _read_canonical_polygons(Path(network_gpkg_path), metric_crs)
        flows = _read_canonical_flows(Path(network_gpkg_path), metric_crs)
        metadata: dict[str, Any] = {
            "support_source": "canonical_channel_normal_bank_measured_authoritative_outside_preferred",
            "polygon_count": int(len(polygons)),
            "centerline_record_count": int(count),
            "support_sample_point_count": int(count),
            "centerline_support_count": 0,
            "centerline_inside_channel_polygon_count": 0,
            "centerline_snapped_to_channel_polygon_count": 0,
            "cross_section_valid_count": 0,
            "two_sided_support_count": 0,
            "one_sided_support_count": 0,
            "candidate_cell_count": 0,
            "bank_raster_block_read_count": 0,
            "bank_edge_distance_m": None,
            "outside_bank_centerline_support_count": 0,
            "boundary_fallback_centerline_support_count": 0,
            "raster_resolution_m": float(raster_resolution_m),
        }
        if count == 0:
            metadata["support_source"] = "no_centerline_records"
            return support, support_distance, cross_section_widths, metadata, None

        (
            association,
            preferred_zone_ids,
            centerline_metric_xy,
            polygon_parts,
            channel,
        ) = _prepare_local_channel_geometry(
            centerline,
            polygons,
            flows,
            metric_crs=metric_crs,
            outer_radius_m=outer_radius_m,
            raster_resolution_m=raster_resolution_m,
        )
        metadata.update(
            {
                "polygon_count": int(len(polygon_parts)),
                "local_polygon_part_count": int(len(polygon_parts)),
                "flow_polygon_association_count": int(association.matched_flow_count),
                "flow_polygon_association_missing_count": int(
                    association.unmatched_flow_count
                ),
                "centerline_missing_preferred_polygon_association_count": int(
                    np.count_nonzero(preferred_zone_ids <= 0)
                ),
            }
        )
        tangents = _local_tangent_vectors(centerline, centerline_metric_xy)
        snap_tolerance = np.full(
            count,
            max(float(outer_radius_m), float(_WSE_BANK_SUPPORT_MIN_RADIUS_M)),
            dtype=float,
        )
        local_components, component_meta = _select_station_channel_components(
            centerline,
            associated_flows=association.flows,
            polygon_parts=polygon_parts,
            preferred_zone_ids=preferred_zone_ids,
            centerline_metric_xy=centerline_metric_xy,
            snap_tolerance=snap_tolerance,
        )
        metadata.update(component_meta)
        (
            cross_section_widths,
            endpoint_positions,
            endpoint_xy,
            endpoint_centerline_xy,
            endpoint_components,
            section_meta,
        ) = _build_cross_section_endpoints(
            centerline_metric_xy, tangents, local_components, snap_tolerance
        )
        metadata.update(section_meta)
        edge_distance_m = max(
            float(_WSE_BANK_EDGE_DISTANCE_M), float(raster_resolution_m) * 1.5
        )
        metadata["bank_edge_distance_m"] = float(edge_distance_m)
        (
            endpoint_values,
            endpoint_distances,
            endpoint_candidate_counts,
            endpoint_source_codes,
            block_reads,
        ) = _sample_bank_endpoints_by_block(
            ds=ds,
            endpoint_xy_metric=endpoint_xy,
            centerline_xy_metric=endpoint_centerline_xy,
            selected_components=endpoint_components,
            channel=channel,
            metric_crs=metric_crs,
            raster_resolution_m=raster_resolution_m,
            edge_distance_m=edge_distance_m,
            quantile=quantile,
        )
        support, support_distance, support_meta = _aggregate_bank_endpoint_support(
            count,
            endpoint_positions,
            endpoint_values,
            endpoint_distances,
            endpoint_source_codes,
            quantile=quantile,
        )
        metadata.update(support_meta)
        metadata.update(
            {
                "bank_raster_block_read_count": int(block_reads),
                "centerline_support_count": int(np.count_nonzero(np.isfinite(support))),
                "candidate_cell_count": int(np.sum(endpoint_candidate_counts)),
                "cross_section_width_m": _finite_stats(cross_section_widths),
                "support_distance_m": _finite_stats(support_distance),
            }
        )
        return (
            support,
            support_distance,
            cross_section_widths,
            metadata,
            association.flows,
        )


__all__ = ["sample_channel_normal_bank_support"]
