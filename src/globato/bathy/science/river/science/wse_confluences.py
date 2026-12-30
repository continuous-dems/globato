"""Network-parent continuity for independently fitted river WSE profiles."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd

from globato.bathy.science.river.science.topology import (
    mode_string,
    parent_by_profile_group,
    profile_group_depth,
)
from globato.utils import pava_non_decreasing


@dataclass(frozen=True)
class WSEConfluenceParameters:
    anchor_density_radius_m: float
    scaffold_transition_m: float


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), np.nan, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _text_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), None, dtype=object)
    return frame[column].astype(object).to_numpy(dtype=object)


def _junction_distance_for_positions(
    positions: np.ndarray,
    junction_id: str,
    *,
    downstream_id: np.ndarray,
    downstream_distance: np.ndarray,
    upstream_id: np.ndarray,
    upstream_distance: np.ndarray,
) -> np.ndarray:
    distance = np.full(len(positions), np.nan, dtype=float)
    for ids, values in (
        (downstream_id, downstream_distance),
        (upstream_id, upstream_distance),
    ):
        subset_ids = ids[positions]
        subset_values = values[positions]
        matches = np.asarray([str(value) == str(junction_id) for value in subset_ids])
        take = (
            matches
            & np.isfinite(subset_values)
            & (~np.isfinite(distance) | (subset_values < distance))
        )
        distance[take] = subset_values[take]
    return distance


def _station_spacing(station: np.ndarray) -> float:
    ordered = np.sort(np.unique(station[np.isfinite(station)]))
    return float(np.nanmedian(np.diff(ordered))) if ordered.size >= 2 else 0.0


def _median_width(positions: np.ndarray, channel_width: np.ndarray) -> float:
    subset = channel_width[positions]
    subset = subset[np.isfinite(subset) & (subset > 0.0)]
    return float(np.nanmedian(subset)) if subset.size else 0.0


def _transition_distance_m(
    parameters: WSEConfluenceParameters,
    station: np.ndarray,
    width: float,
) -> float:
    finite_station = station[np.isfinite(station)]
    station_range = (
        float(np.nanmax(finite_station) - np.nanmin(finite_station))
        if finite_station.size
        else 0.0
    )
    spacing = _station_spacing(station)
    floor = max(0.0, float(parameters.anchor_density_radius_m))
    cap = max(0.0, float(parameters.scaffold_transition_m))
    transition = max(floor, spacing * 5.0, float(width) * 4.0)
    if cap > 0.0:
        transition = min(transition, cap)
    if station_range > 0.0:
        transition = min(transition, station_range)
    return float(max(0.0, transition))


def _nearest_parent_value(
    positions: np.ndarray,
    junction_id: str,
    *,
    proxy: np.ndarray,
    station: np.ndarray,
    downstream_id: np.ndarray,
    downstream_distance: np.ndarray,
    upstream_id: np.ndarray,
    upstream_distance: np.ndarray,
) -> float | None:
    distance = _junction_distance_for_positions(
        positions,
        junction_id,
        downstream_id=downstream_id,
        downstream_distance=downstream_distance,
        upstream_id=upstream_id,
        upstream_distance=upstream_distance,
    )
    values = proxy[positions]
    finite = np.isfinite(values) & np.isfinite(distance)
    if not np.any(finite):
        return None
    minimum = float(np.nanmin(distance[finite]))
    radius = max(1.0e-6, _station_spacing(station[positions]) * 1.5)
    near = finite & (distance <= minimum + radius)
    return float(np.nanmedian(values[near]))


def apply_network_confluence_wse_continuity(
    out: gpd.GeoDataFrame,
    parameters: WSEConfluenceParameters,
) -> gpd.GeoDataFrame:
    """Condition tributary mouths to the fitted downstream parent WSE profile."""

    result = out.copy()
    groups, parent_by_group = parent_by_profile_group(result)

    proxy = _numeric_column(result, "wse_proxy_z_m").copy()
    station = _numeric_column(result, "station_downstream_m")
    direct_bank = np.isfinite(_numeric_column(result, "wse_support_z_m"))
    support_source = _text_column(result, "wse_profile_support_source")
    downstream_id = _text_column(result, "downstream_junction_id")
    upstream_id = _text_column(result, "upstream_junction_id")
    downstream_distance = _numeric_column(result, "distance_to_downstream_junction_m")
    upstream_distance = _numeric_column(result, "distance_to_upstream_junction_m")
    channel_width = _numeric_column(result, "channel_width_m")
    source_levelpath = _text_column(
        result,
        "source_levelpath_id"
        if "source_levelpath_id" in result.columns
        else "levelpath_id",
    )

    junction_out = np.full(len(result), None, dtype=object)
    parent_levelpath_out = np.full(len(result), None, dtype=object)
    target_out = np.full(len(result), np.nan, dtype=float)
    transition_out = np.full(len(result), np.nan, dtype=float)
    adjustment_out = np.zeros(len(result), dtype=float)
    status_out = np.full(
        len(result), "not_applicable_no_downstream_parent", dtype=object
    )

    child_keys = [key for key, parent in parent_by_group.items() if parent is not None]
    ordered_groups = sorted(
        child_keys,
        key=lambda key: (profile_group_depth(key, parent_by_group), key),
    )
    for key in ordered_groups:
        parent_key = parent_by_group[key]
        if parent_key is None:
            continue
        child_positions = groups[key]
        parent_positions = groups[parent_key]
        order = np.argsort(station[child_positions], kind="stable")
        child_positions = child_positions[order]

        junction_id = mode_string(downstream_id[child_positions])
        if junction_id is None:
            status_out[child_positions] = "not_applied_missing_junction_identity"
            continue
        parent_target = _nearest_parent_value(
            parent_positions,
            junction_id,
            proxy=proxy,
            station=station,
            downstream_id=downstream_id,
            downstream_distance=downstream_distance,
            upstream_id=upstream_id,
            upstream_distance=upstream_distance,
        )
        child_distance = _junction_distance_for_positions(
            child_positions,
            junction_id,
            downstream_id=downstream_id,
            downstream_distance=downstream_distance,
            upstream_id=upstream_id,
            upstream_distance=upstream_distance,
        )
        child_values = proxy[child_positions].copy()
        finite_child = np.isfinite(child_values) & np.isfinite(child_distance)
        if parent_target is None or not np.any(finite_child):
            status_out[child_positions] = (
                "not_applied_missing_parent_or_child_junction_profile"
            )
            continue

        mouth_position = int(
            np.nanargmin(np.where(finite_child, child_distance, np.nan))
        )
        transition = _transition_distance_m(
            parameters,
            station[child_positions],
            _median_width(child_positions, channel_width),
        )
        if not np.isfinite(transition) or transition <= 0.0:
            status_out[child_positions] = "not_applied_zero_transition_distance"
            continue

        weights = np.clip(1.0 - child_distance / transition, 0.0, 1.0)
        weights[~np.isfinite(weights)] = 0.0
        spacing = _station_spacing(station[child_positions])
        mouth_radius = max(
            1.0e-6,
            spacing * 1.5,
            _median_width(child_positions, channel_width),
        )
        away_from_mouth = child_distance > mouth_radius
        weights[direct_bank[child_positions] & away_from_mouth] *= 0.25
        centerline_reference = np.asarray(
            [
                str(value) == "canonical_measured_centerline_reference"
                for value in support_source[child_positions]
            ],
            dtype=bool,
        )
        weights[centerline_reference & away_from_mouth] *= 0.50

        delta = float(parent_target - child_values[mouth_position])
        adjusted = child_values + delta * weights
        adjusted[mouth_position] = float(parent_target)
        if delta > 0.0:
            adjusted[: mouth_position + 1] = np.maximum(
                adjusted[: mouth_position + 1], float(parent_target)
            )

        finite = np.isfinite(adjusted)
        if np.count_nonzero(finite) >= 2:
            finite_positions = np.flatnonzero(finite)
            ordered_values = -pava_non_decreasing(-adjusted[finite_positions])
            adjusted[finite_positions] = ordered_values
            finite_mouth = int(np.where(finite_positions == mouth_position)[0][0])
            ordered_values[finite_mouth] = float(parent_target)
            for i in range(finite_mouth - 1, -1, -1):
                if ordered_values[i] < ordered_values[i + 1]:
                    ordered_values[i] = ordered_values[i + 1]
            for i in range(finite_mouth + 1, len(ordered_values)):
                if ordered_values[i] > ordered_values[i - 1]:
                    ordered_values[i] = ordered_values[i - 1]
            adjusted[finite_positions] = ordered_values

        adjustment = adjusted - child_values
        proxy[child_positions] = adjusted
        junction_out[child_positions] = str(junction_id)
        parent_levelpath_out[child_positions] = mode_string(
            source_levelpath[parent_positions]
        )
        target_out[child_positions] = float(parent_target)
        transition_out[child_positions] = float(transition)
        adjustment_out[child_positions] = adjustment
        status_out[child_positions] = "applied_network_parent_profile"

    result["wse_proxy_z_m"] = proxy
    result["wse_profile_z_m"] = proxy
    result["wse_valid"] = np.isfinite(proxy)
    result["wse_confluence_junction_id"] = junction_out
    result["wse_confluence_parent_levelpath_id"] = parent_levelpath_out
    result["wse_confluence_target_z_m"] = target_out
    result["wse_confluence_transition_m"] = transition_out
    result["wse_confluence_adjustment_m"] = adjustment_out
    result["wse_confluence_status"] = status_out
    return result


__all__ = [
    "WSEConfluenceParameters",
    "apply_network_confluence_wse_continuity",
]
