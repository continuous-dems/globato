"""Canonical network-confluence continuity for river bed profiles.

The kernel receives only the two transition controls it uses. It has no
workflow context, cache, publication, or raster I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from globato.bathy.science.river.science.backbone_profiles import (
    is_observed_anchor_support,
)
from globato.bathy.science.river.science.topology import (
    junction_distance,
    mode_string,
    parent_by_profile_group,
    profile_group_depth,
)

_BACKBONE_MAX_DOWNSTREAM_RISE_PER_STEP_M = 0.25


@dataclass(frozen=True)
class BackboneConfluenceParameters:
    anchor_density_radius_m: float
    scaffold_transition_m: float


def _nearest_bed_at_junction(
    frame: pd.DataFrame,
    *,
    junction_id: str,
) -> tuple[float | None, int, float | None]:
    values = pd.to_numeric(frame.get("bed_backbone_z_m"), errors="coerce").to_numpy(
        dtype=float
    )
    distance = junction_distance(frame, junction_id)
    finite = np.isfinite(values) & np.isfinite(distance)
    if not np.any(finite):
        return None, 0, None
    minimum = float(np.nanmin(distance[finite]))
    station = pd.to_numeric(
        frame.get("station_downstream_m"), errors="coerce"
    ).to_numpy(dtype=float)
    ordered = np.sort(np.unique(station[np.isfinite(station)]))
    spacing = float(np.nanmedian(np.diff(ordered))) if ordered.size >= 2 else 0.0
    near = finite & (distance <= minimum + max(1.0e-6, spacing * 1.5))
    return float(np.nanmedian(values[near])), int(np.count_nonzero(near)), minimum


def _bed_profile_roughness(frame: pd.DataFrame) -> float:
    station = pd.to_numeric(
        frame.get("station_downstream_m"), errors="coerce"
    ).to_numpy(dtype=float)
    values = pd.to_numeric(frame.get("bed_backbone_z_m"), errors="coerce").to_numpy(
        dtype=float
    )
    finite = np.isfinite(station) & np.isfinite(values)
    if np.count_nonzero(finite) < 2:
        return 0.0
    order = np.argsort(station[finite], kind="mergesort")
    diffs = np.abs(np.diff(values[finite][order]))
    diffs = diffs[np.isfinite(diffs)]
    return float(np.nanmedian(diffs)) if diffs.size else 0.0


def _bed_transition_distance_m(
    parameters: BackboneConfluenceParameters, frame: pd.DataFrame
) -> float:
    station = pd.to_numeric(
        frame.get("station_downstream_m"), errors="coerce"
    ).to_numpy(dtype=float)
    finite_station = station[np.isfinite(station)]
    station_range = (
        float(np.nanmax(finite_station) - np.nanmin(finite_station))
        if finite_station.size
        else 0.0
    )
    ordered = np.sort(np.unique(finite_station))
    spacing = float(np.nanmedian(np.diff(ordered))) if ordered.size >= 2 else 0.0
    width_values = (
        pd.to_numeric(frame["channel_width_m"], errors="coerce").to_numpy(dtype=float)
        if "channel_width_m" in frame.columns
        else np.full(len(frame), np.nan, dtype=float)
    )
    width_values = width_values[np.isfinite(width_values) & (width_values > 0.0)]
    width = float(np.nanmedian(width_values)) if width_values.size else 0.0
    floor = max(0.0, float(parameters.anchor_density_radius_m))
    cap = max(0.0, float(parameters.scaffold_transition_m))
    transition = max(floor, spacing * 5.0, width * 2.0)
    if cap > 0.0:
        transition = min(transition, cap)
    if station_range > 0.0:
        transition = min(transition, station_range)
    return float(max(0.0, transition))


def apply_network_confluence_bed_continuity(
    merged: gpd.GeoDataFrame,
    parameters: BackboneConfluenceParameters,
) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]]]:
    """Reduce unsupported bed steps at canonical confluences.

    Bed profiles remain WSE-minus-offset products.  This local correction only
    acts when a tributary mouth has an unsupported discontinuity larger than the
    nearby profile roughness.  Observed-offset anchors are never moved.
    """
    result = merged.copy()
    result["junction_id"] = None
    result["junction_parent_levelpath_id"] = None
    result["junction_gap_before_m"] = np.nan
    result["junction_gap_after_m"] = np.nan
    result["junction_transition_m"] = np.nan
    result["junction_adjustment_m"] = 0.0
    result["junction_support_class"] = "not_applicable_no_downstream_parent"

    groups, parent_by_group = parent_by_profile_group(result)

    summaries: list[dict[str, Any]] = []
    for key in sorted(
        groups, key=lambda value: (profile_group_depth(value, parent_by_group), value)
    ):
        parent_key = parent_by_group.get(key)
        if parent_key is None:
            continue
        child = (
            result.iloc[groups[key]]
            .copy()
            .sort_values("station_downstream_m", kind="mergesort")
        )
        parent = result.iloc[groups[parent_key]].copy()
        junction_id = mode_string(
            child.get("downstream_junction_id", pd.Series(dtype=object))
        )
        parent_levelpath = mode_string(
            parent.get(
                "source_levelpath_id",
                parent.get("levelpath_id", pd.Series(dtype=object)),
            )
        )
        summary: dict[str, Any] = {
            "group_key": key,
            "parent_group_key": parent_key,
            "junction_id": junction_id,
            "status": "not_applied",
        }
        if junction_id is None:
            result.loc[child.index, "junction_support_class"] = (
                "not_applied_missing_junction_identity"
            )
            summary["status"] = "not_applied_missing_junction_identity"
            summaries.append(summary)
            continue
        parent_bed, parent_count, parent_min_distance = _nearest_bed_at_junction(
            parent, junction_id=junction_id
        )
        child_values = pd.to_numeric(
            child.get("bed_backbone_z_m"), errors="coerce"
        ).to_numpy(dtype=float)
        child_distance = junction_distance(child, junction_id)
        finite_child = np.isfinite(child_values) & np.isfinite(child_distance)
        if parent_bed is None or not np.any(finite_child):
            status = "not_applied_missing_parent_or_child_junction_profile"
            result.loc[child.index, "junction_support_class"] = status
            summary["status"] = status
            summaries.append(summary)
            continue
        mouth_position = int(
            np.nanargmin(np.where(finite_child, child_distance, np.nan))
        )
        child_mouth = float(child_values[mouth_position])
        support = (
            child.get("offset_support_class", pd.Series("", index=child.index))
            .astype(str)
            .to_numpy(dtype=object)
        )
        observed = np.asarray(
            [is_observed_anchor_support(value) for value in support], dtype=bool
        )
        gap_before = float(child_mouth - parent_bed)
        roughness = max(_bed_profile_roughness(child), _bed_profile_roughness(parent))
        allowed_gap = max(
            float(_BACKBONE_MAX_DOWNSTREAM_RISE_PER_STEP_M), 3.0 * float(roughness)
        )
        result.loc[child.index, "junction_id"] = str(junction_id)
        result.loc[child.index, "junction_parent_levelpath_id"] = parent_levelpath
        result.loc[child.index, "junction_gap_before_m"] = gap_before
        if observed[mouth_position]:
            result.loc[child.index, "junction_gap_after_m"] = gap_before
            result.loc[child.index, "junction_support_class"] = (
                "observed_mouth_anchor_preserved"
            )
            summary.update(
                {
                    "status": "observed_mouth_anchor_preserved",
                    "parent_bed_z_m": float(parent_bed),
                    "child_mouth_bed_z_m": child_mouth,
                    "gap_before_m": gap_before,
                    "gap_after_m": gap_before,
                    "allowed_local_gap_m": float(allowed_gap),
                    "parent_junction_point_count": int(parent_count),
                    "parent_minimum_junction_distance_m": parent_min_distance,
                }
            )
            summaries.append(summary)
            continue
        if abs(gap_before) <= allowed_gap:
            result.loc[child.index, "junction_gap_after_m"] = gap_before
            result.loc[child.index, "junction_support_class"] = (
                "within_local_profile_roughness"
            )
            summary.update(
                {
                    "status": "within_local_profile_roughness",
                    "gap_before_m": gap_before,
                    "gap_after_m": gap_before,
                    "allowed_local_gap_m": float(allowed_gap),
                }
            )
            summaries.append(summary)
            continue
        transition = _bed_transition_distance_m(parameters, child)
        if transition <= 0.0:
            result.loc[child.index, "junction_gap_after_m"] = gap_before
            result.loc[child.index, "junction_support_class"] = (
                "not_applied_zero_transition_distance"
            )
            summary["status"] = "not_applied_zero_transition_distance"
            summaries.append(summary)
            continue
        desired_mouth = float(parent_bed + np.sign(gap_before) * allowed_gap)
        delta = float(desired_mouth - child_mouth)
        weights = np.clip(1.0 - (child_distance / transition), 0.0, 1.0)
        weights[~np.isfinite(weights)] = 0.0
        weights[observed] = 0.0
        weights[mouth_position] = 1.0
        adjusted = child_values + delta * weights
        adjusted[observed] = child_values[observed]
        adjustment = adjusted - child_values
        gap_after = float(adjusted[mouth_position] - parent_bed)
        result.loc[child.index, "bed_backbone_z_m"] = adjusted
        result.loc[child.index, "junction_gap_after_m"] = gap_after
        result.loc[child.index, "junction_transition_m"] = float(transition)
        result.loc[child.index, "junction_adjustment_m"] = adjustment
        result.loc[child.index, "junction_support_class"] = (
            "unsupported_mouth_step_reduced"
        )
        summary.update(
            {
                "status": "unsupported_mouth_step_reduced",
                "parent_bed_z_m": float(parent_bed),
                "child_mouth_before_z_m": child_mouth,
                "child_mouth_after_z_m": float(adjusted[mouth_position]),
                "gap_before_m": gap_before,
                "gap_after_m": gap_after,
                "allowed_local_gap_m": float(allowed_gap),
                "transition_m": float(transition),
                "adjusted_point_count": int(
                    np.count_nonzero(np.abs(adjustment) > 1.0e-9)
                ),
                "max_abs_adjustment_m": float(np.nanmax(np.abs(adjustment)))
                if np.isfinite(adjustment).any()
                else 0.0,
                "observed_anchor_adjusted_count": int(
                    np.count_nonzero(observed & (np.abs(adjustment) > 1.0e-9))
                ),
                "parent_junction_point_count": int(parent_count),
                "parent_minimum_junction_distance_m": parent_min_distance,
            }
        )
        summaries.append(summary)
    return result, summaries


__all__ = [
    "BackboneConfluenceParameters",
    "apply_network_confluence_bed_continuity",
]
