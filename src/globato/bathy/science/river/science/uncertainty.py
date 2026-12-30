"""Advisory river confidence and screening uncertainty on the canonical network."""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
import pandas as pd

from globato.bathy.science.river.science.topology import (
    canonical_downstream_station,
    profile_group_key,
)

_FULL_SUPPORT_RADIUS_M = 200.0
_ZERO_SUPPORT_DISTANCE_M = 800.0
_FULL_SUPPORT_CHANNEL_WIDTHS = 4.0
_ZERO_SUPPORT_CHANNEL_WIDTHS = 16.0
_MINIMUM_WIDTH_LIMITED_FULL_RADIUS_M = 25.0
_WSE_DIRECTION_FULL_SUPPORT_THRESHOLD = 0.25
_UNMEASURED_HYDRAULIC_SCAFFOLD_LOCAL_CONFIDENCE = 0.15
_DIRECTION_OPTIONAL_SUPPORT_CLASSES = frozenset(
    {
        "observed_offset",
        "observed_offset_supported",
        "interpolated_between_observed_offsets",
    }
)

_CONFIDENCE_FACTOR = {
    "high": 1.0,
    "medium": 0.80,
    "low_medium": 0.50,
    "low": 0.25,
}

_SUPPORT_CLASS_FACTOR = {
    "observed_offset": 1.0,
    "observed_offset_supported": 1.0,
    "interpolated_between_observed_offsets": 0.85,
    "near_observed_offset_supported": 0.45,
    "one_sided_extrapolation": 0.45,
    "low_support_scaffolded": 0.15,
    "hydraulic_geometry_unmeasured": 1.0,
}


def _smooth_taper(
    distance_m: np.ndarray,
    *,
    full_weight_radius_m: float | np.ndarray,
    zero_weight_distance_m: float | np.ndarray,
) -> np.ndarray:
    """Return one near support and zero at/beyond the local support limit."""

    distance = np.asarray(distance_m, dtype=float)
    full_radius = np.broadcast_to(
        np.asarray(full_weight_radius_m, dtype=float), distance.shape
    ).copy()
    zero_distance = np.broadcast_to(
        np.asarray(zero_weight_distance_m, dtype=float), distance.shape
    ).copy()
    full_radius = np.maximum(0.0, full_radius)
    zero_distance = np.maximum(full_radius + 1.0e-6, zero_distance)
    out = np.zeros(distance.shape, dtype=float)
    finite = np.isfinite(distance) & (distance >= 0.0)
    out[finite & (distance <= full_radius)] = 1.0
    transition = finite & (distance > full_radius) & (distance < zero_distance)
    if np.any(transition):
        x = (distance[transition] - full_radius[transition]) / (
            zero_distance[transition] - full_radius[transition]
        )
        # Reversed smoothstep: continuous first derivative at both limits.
        out[transition] = 1.0 - (x * x * (3.0 - 2.0 * x))
    return np.clip(out, 0.0, 1.0)


def _local_support_distances(
    frame: pd.DataFrame,
    *,
    full_weight_radius_m: float,
    zero_weight_distance_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return conservative width-aware along-channel support distances.

    The configured distances remain upper bounds.  Local channel width may
    shorten their reach in narrow channels so that the same absolute distance
    does not span tens of channel widths in a tributary.  Missing widths retain
    the configured behavior.
    """

    n = int(len(frame))
    width = (
        pd.to_numeric(frame["channel_width_m"], errors="coerce").to_numpy(dtype=float)
        if "channel_width_m" in frame.columns
        else np.full(n, np.nan, dtype=float)
    )

    full_default = max(0.0, float(full_weight_radius_m))
    zero_default = max(full_default + 1.0e-6, float(zero_weight_distance_m))
    full = np.full(n, full_default, dtype=float)
    zero = np.full(n, zero_default, dtype=float)
    valid_width = np.isfinite(width) & (width > 0.0)
    if np.any(valid_width):
        # Four and sixteen channel widths are conservative starting scales.
        # They only shorten the configured maxima; they never expand support.
        full[valid_width] = np.minimum(
            full_default,
            np.maximum(
                _MINIMUM_WIDTH_LIMITED_FULL_RADIUS_M,
                _FULL_SUPPORT_CHANNEL_WIDTHS * width[valid_width],
            ),
        )
        zero[valid_width] = np.minimum(
            zero_default,
            np.maximum(
                full[valid_width] + 1.0,
                _ZERO_SUPPORT_CHANNEL_WIDTHS * width[valid_width],
            ),
        )
    return full, zero, valid_width


def _nearest_anchor_distances(
    frame: pd.DataFrame,
    *,
    anchor_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return component-local along-network distances to measured anchors."""

    anchor_mask = np.asarray(anchor_mask, dtype=bool)
    nearest = np.full(len(frame), np.nan, dtype=float)
    upstream = np.full(len(frame), np.nan, dtype=float)
    downstream = np.full(len(frame), np.nan, dtype=float)
    group_key = profile_group_key(frame)
    for key, indexes in group_key.groupby(group_key).groups.items():
        group = frame.loc[list(indexes)]
        positions = frame.index.get_indexer(pd.Index(indexes))
        group_station = canonical_downstream_station(group, group_key=str(key))
        anchors = np.unique(group_station[anchor_mask[positions]])
        if anchors.size == 0:
            continue
        anchors.sort()
        for local_position, value in enumerate(group_station):
            if not np.isfinite(value):
                continue
            insertion = int(np.searchsorted(anchors, value, side="left"))
            candidates: list[float] = []
            if insertion > 0:
                up_value = float(anchors[insertion - 1])
                upstream[positions[local_position]] = float(value - up_value)
                candidates.append(abs(float(value - up_value)))
            if insertion < anchors.size:
                down_value = float(anchors[insertion])
                downstream[positions[local_position]] = float(down_value - value)
                candidates.append(abs(float(down_value - value)))
            if insertion < anchors.size and np.isclose(
                float(anchors[insertion]), float(value), atol=1.0e-9
            ):
                upstream[positions[local_position]] = 0.0
                downstream[positions[local_position]] = 0.0
                nearest[positions[local_position]] = 0.0
            elif candidates:
                nearest[positions[local_position]] = float(min(candidates))
    return nearest, upstream, downstream


def _unique_station_values(
    station: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(station) & np.isfinite(values)
    if not np.any(finite):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    table = pd.DataFrame({"station": station[finite], "value": values[finite]})
    grouped = table.groupby("station", sort=True, as_index=False)["value"].median()
    return grouped["station"].to_numpy(dtype=float), grouped["value"].to_numpy(
        dtype=float
    )


def _interpolate_with_linear_edges(
    x: float,
    station: np.ndarray,
    values: np.ndarray,
) -> float:
    """Interpolate internally and linearly extrapolate from the nearest pair."""

    station = np.asarray(station, dtype=float)
    values = np.asarray(values, dtype=float)
    if station.size < 2:
        return float("nan")
    if x < station[0]:
        denominator = float(station[1] - station[0])
        if abs(denominator) <= 1.0e-12:
            return float(values[0])
        slope = float((values[1] - values[0]) / denominator)
        return float(values[0] + slope * (x - station[0]))
    if x > station[-1]:
        denominator = float(station[-1] - station[-2])
        if abs(denominator) <= 1.0e-12:
            return float(values[-1])
        slope = float((values[-1] - values[-2]) / denominator)
        return float(values[-1] + slope * (x - station[-1]))
    return float(np.interp(x, station, values))


def _leave_one_anchor_out_uncertainty(
    frame: pd.DataFrame,
    *,
    anchor_mask: np.ndarray,
    anchor_values: np.ndarray,
    nearest_distance_m: np.ndarray,
    minimum_error_floor_m: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Estimate a bounded empirical error envelope from independent anchors.

    This is a screening uncertainty, not a calibrated interval.  At least three
    unique anchors are required so each anchor can be predicted without using
    itself.  Error growth is tied to along-network distance from measured
    support and capped at five times the leave-one-anchor-out median error.
    """

    anchor_values = np.asarray(anchor_values, dtype=float)
    anchor_mask = np.asarray(anchor_mask, dtype=bool) & np.isfinite(anchor_values)
    nearest_distance_m = np.asarray(nearest_distance_m, dtype=float)
    uncertainty = np.full(len(frame), np.nan, dtype=float)
    method = np.full(
        len(frame), "unavailable_insufficient_independent_anchors", dtype=object
    )
    summaries: list[dict[str, Any]] = []
    group_key = profile_group_key(frame)
    for key, indexes in group_key.groupby(group_key).groups.items():
        group = frame.loc[list(indexes)]
        positions = frame.index.get_indexer(pd.Index(indexes))
        group_station = canonical_downstream_station(group, group_key=str(key))
        anchor_station, values = _unique_station_values(
            group_station[anchor_mask[positions]],
            anchor_values[positions][anchor_mask[positions]],
        )
        summary: dict[str, Any] = {
            "group_key": str(key),
            "unique_anchor_count": int(anchor_station.size),
            "method": "unavailable_insufficient_independent_anchors",
            "median_leave_one_anchor_out_error_m": None,
            "median_anchor_spacing_m": None,
        }
        if anchor_station.size < 3:
            summaries.append(summary)
            continue
        errors: list[float] = []
        nearest_other_distances: list[float] = []
        for anchor_index in range(anchor_station.size):
            if anchor_index == 0:
                pair = np.asarray([1, 2], dtype=int)
            elif anchor_index == anchor_station.size - 1:
                pair = np.asarray(
                    [anchor_station.size - 3, anchor_station.size - 2], dtype=int
                )
            else:
                pair = np.asarray([anchor_index - 1, anchor_index + 1], dtype=int)
            predicted = _interpolate_with_linear_edges(
                float(anchor_station[anchor_index]),
                anchor_station[pair],
                values[pair],
            )
            errors.append(abs(float(values[anchor_index] - predicted)))
            nearest_other_distances.append(
                float(
                    np.min(np.abs(anchor_station[pair] - anchor_station[anchor_index]))
                )
            )
        finite_errors = np.asarray(errors, dtype=float)
        finite_errors = finite_errors[np.isfinite(finite_errors)]
        finite_spacing = np.asarray(nearest_other_distances, dtype=float)
        finite_spacing = finite_spacing[
            np.isfinite(finite_spacing) & (finite_spacing > 0.0)
        ]
        if finite_errors.size == 0 or finite_spacing.size == 0:
            summaries.append(summary)
            continue
        base_error = float(
            max(float(minimum_error_floor_m), np.nanmedian(finite_errors))
        )
        spacing = float(max(1.0, np.nanmedian(finite_spacing)))
        group_distance = nearest_distance_m[positions]
        growth = np.clip(
            np.where(np.isfinite(group_distance), group_distance / spacing, np.nan),
            0.0,
            4.0,
        )
        group_uncertainty = base_error * (1.0 + growth)
        valid = np.isfinite(group_uncertainty)
        uncertainty[positions[valid]] = group_uncertainty[valid]
        method[positions[valid]] = (
            "empirical_leave_one_anchor_out_plus_network_distance"
        )
        summary.update(
            {
                "method": "empirical_leave_one_anchor_out_plus_network_distance",
                "median_leave_one_anchor_out_error_m": base_error,
                "median_anchor_spacing_m": spacing,
                "maximum_distance_multiplier": 5.0,
            }
        )
        summaries.append(summary)
    return uncertainty, method, summaries


_Frame = TypeVar("_Frame", bound=pd.DataFrame)


def attach_river_backbone_uncertainty(
    frame: _Frame,
) -> tuple[_Frame, dict[str, Any]]:
    """Attach advisory network-distance uncertainty to the centerline backbone."""

    out = frame.copy()
    wse_support = pd.to_numeric(
        out.get("wse_support_z_m", pd.Series(np.nan, index=out.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    profile_support = pd.to_numeric(
        out.get("wse_profile_support_z_m", pd.Series(np.nan, index=out.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    profile_source = (
        out.get("wse_profile_support_source", pd.Series("", index=out.index))
        .astype(str)
        .to_numpy(dtype=object)
    )
    measured_centerline_reference = np.isfinite(profile_support) & (
        profile_source == "canonical_measured_centerline_reference"
    )
    wse_anchor_mask = np.isfinite(wse_support) | measured_centerline_reference
    wse_anchor_values = np.where(np.isfinite(wse_support), wse_support, profile_support)
    wse_nearest, wse_upstream, wse_downstream = _nearest_anchor_distances(
        out, anchor_mask=wse_anchor_mask
    )

    observed_offset = pd.to_numeric(
        out.get("observed_offset_m", pd.Series(np.nan, index=out.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    anchor_weight = (
        pd.to_numeric(
            out.get("offset_anchor_weight", pd.Series(0.0, index=out.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
        .to_numpy(dtype=float)
    )
    offset_anchor_mask = np.isfinite(observed_offset) & (anchor_weight >= 0.75)
    offset_nearest, offset_upstream, offset_downstream = _nearest_anchor_distances(
        out, anchor_mask=offset_anchor_mask
    )

    wse_uncertainty, wse_method, wse_groups = _leave_one_anchor_out_uncertainty(
        out,
        anchor_mask=wse_anchor_mask,
        anchor_values=wse_anchor_values,
        nearest_distance_m=wse_nearest,
        minimum_error_floor_m=0.05,
    )
    offset_uncertainty, offset_method, offset_groups = (
        _leave_one_anchor_out_uncertainty(
            out,
            anchor_mask=offset_anchor_mask,
            anchor_values=observed_offset,
            nearest_distance_m=offset_nearest,
            minimum_error_floor_m=0.10,
        )
    )

    confluence_adjustment = np.abs(
        pd.to_numeric(
            out.get("wse_confluence_adjustment_m", pd.Series(0.0, index=out.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    bed_adjustment = np.abs(
        pd.to_numeric(
            out.get("bed_backbone_adjustment_m", pd.Series(0.0, index=out.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    adjustment_uncertainty = np.sqrt(confluence_adjustment**2 + bed_adjustment**2)
    metric_available = np.isfinite(wse_uncertainty) & np.isfinite(offset_uncertainty)
    total = np.full(len(out), np.nan, dtype=float)
    total[metric_available] = np.sqrt(
        wse_uncertainty[metric_available] ** 2
        + offset_uncertainty[metric_available] ** 2
        + adjustment_uncertainty[metric_available] ** 2
    )
    status = np.full(len(out), "unknown_insufficient_independent_support", dtype=object)
    status[metric_available] = "empirical_network_distance_screening_estimate"

    out["distance_to_nearest_wse_anchor_m"] = wse_nearest
    out["upstream_wse_anchor_distance_m"] = wse_upstream
    out["downstream_wse_anchor_distance_m"] = wse_downstream
    out["distance_to_nearest_observed_offset_m"] = np.where(
        np.isfinite(offset_nearest),
        offset_nearest,
        pd.to_numeric(
            out.get(
                "distance_to_nearest_observed_offset_m",
                pd.Series(np.nan, index=out.index),
            ),
            errors="coerce",
        ).to_numpy(dtype=float),
    )
    out["upstream_observed_offset_distance_m"] = np.where(
        np.isfinite(offset_upstream),
        offset_upstream,
        pd.to_numeric(
            out.get(
                "upstream_observed_offset_distance_m",
                pd.Series(np.nan, index=out.index),
            ),
            errors="coerce",
        ).to_numpy(dtype=float),
    )
    out["downstream_observed_offset_distance_m"] = np.where(
        np.isfinite(offset_downstream),
        offset_downstream,
        pd.to_numeric(
            out.get(
                "downstream_observed_offset_distance_m",
                pd.Series(np.nan, index=out.index),
            ),
            errors="coerce",
        ).to_numpy(dtype=float),
    )
    out["wse_profile_uncertainty_m"] = wse_uncertainty
    out["wse_uncertainty_method"] = wse_method
    out["offset_profile_uncertainty_m"] = offset_uncertainty
    out["offset_uncertainty_method"] = offset_method
    out["profile_adjustment_uncertainty_m"] = adjustment_uncertainty
    out["river_surface_uncertainty_m"] = total
    out["river_uncertainty_status"] = status

    finite_total = total[np.isfinite(total)]
    summary = {
        "method": "quadrature_of_empirical_wse_offset_leave_one_anchor_out_and_profile_adjustment",
        "interpretation": "advisory_screening_uncertainty_not_calibrated_prediction_interval",
        "metric_uncertainty_point_count": int(finite_total.size),
        "unknown_uncertainty_point_count": int(np.count_nonzero(~np.isfinite(total))),
        "median_uncertainty_m": float(np.nanmedian(finite_total))
        if finite_total.size
        else None,
        "p95_uncertainty_m": float(np.nanpercentile(finite_total, 95.0))
        if finite_total.size
        else None,
        "maximum_uncertainty_m": float(np.nanmax(finite_total))
        if finite_total.size
        else None,
        "wse_groups": wse_groups,
        "offset_groups": offset_groups,
    }
    return out, summary


def _river_backbone_support_components(
    frame: pd.DataFrame,
    *,
    full_weight_radius_m: float,
    zero_weight_distance_m: float,
) -> dict[str, np.ndarray]:
    """Return separate WSE, bed-offset, confluence, and combined confidence."""

    n = int(len(frame))
    if n == 0:
        empty_float = np.asarray([], dtype=np.float32)
        return {
            "wse": empty_float,
            "offset": empty_float,
            "confluence": empty_float,
            "combined": empty_float,
            "reason": np.asarray([], dtype=object),
        }

    local_full, local_zero, width_limited = _local_support_distances(
        frame,
        full_weight_radius_m=full_weight_radius_m,
        zero_weight_distance_m=zero_weight_distance_m,
    )

    offset_nearest = pd.to_numeric(
        frame.get(
            "distance_to_nearest_observed_offset_m",
            pd.Series(np.nan, index=frame.index),
        ),
        errors="coerce",
    ).to_numpy(dtype=float)
    offset_distance_factor = _smooth_taper(
        offset_nearest,
        full_weight_radius_m=local_full,
        zero_weight_distance_m=local_zero,
    )
    offset_confidence = (
        frame.get("offset_confidence", pd.Series("unknown", index=frame.index))
        .astype(str)
        .str.lower()
    )
    offset_confidence_factor = (
        offset_confidence.map(_CONFIDENCE_FACTOR).fillna(0.0).to_numpy(dtype=float)
    )
    source = frame.get("offset_source", pd.Series("", index=frame.index)).astype(str)
    support_class = frame.get(
        "offset_support_class", pd.Series("", index=frame.index)
    ).astype(str)
    support_factor = (
        support_class.map(_SUPPORT_CLASS_FACTOR).fillna(0.0).to_numpy(dtype=float)
    )

    direction_raw = pd.to_numeric(
        frame.get("wse_direction_confidence", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    direction_available = np.isfinite(direction_raw)
    direction_factor = np.ones(n, dtype=float)
    direction_threshold = float(_WSE_DIRECTION_FULL_SUPPORT_THRESHOLD)
    direction_factor[direction_available] = np.clip(
        direction_raw[direction_available] / direction_threshold, 0.0, 1.0
    )
    direction_optional_support = support_class.isin(
        set(_DIRECTION_OPTIONAL_SUPPORT_CLASSES)
    ).to_numpy(dtype=bool)
    effective_direction_factor = direction_factor.copy()
    effective_direction_factor[direction_optional_support] = 1.0

    offset_weight = (
        offset_distance_factor
        * offset_confidence_factor
        * support_factor
        * effective_direction_factor
    )
    hydraulic_unmeasured = (
        support_class.eq("hydraulic_geometry_unmeasured").to_numpy()
        & (
            source.str.startswith("hydraulic_geometry_global_prior_scaffold")
            | source.eq("hydraulic_geometry_configured_prior_scaffold")
        ).to_numpy()
    )
    if np.any(hydraulic_unmeasured):
        offset_weight[hydraulic_unmeasured] = (
            float(_UNMEASURED_HYDRAULIC_SCAFFOLD_LOCAL_CONFIDENCE)
            * effective_direction_factor[hydraulic_unmeasured]
        )

    strong_anchor = source.eq("observed_offset_anchor").to_numpy()
    offset_weight[strong_anchor] = (
        offset_confidence_factor[strong_anchor]
        * effective_direction_factor[strong_anchor]
    )
    no_local_offset_anchor = ~np.isfinite(offset_nearest)
    unsupported = support_class.isin(
        {"unsupported", "unsupported_no_confident_offset", "unsupported_component"}
    ).to_numpy()
    offset_weight[(no_local_offset_anchor & ~hydraulic_unmeasured) | unsupported] = 0.0

    # A softened backbone is a modeled trend, not direct measured-bed guidance.
    guidance = (
        pd.to_numeric(
            frame.get("bed_trend_guidance_weight", pd.Series(1.0, index=frame.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    guidance = np.clip(guidance, 0.0, 1.0)
    offset_weight = np.minimum(offset_weight, guidance)

    wse_nearest = pd.to_numeric(
        frame.get(
            "distance_to_nearest_wse_anchor_m", pd.Series(np.nan, index=frame.index)
        ),
        errors="coerce",
    ).to_numpy(dtype=float)
    wse_distance_factor = _smooth_taper(
        wse_nearest,
        full_weight_radius_m=local_full,
        zero_weight_distance_m=local_zero,
    )
    wse_weight = 0.80 * wse_distance_factor
    direct_wse_anchor = np.isfinite(wse_nearest) & (wse_nearest <= 1.0e-9)
    wse_weight[direct_wse_anchor] = 1.0
    profile_source = (
        frame.get("wse_profile_support_source", pd.Series("", index=frame.index))
        .astype(str)
        .to_numpy(dtype=object)
    )
    measured_centerline = direct_wse_anchor & (
        profile_source == "canonical_measured_centerline_reference"
    )
    wse_weight[measured_centerline] = 0.90
    wse_weight[~np.isfinite(wse_nearest)] = 0.0

    wse_adjustment = np.abs(
        pd.to_numeric(
            frame.get("wse_confluence_adjustment_m", pd.Series(0.0, index=frame.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    bed_adjustment = np.abs(
        pd.to_numeric(
            frame.get("junction_adjustment_m", pd.Series(0.0, index=frame.index)),
            errors="coerce",
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    total_confluence_adjustment = wse_adjustment + bed_adjustment
    confluence_factor = np.clip(
        1.0 / (1.0 + total_confluence_adjustment / 0.50),
        0.25,
        1.0,
    )

    combined = np.sqrt(np.clip(offset_weight, 0.0, 1.0) * np.clip(wse_weight, 0.0, 1.0))
    combined *= confluence_factor
    finite_bed = np.isfinite(
        pd.to_numeric(
            frame.get("bed_backbone_z_m", pd.Series(np.nan, index=frame.index)),
            errors="coerce",
        ).to_numpy(dtype=float)
    )
    combined[~finite_bed] = 0.0
    offset_weight[~finite_bed] = 0.0
    wse_weight[~finite_bed] = 0.0
    combined = np.clip(np.where(np.isfinite(combined), combined, 0.0), 0.0, 1.0)

    reason = np.full(n, "network_distance_wse_and_offset_support", dtype=object)
    reason[combined <= 0.0] = "missing_measured_wse_or_offset_support"
    reason[hydraulic_unmeasured & (combined > 0.0)] = (
        "measured_wse_with_unmeasured_bed_prior"
    )
    reason[direct_wse_anchor & strong_anchor & (combined > 0.0)] = (
        "measured_wse_and_offset_anchor"
    )
    reason[
        (combined > 0.0)
        & support_class.eq("interpolated_between_observed_offsets").to_numpy()
    ] = "bracketed_offset_and_wse_network_distance"
    width_tapered = (
        width_limited
        & (
            (np.isfinite(offset_nearest) & (offset_nearest > local_full))
            | (np.isfinite(wse_nearest) & (wse_nearest > local_full))
        )
        & (combined > 0.0)
    )
    reason[width_tapered] = "width_aware_network_support_taper"
    reason[(total_confluence_adjustment > 1.0e-9) & (combined > 0.0)] = (
        "confluence_transfer_confidence_penalty"
    )
    weak_direction = (
        direction_available & (effective_direction_factor < 1.0) & (combined > 0.0)
    )
    reason[weak_direction] = "hydraulic_direction_confidence_cap"
    reason[guidance < 1.0] = "limited_local_bed_station_support"

    return {
        "wse": np.clip(wse_weight, 0.0, 1.0).astype(np.float32),
        "offset": np.clip(offset_weight, 0.0, 1.0).astype(np.float32),
        "confluence": confluence_factor.astype(np.float32),
        "combined": combined.astype(np.float32),
        "reason": reason,
    }


def attach_river_backbone_support_confidence(
    frame: _Frame,
    *,
    full_weight_radius_m: float = _FULL_SUPPORT_RADIUS_M,
    zero_weight_distance_m: float = _ZERO_SUPPORT_DISTANCE_M,
) -> _Frame:
    """Return a copy with separate and combined river confidence fields."""

    out = frame.copy()
    components = _river_backbone_support_components(
        out,
        full_weight_radius_m=full_weight_radius_m,
        zero_weight_distance_m=zero_weight_distance_m,
    )
    out["river_wse_support_confidence"] = components["wse"]
    out["river_offset_support_confidence"] = components["offset"]
    out["river_confluence_confidence_factor"] = components["confluence"]
    out["river_support_confidence"] = components["combined"]
    out["river_support_confidence_reason"] = components["reason"]
    return out
