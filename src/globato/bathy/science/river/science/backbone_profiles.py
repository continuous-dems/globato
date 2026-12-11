"""Independent longitudinal river-bed backbone profile science.

This module owns the numerical transformation from the raw
``wse_proxy_z_m - offset_modeled_m`` profile to the locally smoothed bed
backbone. It has no workflow context, cache, publication, or raster I/O.
"""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from globato.bathy.science.river.science.topology import (
    canonical_downstream_station,
    profile_group_key,
)

from globato.bathy.science.river.science.measurements import (
    MIN_OBSERVED_BED_SEPARATION_M,
)
from globato.bathy.science.river.science.uncertainty import (
    _local_support_distances,
    _smooth_taper,
)
from globato.utils import pava_non_decreasing

logger = logging.getLogger(__name__)
_BACKBONE_MAX_DOWNSTREAM_RISE_PER_STEP_M = 0.25
_MIN_COLLAPSED_STATION_COUNT = 3
BACKBONE_OBSERVED_ANCHOR_CONFLICT_LABELS = {
    "observed_anchor",
    "observed",
    "observed_offset_supported",
}


def _dominant_rounded_fraction(
    values: np.ndarray, *, decimals: int = 2
) -> tuple[float | None, float | None]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None
    rounded = np.round(vals, decimals)
    unique, counts = np.unique(rounded, return_counts=True)
    idx = int(np.argmax(counts))
    return float(unique[idx]), float(counts[idx] / vals.size)


def _rolling_nanmedian(values: np.ndarray, *, window: int = 9) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    out = (
        series.rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )
    return out


def _rolling_nanmean(values: np.ndarray, *, window: int = 7) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    out = (
        series.rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    return out


def is_observed_anchor_support(value: Any) -> bool:
    """Return True when a backbone point came from observed offset support."""
    label = str(value) if value is not None else ""
    return label in BACKBONE_OBSERVED_ANCHOR_CONFLICT_LABELS


def _limit_downstream_bed_rises(
    values: np.ndarray,
    *,
    support_class: np.ndarray | None = None,
    max_rise_m: float = _BACKBONE_MAX_DOWNSTREAM_RISE_PER_STEP_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Limit local downstream bed rises for the final guidance backbone.

    The backbone is guidance used to shape interpolation; hard authoritative
    cells are reimposed later by the authoritative-lock stage. Therefore even
    observed-offset-supported backbone points should not create large local
    downstream bed rises. When an observed-support point must be adjusted, the
    adjustment is retained in explicit conflict fields rather than hidden.
    """
    vals = np.asarray(values, dtype=float)
    limited = vals.copy()
    adjustment = np.zeros(vals.shape, dtype=float)
    observed_anchor_conflict = np.zeros(vals.shape, dtype=bool)
    support = None
    if support_class is not None:
        support = np.asarray(support_class, dtype=object).astype(str)
        if support.shape != vals.shape:
            support = None
    if vals.size <= 1:
        return limited, adjustment, observed_anchor_conflict
    for i in range(1, vals.size):
        if not (np.isfinite(limited[i]) and np.isfinite(limited[i - 1])):
            continue
        allowed = float(limited[i - 1]) + float(max_rise_m)
        if limited[i] <= allowed:
            continue
        label = support[i] if support is not None else None
        if is_observed_anchor_support(label):
            # Observed offsets remain local bed anchors.  A conflicting rise is
            # exposed through the returned conflict mask instead of silently
            # moving the measured anchor.
            observed_anchor_conflict[i] = True
            continue
        target = allowed
        if target < limited[i]:
            adjustment[i] = float(target - vals[i])
            limited[i] = target
    return limited, adjustment, observed_anchor_conflict


def _bounded_residual_preserving_smooth(
    *,
    station_m: np.ndarray,
    raw_backbone_z_m: np.ndarray,
    support_class: np.ndarray | None,
    group_key: str = "unknown",
) -> np.ndarray:
    """Return a lightly smoothed backbone without whole-reach monotone collapse.

    The WSE proxy stage is responsible for the broad downstream water-surface trend.
    This bounded local smoothing stage should preserve the bed implied by ``wse_proxy_z_m - offset_modeled_m``
    and only remove small point-scale jitter. A final isotonic projection here can turn
    a low-support reach into a single flat value, so this smoother is intentionally
    bounded against the raw backbone and preserves observed anchors exactly.
    """
    sta = np.asarray(station_m, dtype=float)
    raw = np.asarray(raw_backbone_z_m, dtype=float)
    valid = np.isfinite(sta) & np.isfinite(raw)
    out = raw.copy()
    if np.count_nonzero(valid) <= 2:
        return out

    valid_positions = np.flatnonzero(valid)
    order = np.argsort(sta[valid], kind="mergesort")
    ordered_positions = valid_positions[order]
    raw_v = raw[ordered_positions]

    support_v = None
    if support_class is not None:
        support_arr = np.asarray(support_class, dtype=object)
        support_v = support_arr[ordered_positions].astype(str)

    smoothed = _rolling_nanmedian(raw_v, window=7)
    smoothed = _rolling_nanmean(smoothed, window=5)
    raw_range = (
        float(np.nanmax(raw_v) - np.nanmin(raw_v))
        if np.count_nonzero(np.isfinite(raw_v))
        else 0.0
    )
    max_adjust = min(0.75, max(0.10, raw_range * 0.10))
    candidate = np.clip(smoothed, raw_v - max_adjust, raw_v + max_adjust)

    # Low-support/global-prior reaches should remain close to the raw WSE-minus-offset
    # backbone. Otherwise a smooth prior can erase the only available longitudinal signal.
    blend = np.full(raw_v.shape, 0.35, dtype=float)
    if support_v is not None:
        observed = np.isin(
            support_v, ("observed_anchor", "observed", "observed_offset_supported")
        )
        medium = np.isin(
            support_v,
            (
                "inferred",
                "linear_interpolation",
                "interpolated_between_observed_offsets",
                "near_observed_offset_supported",
            ),
        )
        low = np.isin(
            support_v,
            (
                "global_prior",
                "unsupported_component",
                "unsupported",
                "unsupported_no_confident_offset",
                "single_anchor_blend_to_prior",
                "solve_domain_global_prior",
                "low_support_scaffolded",
                "hydraulic_geometry_unmeasured",
            ),
        )
        blend[medium] = 0.30
        blend[low] = 0.15
        blend[observed] = 0.0
    blended = raw_v + blend * (candidate - raw_v)

    # Do not run the old whole-profile isotonic projection here. Instead, use a
    # support-aware local rise limiter: small bed undulations are retained, but
    # large downstream rises are damped to the allowed step before the final
    # authoritative lock. Observed-offset-supported conflicts are reported
    # through adjustment fields rather than preserved as guidance jumps.
    blended, _rise_limiter_adjustment, _observed_anchor_conflict = (
        _limit_downstream_bed_rises(
            blended,
            support_class=support_v,
        )
    )

    raw_value, raw_fraction = _dominant_rounded_fraction(raw_v, decimals=2)
    final_value, final_fraction = _dominant_rounded_fraction(blended, decimals=2)
    if (
        raw_fraction is not None
        and final_fraction is not None
        and raw_fraction < 0.65
        and final_fraction >= 0.65
        # A repeated pair can dominate a three-point profile after rounding
        # without showing that the smoother collapsed the reach.
        and round(final_fraction * raw_v.size) >= _MIN_COLLAPSED_STATION_COUNT
        and np.nanmax(raw_v) - np.nanmin(raw_v) > 0.25
    ):
        logger.warning(
            "[RIVER][BACKBONE][QC] Smoothing reduced profile variation; continuing. "
            "profile=%s station_m=%.2f..%.2f station_count=%d "
            "raw_dominant_value_m=%.2f raw_fraction=%.3f "
            "final_dominant_value_m=%.2f final_fraction=%.3f",
            group_key,
            sta[ordered_positions[0]],
            sta[ordered_positions[-1]],
            raw_v.size,
            raw_value,
            raw_fraction,
            final_value,
            final_fraction,
        )

    out[ordered_positions] = blended
    return out


def _local_bed_guidance_weight(
    profile: pd.DataFrame,
    station_m: np.ndarray,
    *,
    full_weight_radius_m: float,
    zero_weight_distance_m: float,
) -> np.ndarray:
    """Require nearby corroborating stations for full modeled-bed guidance.

    Distinct station positions are a spatial-support proxy, not independent
    surveys or proof of bathymetric origin. Reuse the existing width-aware taper.
    """
    observed = pd.to_numeric(profile["observed_offset_m"], errors="coerce").to_numpy(
        dtype=float
    )
    anchors = np.unique(station_m[np.isfinite(observed) & np.isfinite(station_m)])
    second = np.full(station_m.shape, np.inf, dtype=float)
    if anchors.size >= 2:
        # Two closest anchors must be among the two neighbors on either side.
        j = np.searchsorted(anchors, station_m)
        neighbors = j[:, None] + np.array([-2, -1, 0, 1])
        valid = (neighbors >= 0) & (neighbors < anchors.size)
        distances = np.where(
            valid,
            np.abs(
                anchors[np.clip(neighbors, 0, anchors.size - 1)] - station_m[:, None]
            ),
            np.inf,
        )
        second = np.partition(distances, 1, axis=1)[:, 1]
    full, zero, _ = _local_support_distances(
        profile,
        full_weight_radius_m=full_weight_radius_m,
        zero_weight_distance_m=zero_weight_distance_m,
    )
    return _smooth_taper(second, full_weight_radius_m=full, zero_weight_distance_m=zero)


def _apply_longitudinal_bed_trend(
    profile: gpd.GeoDataFrame,
    station_m: np.ndarray,
    bed: np.ndarray,
    *,
    full_weight_radius_m: float,
    zero_weight_distance_m: float,
    reference_slope: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend interior unsupported bed guidance toward a non-increasing broad trend.

    Retain guidance where nearby depth stations corroborate it. Interpolate between
    the centers of pooled isotonic blocks instead of imposing stepwise plateaus.
    A wholly pooled profile has no inferred gradient; do not invent one.
    """
    guidance = _local_bed_guidance_weight(
        profile,
        station_m,
        full_weight_radius_m=full_weight_radius_m,
        zero_weight_distance_m=zero_weight_distance_m,
    )
    # A broad bed trend is an interpolation constraint, not an upstream
    # extrapolation model. Fit only within the accepted depth-control extent
    # of this canonical profile; retain the existing WSE-minus-depth model
    # in its tails and in profiles without two distinct depth controls.
    observed = pd.to_numeric(profile["observed_offset_m"], errors="coerce").to_numpy(
        dtype=float
    )
    valid = np.isfinite(station_m) & np.isfinite(bed)
    anchors = np.unique(station_m[valid & np.isfinite(observed)])
    if anchors.size < 2:
        return bed.copy(), np.ones_like(bed)
    valid &= (station_m >= anchors[0]) & (station_m <= anchors[-1])
    if np.count_nonzero(valid) < 3:
        return bed.copy(), np.ones_like(bed)
    pos = np.flatnonzero(valid)
    pos = pos[np.argsort(station_m[pos], kind="mergesort")]
    station = station_m[pos]
    # Collapse coincident stations before fitting a single-valued spatial trend.
    unique, inverse, counts = np.unique(
        station, return_inverse=True, return_counts=True
    )
    if unique.size < 3:
        return bed.copy(), np.ones_like(bed)
    averaged = np.bincount(inverse, weights=bed[pos]) / counts
    # Fit the residual relative to the existing broad WSE slope.
    # This experimental prior avoids an arbitrary positive minimum gradient.
    gradient = min(0.0, float(reference_slope)) if np.isfinite(reference_slope) else 0.0
    fit = -pava_non_decreasing(-(averaged - gradient * (unique - unique[0])))
    starts = np.r_[0, np.flatnonzero(np.diff(fit) != 0.0) + 1]
    ends = np.r_[starts[1:] - 1, unique.size - 1]
    centers = (unique[starts] + unique[ends]) / 2.0
    if centers.size > 1:
        centers[0], centers[-1] = unique[0], unique[-1]
    trend = np.interp(station, centers, fit[starts]) + gradient * (station - unique[0])

    # Keep observations in the stack and depth-control records. Only soften
    # their influence on the modeled backbone, including at isolated anchors.
    # Fade the correction to zero at both measured-extent boundaries.
    # Reuse the existing width-aware full-support radius; no new tuning knob.
    full, _, _ = _local_support_distances(
        profile,
        full_weight_radius_m=full_weight_radius_m,
        zero_weight_distance_m=zero_weight_distance_m,
    )
    edge_distance = np.maximum(
        0.0, np.minimum(station_m - anchors[0], anchors[-1] - station_m)
    )
    envelope = 1.0 - _smooth_taper(
        edge_distance,
        full_weight_radius_m=0.0,
        zero_weight_distance_m=full,
    )
    guidance = 1.0 - (1.0 - guidance) * envelope
    influence = 1.0 - guidance
    wse = pd.to_numeric(profile["wse_proxy_z_m"], errors="coerce").to_numpy(dtype=float)
    target = np.minimum(trend, wse[pos] - MIN_OBSERVED_BED_SEPARATION_M)
    out = bed.copy()
    change = (influence[pos] > 0.0) & np.isfinite(target)
    p = pos[change]
    out[p] = bed[p] + influence[p] * (target[change] - bed[p])
    guidance[pos[~np.isfinite(target)]] = 1.0
    guidance[~valid] = 1.0
    return out, guidance


def fit_backbone_profiles(
    merged: gpd.GeoDataFrame,
    *,
    full_weight_radius_m: float = 200.0,
    zero_weight_distance_m: float = 800.0,
) -> gpd.GeoDataFrame:
    """Fit each canonical bed profile without workflow or publication state."""
    out = merged.copy()
    if "station_downstream_m" not in out.columns:
        out["station_downstream_m"] = np.nan
    else:
        out["station_downstream_m"] = pd.to_numeric(
            out["station_downstream_m"], errors="coerce"
        )
    out["downstream_order_sign"] = np.nan
    out["wse_station_slope_m_per_m"] = np.nan
    out["bed_backbone_z_m"] = np.nan
    out["bed_trend_guidance_weight"] = 1.0

    keys = profile_group_key(out)
    for _, indexes in keys.groupby(keys).groups.items():
        profile = (
            out.loc[list(indexes)].copy().sort_values("station_m", kind="mergesort")
        )
        raw = pd.to_numeric(profile["bed_backbone_raw_z_m"], errors="coerce").to_numpy(
            dtype=float
        )
        if np.count_nonzero(np.isfinite(raw)) == 0:
            continue
        group_key = (
            str(profile_group_key(profile).iloc[0]) if len(profile) else "unknown"
        )
        downstream_station = canonical_downstream_station(profile, group_key=group_key)
        wse_slope = None
        if "wse_proxy_z_m" in profile.columns and len(profile) >= 3:
            wse_values = pd.to_numeric(
                profile["wse_proxy_z_m"], errors="coerce"
            ).to_numpy(dtype=float)
            finite = np.isfinite(downstream_station) & np.isfinite(wse_values)
            if (
                np.count_nonzero(finite) >= 3
                and float(
                    np.nanmax(downstream_station[finite])
                    - np.nanmin(downstream_station[finite])
                )
                > 0.0
            ):
                try:
                    wse_slope = float(
                        np.polyfit(downstream_station[finite], wse_values[finite], 1)[0]
                    )
                except (
                    np.linalg.LinAlgError,
                    TypeError,
                    ValueError,
                    FloatingPointError,
                ):
                    wse_slope = None
        support = (
            profile["offset_support_class"].astype(str).to_numpy(dtype=object)
            if "offset_support_class" in profile.columns
            else None
        )
        out.loc[profile.index, "station_downstream_m"] = downstream_station
        out.loc[profile.index, "downstream_order_sign"] = 1
        out.loc[profile.index, "wse_station_slope_m_per_m"] = wse_slope
        bed = _bounded_residual_preserving_smooth(
            station_m=downstream_station,
            raw_backbone_z_m=raw,
            support_class=support,
            group_key=group_key,
        )
        adjusted, guidance = _apply_longitudinal_bed_trend(
            profile,
            downstream_station,
            bed,
            full_weight_radius_m=full_weight_radius_m,
            zero_weight_distance_m=zero_weight_distance_m,
            reference_slope=wse_slope if wse_slope is not None else 0.0,
        )
        out.loc[profile.index, "bed_backbone_z_m"] = adjusted
        out.loc[profile.index, "bed_trend_guidance_weight"] = guidance
    return gpd.GeoDataFrame(out, geometry="geometry", crs=merged.crs)


__all__ = [
    "BACKBONE_OBSERVED_ANCHOR_CONFLICT_LABELS",
    "fit_backbone_profiles",
    "is_observed_anchor_support",
]
