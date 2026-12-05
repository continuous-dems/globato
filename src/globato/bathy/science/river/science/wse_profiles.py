"""Independent longitudinal profile fitting for the river WSE stage.

This module owns the numerical one-path profile method. It consumes prepared
support and returns independently fitted canonical profile segments; network
confluence continuity is applied by ``wse_confluences.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np

from globato.utils import pava_non_decreasing
import pandas as pd

from globato.bathy.science.river.science.topology import profile_group_key
from globato.bathy.science.river.science.wse_support import WSESupportPreparation


@dataclass(frozen=True)
class IndependentWSEProfileFitResult:
    frame: gpd.GeoDataFrame


class WSEProfilesUnavailableError(RuntimeError):
    """Raised only when no canonical profile group yields finite WSE."""

    def __init__(self) -> None:
        super().__init__("river_workflow_no_finite_wse_profiles")


_WSE_MONOTONE_TOLERANCE_M = 1.0e-6
_WSE_PROFILE_MIN_BIN_WIDTH_M = 50.0
_WSE_PROFILE_TARGET_BIN_COUNT = 80
_WSE_PROFILE_RESIDUAL_BOUND_M = 2.0
_WSE_PROFILE_EDGE_FRACTION = 0.15
_WSE_PROFILE_MIN_SUPPORT_COUNT = 2


def count_wse_reversals(
    values: np.ndarray, *, tolerance_m: float = _WSE_MONOTONE_TOLERANCE_M
) -> dict[str, Any]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size <= 1:
        return {"count": 0, "max_reversal_m": 0.0, "flat_segment_count": 0}
    diffs = np.diff(vals)
    reversals = diffs[diffs > tolerance_m]
    return {
        "count": int(reversals.size),
        "max_reversal_m": float(np.nanmax(reversals)) if reversals.size else 0.0,
        "flat_segment_count": int(np.count_nonzero(np.abs(diffs) <= tolerance_m)),
    }


def _rolling_median_1d(values: np.ndarray, window: int = 5) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr.copy()
    if window <= 1:
        return arr.copy()
    half = int(window // 2)
    out = np.empty_like(arr, dtype=float)
    for i in range(arr.size):
        lo = max(0, i - half)
        hi = min(arr.size, i + half + 1)
        out[i] = float(np.nanmedian(arr[lo:hi]))
    return out


def _edge_anchor_values(
    station: np.ndarray, support: np.ndarray
) -> tuple[float, float, dict[str, Any]]:
    sta = np.asarray(station, dtype=float)
    vals = np.asarray(support, dtype=float)
    finite = np.isfinite(sta) & np.isfinite(vals)
    meta: dict[str, Any] = {
        "finite_support_count": int(np.count_nonzero(finite)),
        "edge_count": 0,
        "upstream_anchor_z_m": None,
        "downstream_anchor_z_m": None,
        "anchor_drop_m": None,
        "anchor_method": "not_available",
    }
    if int(meta["finite_support_count"]) == 0:
        return float("nan"), float("nan"), meta
    x = sta[finite]
    y = vals[finite]
    order = np.argsort(x, kind="mergesort")
    y = y[order]
    edge_n = max(1, int(np.ceil(float(y.size) * _WSE_PROFILE_EDGE_FRACTION)))
    edge_n = min(edge_n, max(1, y.size // 2)) if y.size > 1 else 1
    upstream = float(np.nanmedian(y[:edge_n]))
    downstream = float(np.nanmedian(y[-edge_n:]))
    meta.update(
        {
            "edge_count": int(edge_n),
            "upstream_anchor_z_m": upstream,
            "downstream_anchor_z_m": downstream,
            "anchor_drop_m": float(upstream - downstream),
            "anchor_method": "median_of_ordered_bank_edge_support_edges",
        }
    )
    return upstream, downstream, meta


def _fit_monotone_longitudinal_wse_profile(
    station_downstream: np.ndarray,
    support_values: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Fit one robust downstream-non-increasing WSE profile from noisy support.

    This function owns the complete constrained longitudinal profile fit.
    The first-order profile is a simple line between robust upstream/downstream
    anchors. Local bank-edge support is used only as a bounded residual correction,
    and the final output is projected once onto the non-increasing profile
    constraint.
    """
    sta = np.asarray(station_downstream, dtype=float)
    support = np.asarray(support_values, dtype=float)
    finite_station = np.isfinite(sta)
    finite_support = finite_station & np.isfinite(support)
    meta: dict[str, Any] = {
        "method": "one_path_bank_edge_anchor_residual_monotone_profile",
        "finite_station_count": int(np.count_nonzero(finite_station)),
        "finite_support_count": int(np.count_nonzero(finite_support)),
        "station_min_m": None,
        "station_max_m": None,
        "station_range_m": None,
        "bin_width_m": None,
        "bin_count": 0,
        "used_bin_count": 0,
        "base_slope_m_per_m": None,
        "residual_bound_m": float(_WSE_PROFILE_RESIDUAL_BOUND_M),
        "monotone_violation_count_before_enforcement": 0,
        "monotone_violation_count_after_enforcement": 0,
        "status": "not_started",
        "reason": None,
    }
    if int(meta["finite_station_count"]) == 0:
        meta["status"] = "failed"
        meta["reason"] = "no_finite_station"
        return None, meta
    station_min = float(np.nanmin(sta[finite_station]))
    station_max = float(np.nanmax(sta[finite_station]))
    station_range = float(station_max - station_min)
    meta.update(
        {
            "station_min_m": station_min,
            "station_max_m": station_max,
            "station_range_m": station_range,
        }
    )
    if not np.isfinite(station_range) or station_range <= 1.0e-9:
        meta["status"] = "failed"
        meta["reason"] = "zero_station_range"
        return None, meta
    if int(meta["finite_support_count"]) < _WSE_PROFILE_MIN_SUPPORT_COUNT:
        meta["status"] = "failed"
        meta["reason"] = "insufficient_bank_edge_wse_support"
        return None, meta

    upstream_anchor, downstream_anchor, anchor_meta = _edge_anchor_values(sta, support)
    meta["anchors"] = anchor_meta
    if not (np.isfinite(upstream_anchor) and np.isfinite(downstream_anchor)):
        meta["status"] = "failed"
        meta["reason"] = "invalid_anchor_values"
        return None, meta

    anchor_drop = float(upstream_anchor - downstream_anchor)
    if anchor_drop < 0.0:
        # Direction should usually have been resolved before this fit. A small
        # negative drop is treated as low-gradient/noisy support; a strong
        # negative drop is still projected to a flat base instead of introducing
        # downstream-rising WSE.
        base_drop = 0.0
        meta["anchor_warning"] = (
            "oriented_support_not_decreasing; using flat_base_profile"
        )
    else:
        base_drop = anchor_drop
    slope = base_drop / station_range if station_range > 0.0 else 0.0
    meta["base_slope_m_per_m"] = float(slope)
    base = upstream_anchor - slope * (sta - station_min)

    # Bin residuals around the base trend. Binning keeps noisy bank-edge samples
    # from becoming the profile while still allowing broad local refinement.
    finite = finite_support & np.isfinite(base)
    support_x = sta[finite]
    support_residual = support[finite] - base[finite]
    bin_width = max(
        float(_WSE_PROFILE_MIN_BIN_WIDTH_M),
        station_range / float(max(1, _WSE_PROFILE_TARGET_BIN_COUNT)),
    )
    meta["bin_width_m"] = float(bin_width)
    if not np.isfinite(bin_width) or bin_width <= 0.0:
        meta["status"] = "failed"
        meta["reason"] = "invalid_bin_width"
        return None, meta
    bin_id = np.floor((support_x - station_min) / bin_width).astype(int)
    binned_x: list[float] = []
    binned_resid: list[float] = []
    for bid in np.unique(bin_id):
        m = bin_id == bid
        if not np.any(m):
            continue
        binned_x.append(float(np.nanmedian(support_x[m])))
        binned_resid.append(float(np.nanmedian(support_residual[m])))
    meta["bin_count"] = int(len(np.unique(bin_id)))
    meta["used_bin_count"] = int(len(binned_x))

    if len(binned_x) >= 2:
        bx = np.asarray(binned_x, dtype=float)
        br = np.asarray(binned_resid, dtype=float)
        order = np.argsort(bx, kind="mergesort")
        bx = bx[order]
        br = br[order]
        br = _rolling_median_1d(br, window=5)
        # Residuals refine the broad trend but cannot dominate it.
        residual_bound = float(_WSE_PROFILE_RESIDUAL_BOUND_M)
        if np.isfinite(residual_bound) and residual_bound > 0.0:
            br = np.clip(br, -residual_bound, residual_bound)
        residual = np.interp(sta, bx, br, left=float(br[0]), right=float(br[-1]))
        meta["residual_method"] = "station_binned_median_rolling5_bounded"
    else:
        residual = np.full(
            sta.shape, float(np.nanmedian(support_residual)), dtype=float
        )
        if not np.isfinite(residual).all():
            residual = np.zeros_like(sta, dtype=float)
        meta["residual_method"] = "single_residual_median"

    provisional = base + residual
    before = count_wse_reversals(provisional)
    meta["monotone_violation_count_before_enforcement"] = int(before.get("count", 0))
    final = -pava_non_decreasing(-provisional)
    after = count_wse_reversals(final)
    meta["monotone_violation_count_after_enforcement"] = int(after.get("count", 0))
    meta["status"] = "ok"
    return final, meta


def _profile_group_positions(keys: pd.Series) -> dict[str, np.ndarray]:
    normalized = keys.reset_index(drop=True)
    return {
        str(key): np.asarray(positions, dtype=np.int64)
        for key, positions in normalized.groupby(normalized, sort=False).indices.items()
    }


def prepare_profile_support(
    prepared: WSESupportPreparation,
) -> gpd.GeoDataFrame:
    """Prepare all profile support columns with one vectorized assignment pass."""

    out = prepared.frame.copy()
    keys = profile_group_key(out).reset_index(drop=True)
    station = pd.to_numeric(out.get("station_downstream_m"), errors="coerce").to_numpy(
        dtype=float
    )
    direction_valid = (
        out.get("network_direction_valid", pd.Series(False, index=out.index))
        .fillna(False)
        .astype(bool)
        .to_numpy(dtype=bool)
    )
    invalid = ~np.isfinite(station) | ~direction_valid
    if np.any(invalid):
        group_key = str(keys.iloc[int(np.flatnonzero(invalid)[0])])
        raise RuntimeError(
            f"river_canonical_topology_invalid_direction_or_station:group={group_key}"
        )

    station_series = pd.Series(station, index=keys.index)
    station_min = (
        station_series.groupby(keys, sort=False).transform("min").to_numpy(dtype=float)
    )
    station = station - station_min

    bank_support = pd.to_numeric(out.get("wse_support_z_m"), errors="coerce").to_numpy(
        dtype=float
    )
    centerline_support = np.asarray(prepared.centerline_support_reference, dtype=float)
    if centerline_support.shape != bank_support.shape:
        raise RuntimeError("river_workflow_wse_centerline_reference_shape_mismatch")

    bank_finite = np.isfinite(bank_support)
    bank_count = (
        pd.Series(bank_finite.astype(np.int16), index=keys.index)
        .groupby(keys, sort=False)
        .transform("sum")
        .to_numpy(dtype=np.int64)
    )
    bank_mode = bank_count >= _WSE_PROFILE_MIN_SUPPORT_COUNT
    support = np.where(
        bank_mode,
        bank_support,
        np.where(bank_finite, bank_support, centerline_support),
    )
    centerline_finite = np.isfinite(centerline_support) & ~bank_finite & ~bank_mode
    support_source = np.full(len(out), "missing", dtype=object)
    support_source[bank_finite] = "canonical_measured_bank_edge"
    support_source[centerline_finite] = "canonical_measured_centerline_reference"
    support_mode = np.where(
        bank_mode,
        "bank_edge_authoritative",
        "measured_centerline_reference",
    )

    out["station_downstream_m"] = station
    out["station_direction"] = "canonical_station_downstream_m_increases_downstream"
    out["wse_direction"] = "canonical_station_downstream_m_increases_downstream"
    out["wse_direction_method"] = "canonical_network_topology"
    out["wse_direction_confidence"] = 1.0
    out["wse_profile_support_z_m"] = support
    out["wse_profile_support_source"] = support_source
    out["wse_profile_support_mode"] = support_mode
    out["wse_proxy_z_m"] = np.nan
    out["wse_profile_z_m"] = np.nan
    out["wse_valid"] = False
    out["wse_quality_flag"] = "profile_unavailable"
    out["wse_confidence"] = "unavailable"
    out["wse_support_count"] = 0
    out["wse_profile_method"] = "bank_edge_anchor_residual_monotone_profile"
    return out


def fit_supported_profiles(out: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Fit finite profile groups using arrays, then assign output columns once."""

    keys = profile_group_key(out).reset_index(drop=True)
    groups = _profile_group_positions(keys)
    station = pd.to_numeric(out["station_downstream_m"], errors="coerce").to_numpy(
        dtype=float
    )
    bank_support = pd.to_numeric(out["wse_support_z_m"], errors="coerce").to_numpy(
        dtype=float
    )
    support = pd.to_numeric(out["wse_profile_support_z_m"], errors="coerce").to_numpy(
        dtype=float
    )
    support_source = (
        out["wse_profile_support_source"].astype(str).to_numpy(dtype=object)
    )

    proxy = np.full(len(out), np.nan, dtype=float)
    quality = np.full(len(out), "profile_unavailable", dtype=object)
    confidence = np.full(len(out), "unavailable", dtype=object)
    support_count = np.zeros(len(out), dtype=np.int32)

    for group_key, positions in groups.items():
        ordered = positions[np.argsort(station[positions], kind="stable")]
        finite_count = int(np.count_nonzero(np.isfinite(support[ordered])))
        support_count[positions] = finite_count
        if finite_count < _WSE_PROFILE_MIN_SUPPORT_COUNT:
            quality[positions] = (
                "profile_unavailable_insufficient_bank_edge_wse_support"
            )
            continue

        final, fit_meta = _fit_monotone_longitudinal_wse_profile(
            station[ordered],
            support[ordered],
        )
        if final is None or not np.isfinite(final).any():
            reason = str(fit_meta.get("reason") or "profile_fit_failed")
            raise RuntimeError(
                "river_wse_profile_construction_failed:"
                f"profile_group={group_key};reason={reason};support_count={finite_count}"
            )

        proxy[ordered] = final
        bank_anchor = np.isfinite(bank_support[positions])
        centerline_anchor = (
            support_source[positions] == "canonical_measured_centerline_reference"
        )
        quality[positions] = np.where(
            bank_anchor,
            "bank_edge_support_profile_anchor",
            np.where(
                centerline_anchor,
                "measured_centerline_reference_profile_anchor",
                "profile_interpolated_between_measured_support",
            ),
        )
        confidence[positions] = np.where(
            bank_anchor,
            "direct_bank_edge_support",
            np.where(
                centerline_anchor,
                "measured_centerline_reference",
                "group_profile_interpolated",
            ),
        )

    out["wse_proxy_z_m"] = proxy
    out["wse_profile_z_m"] = proxy
    out["wse_valid"] = np.isfinite(proxy)
    out["wse_quality_flag"] = quality
    out["wse_confidence"] = confidence
    out["wse_support_count"] = support_count
    return out


def assemble_finite_centerline_wse(
    out: gpd.GeoDataFrame,
) -> IndependentWSEProfileFitResult:
    """Return the partial finite WSE solution or one normal no-guidance outcome."""

    finite = np.isfinite(
        pd.to_numeric(out["wse_proxy_z_m"], errors="coerce").to_numpy(dtype=float)
    )
    out["wse_valid"] = finite
    if not np.any(finite):
        raise WSEProfilesUnavailableError()
    return IndependentWSEProfileFitResult(frame=out)


def fit_independent_wse_profiles(
    prepared: WSESupportPreparation,
) -> IndependentWSEProfileFitResult:
    """Prepare, fit, and assemble the direct independent WSE profile solution."""

    out = prepare_profile_support(prepared)
    fit_supported_profiles(out)
    return assemble_finite_centerline_wse(out)


__all__ = [
    "IndependentWSEProfileFitResult",
    "WSEProfilesUnavailableError",
    "assemble_finite_centerline_wse",
    "count_wse_reversals",
    "fit_independent_wse_profiles",
    "fit_supported_profiles",
    "pava_non_decreasing",
    "prepare_profile_support",
]
