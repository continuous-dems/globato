"""Automatic river-to-estuary handoff from the canonical network.

The river provider owns one estuary decision: follow the outlet-connected
mainstem downstream, detect a sustained geometric widening, cut the canonical
network there, and remove the downstream network component from the river
prediction domain. Explicit OSM ocean and estuary cells establish coastal evidence; the
geometric rule is not a measured tidal limit. Mapped estuaries are retained
only where an adequately sampled, confined mainstem supports that decision.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import rowcol
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from shapely.geometry import LineString, Point

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
)
from globato.bathy.science.river.science.topology import (
    canonical_edge_id_value,
    profile_group_key,
)
from globato.bathy.science.river.science.source_preparation.canonical_domain import (
    nhdarea_supported_reaches,
)


# Fixed scientific rule retained from the earlier river workflow, now evaluated
# longitudinally on the canonical mainstem rather than independently per raster
# cell.  These are implementation details, not user-facing tuning parameters.
_ESTUARY_WIDTH_RATIO = 3.0
_WIDTH_PROFILE_WINDOW_M = 500.0
_MIN_PROFILE_SIDE_M = 500.0


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), np.nan, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _select_outlet_mainstem(flows: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return the longest/highest-order profile that reaches the canonical outlet."""

    required = {"distance_to_outlet_from_m", "distance_to_outlet_to_m"}
    missing = sorted(required.difference(flows.columns))
    if missing:
        raise ValueError(
            "river_estuary_mainstem_missing_outlet_distance:" + ",".join(missing)
        )
    work = flows.loc[flows.geometry.notna() & ~flows.geometry.is_empty].copy()
    if work.empty:
        raise RuntimeError("river_estuary_mainstem_empty_network")

    records: list[dict[str, Any]] = []
    keys = profile_group_key(work)
    for key, group in work.groupby(keys, sort=False):
        d0 = _numeric(group, "distance_to_outlet_from_m")
        d1 = _numeric(group, "distance_to_outlet_to_m")
        distances = np.concatenate([d0[np.isfinite(d0)], d1[np.isfinite(d1)]])
        if distances.size == 0:
            continue
        branch = _numeric(group, "branch_order")
        stream = _numeric(group, "stream_order")
        records.append(
            {
                "key": key,
                "min_outlet_m": float(np.min(distances)),
                "max_outlet_m": float(np.max(distances)),
                "branch_order": float(np.nanmax(branch))
                if np.any(np.isfinite(branch))
                else -1.0,
                "stream_order": float(np.nanmax(stream))
                if np.any(np.isfinite(stream))
                else -1.0,
                "length_m": float(group.geometry.length.sum()),
            }
        )
    if not records:
        raise RuntimeError("river_estuary_mainstem_no_profile_with_outlet_distance")

    table = pd.DataFrame(records)
    outlet_min = float(table["min_outlet_m"].min())
    # Canonical topology normally has an exact zero at the outlet.  Permit a
    # tiny numerical tolerance without introducing a spatial search heuristic.
    candidates = table.loc[table["min_outlet_m"] <= outlet_min + 1.0e-6].copy()
    candidates = candidates.sort_values(
        ["branch_order", "stream_order", "max_outlet_m", "length_m"],
        ascending=[False, False, False, False],
        kind="mergesort",
    )
    key = candidates.iloc[0]["key"]
    return work.loc[keys == key].copy()


def _sample_mainstem_widths(
    mainstem: gpd.GeoDataFrame,
    *,
    channel: np.ndarray,
    transform,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> pd.DataFrame:
    """Sample local full channel width along the ordered canonical mainstem."""

    half_width_m = distance_transform_edt(
        channel,
        sampling=(float(pixel_size_y_m), float(pixel_size_x_m)),
    ).astype(np.float32)
    sample_spacing_m = max(30.0, float(pixel_size_x_m), float(pixel_size_y_m))
    rows: list[dict[str, Any]] = []

    for _, reach in mainstem.iterrows():
        geometry = reach.geometry
        if geometry is None or geometry.is_empty:
            continue
        from_value = reach.get("distance_to_outlet_from_m")
        to_value = reach.get("distance_to_outlet_to_m")
        if from_value is None or to_value is None:
            continue
        d_from = pd.to_numeric(from_value, errors="coerce")
        d_to = pd.to_numeric(to_value, errors="coerce")
        if not np.isfinite(d_from) or not np.isfinite(d_to):
            continue
        length_m = float(geometry.length)
        if not np.isfinite(length_m) or length_m <= 0.0:
            continue
        distances = np.arange(0.0, length_m, sample_spacing_m, dtype=float)
        if distances.size == 0 or not np.isclose(distances[-1], length_m):
            distances = np.append(distances, length_m)
        for along_m in distances:
            fraction = min(max(float(along_m) / length_m, 0.0), 1.0)
            point = geometry.interpolate(float(along_m))
            # Scalar coordinates produce a scalar row and column.
            rr, cc = cast(
                tuple[int, int], rowcol(transform, float(point.x), float(point.y))
            )
            rr = int(rr)
            cc = int(cc)
            if rr < 0 or cc < 0 or rr >= channel.shape[0] or cc >= channel.shape[1]:
                continue
            if not bool(channel[rr, cc]):
                continue
            width_m = 2.0 * float(half_width_m[rr, cc])
            if not np.isfinite(width_m) or width_m <= 0.0:
                continue
            rows.append(
                {
                    "distance_to_outlet_m": float(d_from + (d_to - d_from) * fraction),
                    "width_m": width_m,
                    "reach_id": str(reach.get("reach_id", "")),
                    "edge_id": canonical_edge_id_value(reach),
                    "x": float(point.x),
                    "y": float(point.y),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "distance_to_outlet_m",
                "width_m",
                "reach_id",
                "edge_id",
                "x",
                "y",
            ]
        )
    samples = pd.DataFrame(rows)
    samples = samples.loc[
        np.isfinite(samples["distance_to_outlet_m"])
        & np.isfinite(samples["width_m"])
        & (samples["width_m"] > 0.0)
    ].copy()
    samples = samples.sort_values(
        "distance_to_outlet_m", ascending=False, kind="mergesort"
    )
    samples = samples.drop_duplicates(
        subset=["distance_to_outlet_m"], keep="first"
    ).reset_index(drop=True)
    if samples.empty:
        return samples
    max_outlet = float(samples["distance_to_outlet_m"].max())
    samples["progress_downstream_m"] = max_outlet - samples[
        "distance_to_outlet_m"
    ].to_numpy(dtype=float)
    return samples


def _running_median(
    progress_m: np.ndarray, values: np.ndarray, window_m: float
) -> np.ndarray:
    """Return a physical-distance running median without assuming exact spacing."""

    x = np.asarray(progress_m, dtype=float)
    y = np.asarray(values, dtype=float)
    out = np.full(y.shape, np.nan, dtype=float)
    half = max(float(window_m), 0.0) * 0.5
    for index, value in enumerate(x):
        left = int(np.searchsorted(x, value - half, side="left"))
        right = int(np.searchsorted(x, value + half, side="right"))
        local = y[left:right]
        local = local[np.isfinite(local)]
        if local.size:
            out[index] = float(np.median(local))
    return out


def _detect_width_transition(samples: pd.DataFrame) -> dict[str, Any] | None:
    """Find the first sustained >=3x mainstem widening toward the outlet."""

    if samples is None or len(samples) < 5:
        return None
    progress = samples["progress_downstream_m"].to_numpy(dtype=float)
    widths = samples["width_m"].to_numpy(dtype=float)
    if not np.all(np.diff(progress) >= -1.0e-6):
        order = np.argsort(progress, kind="stable")
        progress = progress[order]
        widths = widths[order]
        samples = samples.iloc[order].reset_index(drop=True)
    total_length = float(progress[-1] - progress[0])
    if not np.isfinite(total_length) or total_length < 2.0 * _MIN_PROFILE_SIDE_M:
        return None

    smoothed = _running_median(progress, widths, _WIDTH_PROFILE_WINDOW_M)
    midpoint = float(progress[0] + 0.5 * total_length)
    upstream = smoothed[(progress <= midpoint) & np.isfinite(smoothed)]
    if upstream.size < 3:
        return None
    reference_width_m = float(np.median(upstream))
    if not np.isfinite(reference_width_m) or reference_width_m <= 0.0:
        return None
    threshold_m = float(_ESTUARY_WIDTH_RATIO * reference_width_m)

    # The local 500 m median must cross the historical threefold-widening
    # threshold, and the downstream profile median must stay above it.  This
    # makes the signal longitudinal and persistent while keeping one physically
    # understandable threshold.
    for index in range(len(samples)):
        if progress[index] - progress[0] < _MIN_PROFILE_SIDE_M:
            continue
        if progress[-1] - progress[index] < _MIN_PROFILE_SIDE_M:
            continue
        local_width = float(smoothed[index])
        if not np.isfinite(local_width) or local_width < threshold_m:
            continue
        downstream = smoothed[index:]
        downstream = downstream[np.isfinite(downstream)]
        if downstream.size < 3 or float(np.median(downstream)) < threshold_m:
            continue
        row = samples.iloc[index]
        return {
            "sample_index": int(index),
            "distance_to_outlet_m": float(row["distance_to_outlet_m"]),
            "progress_downstream_m": float(row["progress_downstream_m"]),
            "reference_width_m": reference_width_m,
            "local_width_m": local_width,
            "downstream_median_width_m": float(np.median(downstream)),
            "width_ratio": float(local_width / reference_width_m),
            "reach_id": str(row["reach_id"]),
            "edge_id": str(row["edge_id"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
        }
    return None


def _reach_tangent_at_point(
    geometry, point: Point, *, pixel_size_m: float
) -> tuple[float, float]:
    """Return a stable local unit tangent for the detected mainstem reach."""

    length_m = float(geometry.length)
    if not np.isfinite(length_m) or length_m <= 0.0:
        raise RuntimeError("river_estuary_head_reach_zero_length")
    station_m = float(geometry.project(point))
    delta_m = min(max(30.0, 2.0 * float(pixel_size_m)), 0.25 * length_m)
    before = geometry.interpolate(max(0.0, station_m - delta_m))
    after = geometry.interpolate(min(length_m, station_m + delta_m))
    dx = float(after.x - before.x)
    dy = float(after.y - before.y)
    norm = float(np.hypot(dx, dy))
    if not np.isfinite(norm) or norm <= 0.0:
        raise RuntimeError("river_estuary_head_reach_tangent_unavailable")
    return dx / norm, dy / norm


def _walk_to_channel_bank(
    *,
    channel: np.ndarray,
    transform,
    origin_x: float,
    origin_y: float,
    unit_x: float,
    unit_y: float,
    step_m: float,
    sign: float,
) -> tuple[float, float]:
    """Walk from the detected centerline point to just outside one channel bank."""

    max_steps = int(np.ceil(np.hypot(channel.shape[0], channel.shape[1]) * 2.0)) + 4
    for index in range(1, max_steps + 1):
        distance_m = float(index) * float(step_m)
        x = float(origin_x + sign * unit_x * distance_m)
        y = float(origin_y + sign * unit_y * distance_m)
        rr, cc = cast(tuple[int, int], rowcol(transform, x, y))
        rr = int(rr)
        cc = int(cc)
        if rr < 0 or cc < 0 or rr >= channel.shape[0] or cc >= channel.shape[1]:
            return x, y
        if not bool(channel[rr, cc]):
            return x, y
    raise RuntimeError("river_estuary_cross_channel_bank_not_found")


def _outlet_side_estuary_mask(
    *,
    channel: np.ndarray,
    transform,
    flows: gpd.GeoDataFrame,
    outlet_pixel: tuple[int, int],
    detection: dict[str, Any],
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> np.ndarray:
    """Cut the channel at the detected head and return its outlet-side component.

    The cut is geometric rather than NHDArea-zone based because one canonical
    Stream/River polygon can legitimately span both the fluvial river and the
    estuary. A temporary raster barrier is drawn bank-to-bank normal to the
    mainstem and dilated to close diagonal leaks. The outlet-connected
    component of the cut channel is the estuary.
    """

    flow_keys = pd.Series(
        [canonical_edge_id_value(row) for _, row in flows.iterrows()],
        index=flows.index,
        dtype=object,
    )
    head_rows = flows.loc[flow_keys.astype(str) == str(detection["edge_id"])]
    if len(head_rows) != 1:
        raise RuntimeError("river_estuary_head_canonical_edge_not_unique")
    head_geometry = head_rows.iloc[0].geometry
    head_point = Point(float(detection["x"]), float(detection["y"]))
    tangent_x, tangent_y = _reach_tangent_at_point(
        head_geometry,
        head_point,
        pixel_size_m=max(float(pixel_size_x_m), float(pixel_size_y_m)),
    )
    # Perpendicular to the local mainstem direction.
    normal_x = -tangent_y
    normal_y = tangent_x
    step_m = max(0.5 * min(float(pixel_size_x_m), float(pixel_size_y_m)), 0.25)
    left = _walk_to_channel_bank(
        channel=channel,
        transform=transform,
        origin_x=float(head_point.x),
        origin_y=float(head_point.y),
        unit_x=normal_x,
        unit_y=normal_y,
        step_m=step_m,
        sign=-1.0,
    )
    right = _walk_to_channel_bank(
        channel=channel,
        transform=transform,
        origin_x=float(head_point.x),
        origin_y=float(head_point.y),
        unit_x=normal_x,
        unit_y=normal_y,
        step_m=step_m,
        sign=1.0,
    )
    barrier = rasterize(
        [(LineString([left, right]), 1)],
        out_shape=channel.shape,
        transform=transform,
        fill=0,
        default_value=1,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)
    # Rasterized diagonal lines can leave corner-touching leaks under the
    # workflow's 8-neighbor water connectivity.  One grid-cell dilation makes
    # the temporary barrier topologically closed; it is not removed from the
    # published channel and becomes part of the short transition instead.
    barrier = binary_dilation(barrier, structure=np.ones((3, 3), dtype=bool)) & channel
    cut_channel = channel & ~barrier
    labels, _ = label(cut_channel, structure=np.ones((3, 3), dtype=np.uint8))

    outlet_row, outlet_col = outlet_pixel
    if (
        outlet_row < 0
        or outlet_col < 0
        or outlet_row >= channel.shape[0]
        or outlet_col >= channel.shape[1]
    ):
        raise RuntimeError("river_estuary_outlet_sample_outside_channel_grid")
    outlet_label = int(labels[outlet_row, outlet_col])
    if outlet_label <= 0:
        raise RuntimeError("river_estuary_outlet_component_not_found")

    estuary = labels == outlet_label
    # A smaller outlet component is not sufficient: the temporary barrier
    # removes cells even if a side channel bypasses it. Compare only cells
    # that belonged to the original outlet component, excluding the barrier.
    original_labels, _ = label(channel, structure=np.ones((3, 3), dtype=np.uint8))
    original_outlet = original_labels[outlet_row, outlet_col]
    remaining = (original_labels == original_outlet) & cut_channel & ~estuary
    if not np.any(remaining):
        raise RuntimeError(
            "river_estuary_cross_channel_cut_failed_to_partition_channel"
        )
    return estuary


def _confined_mapped_estuary(
    mapped: np.ndarray,
    channel: np.ndarray,
    samples: pd.DataFrame,
    *,
    transform,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> np.ndarray:
    """Recover mapped tidal channel components only with positive width evidence.

    Use the existing threefold width rule and upstream reference, not an
    absolute channel width. A broad or poorly sampled component is kept out
    as a whole, rather than admitting narrow strips around its edges.
    """
    recovered = np.zeros_like(mapped, dtype=bool)
    if samples.empty or not np.any(mapped):
        return recovered
    progress = samples["progress_downstream_m"].to_numpy(dtype=float)
    if progress[-1] - progress[0] < 2 * _MIN_PROFILE_SIDE_M:
        return recovered
    rr, cc = cast(
        tuple[np.ndarray, np.ndarray],
        rowcol(
            transform,
            cast(Sequence[float], samples["x"].to_numpy()),
            cast(Sequence[float], samples["y"].to_numpy()),
        ),
    )
    rr, cc = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    # Width samples are already in the channel and on the working grid.
    # Require a fluvial reference upstream of the first mapped tidal sample.
    tidal = mapped[rr, cc]
    if not tidal.any():
        return recovered
    first = int(np.flatnonzero(tidal)[0])
    upstream = progress < progress[first]
    if (
        upstream.sum() < 3
        or progress[first] - progress[0] < _MIN_PROFILE_SIDE_M
        or np.any(np.diff(progress[: first + 1]) > _WIDTH_PROFILE_WINDOW_M)
    ):
        return recovered
    smoothed = _running_median(
        progress, samples["width_m"].to_numpy(dtype=float), _WIDTH_PROFILE_WINDOW_M
    )
    reference = float(np.median(smoothed[upstream]))
    if not np.isfinite(reference) or reference <= 0:
        return recovered
    threshold = _ESTUARY_WIDTH_RATIO * reference
    labels, _ = label(mapped, structure=np.ones((3, 3), dtype=np.uint8))
    # A width test across the entire mapped component avoids admitting the
    # banks of a wide basin merely because their local edge distance is small.
    widths = 2 * distance_transform_edt(
        channel, sampling=(pixel_size_y_m, pixel_size_x_m)
    )
    sample_labels = labels[rr, cc]
    for component in np.unique(sample_labels[sample_labels > 0]):
        hits = sample_labels == component
        positions = progress[hits]
        if positions.size < 3 or positions[-1] - positions[0] < _MIN_PROFILE_SIDE_M:
            continue
        # Do not infer width across gaps in the observed mainstem profile.
        if np.any(np.diff(positions) > _WIDTH_PROFILE_WINDOW_M):
            continue
        region = labels == component
        if float(np.max(widths[region])) < threshold:
            recovered |= region
    return recovered


def automatic_estuary_masks(
    channel: np.ndarray,
    canonical_network_gpkg: Path,
    *,
    transform,
    target_crs,
    outlet_seed: np.ndarray,
    mapped_estuary: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the downstream estuary and nearby transition on the channel grid.

    The caller owns mask publication and final water eligibility. Neither the
    channel nor marine seed array is modified.
    """
    log = logging.getLogger(__name__)
    shape = channel.shape
    if outlet_seed.shape != shape:
        raise ValueError("River channel and marine seed grids must match")
    pixel_size_x_m, pixel_size_y_m = abs(transform.a), abs(transform.e)
    if mapped_estuary is not None and mapped_estuary.shape != shape:
        raise ValueError("River channel and mapped estuary grids must match")
    mapped = (
        np.zeros(shape, dtype=bool)
        if mapped_estuary is None
        else mapped_estuary & channel
    )
    coastal_seed = outlet_seed | mapped

    estuary = np.zeros(shape, dtype=bool)
    detection: dict[str, Any] | None = None
    reason = "no_coastal_connection"

    if np.any(channel) and np.any(coastal_seed):
        flows = gpd.read_file(canonical_network_gpkg, layer=RIVER_CANONICAL_FLOW_LAYER)
        flows = flows.loc[flows.geometry.notna() & ~flows.geometry.is_empty].copy()
        flows = nhdarea_supported_reaches(flows)
        if flows.crs is None or target_crs is None:
            raise RuntimeError("river_estuary_detection_missing_crs")
        if str(flows.crs) != str(target_crs):
            flows = flows.to_crs(target_crs)
        flows = flows.reset_index(drop=True)
        mainstem = _select_outlet_mainstem(flows)
        samples = _sample_mainstem_widths(
            mainstem,
            channel=channel,
            transform=transform,
            pixel_size_x_m=pixel_size_x_m,
            pixel_size_y_m=pixel_size_y_m,
        )

        if not samples.empty:
            distance_to_coastal_seed_m = cast(
                np.ndarray,
                distance_transform_edt(
                    ~coastal_seed,
                    sampling=(float(pixel_size_y_m), float(pixel_size_x_m)),
                ),
            )
            # Samples have finite outlet distances and numeric x/y columns.
            # Use the first minimum (the same outlet chosen by pandas idxmin)
            # once, for both the coastal check and the downstream partition.
            outlet_index = int(
                samples["distance_to_outlet_m"].to_numpy(dtype=float).argmin()
            )
            x, y = samples[["x", "y"]].to_numpy(dtype=float)[outlet_index]
            rr, cc = cast(tuple[int, int], rowcol(transform, float(x), float(y)))
            outlet_pixel = (int(rr), int(cc))
            outlet_row, outlet_col = outlet_pixel
            outlet_distance_m = (
                float(distance_to_coastal_seed_m[outlet_row, outlet_col])
                if 0 <= outlet_row < shape[0] and 0 <= outlet_col < shape[1]
                else float("inf")
            )
            connect_limit_m = 200.0
            # Include one raster half-diagonal so a line ending on the coastal
            # cell boundary is not rejected solely by pixel-center geometry.
            grid_tolerance_m = 0.5 * float(np.hypot(pixel_size_x_m, pixel_size_y_m))
            if outlet_distance_m <= connect_limit_m + grid_tolerance_m:
                detection = _detect_width_transition(samples)
                reason = (
                    "no_sustained_threefold_widening"
                    if detection is None
                    else "detected"
                )
            else:
                reason = "mainstem_outlet_not_coastal_connected"

            if detection is not None:
                estuary = _outlet_side_estuary_mask(
                    channel=channel,
                    transform=transform,
                    flows=flows,
                    outlet_pixel=outlet_pixel,
                    detection=detection,
                    pixel_size_x_m=pixel_size_x_m,
                    pixel_size_y_m=pixel_size_y_m,
                )

            if outlet_distance_m <= connect_limit_m + grid_tolerance_m:
                recovered = _confined_mapped_estuary(
                    mapped & ~estuary,
                    channel & ~estuary,
                    samples,
                    transform=transform,
                    pixel_size_x_m=pixel_size_x_m,
                    pixel_size_y_m=pixel_size_y_m,
                )
                mapped &= ~recovered
                log.info(
                    "[RIVER][ESTUARY] confined_mapped_cells_retained=%d",
                    int(recovered.sum()),
                )

    geometric_estuary = estuary.copy()
    estuary |= mapped
    transition_distance_m = 500.0
    if np.any(geometric_estuary) and transition_distance_m > 0.0:
        distance_to_estuary_m = distance_transform_edt(
            ~geometric_estuary,
            sampling=(float(pixel_size_y_m), float(pixel_size_x_m)),
        )
        transition = (
            channel & ~estuary & (distance_to_estuary_m <= transition_distance_m)
        )
    else:
        transition = np.zeros(shape, dtype=bool)

    if detection is None:
        log.info("[RIVER][ESTUARY] No automatic estuary head (%s).", reason)
    else:
        log.info(
            "[RIVER][ESTUARY] Automatic estuary head: edge=%s reach=%s distance_to_outlet_m=%.1f "
            "reference_width_m=%.1f local_width_m=%.1f ratio=%.2f "
            "clipped_pixels=%d remaining_river_pixels=%d",
            detection["edge_id"],
            detection["reach_id"],
            detection["distance_to_outlet_m"],
            detection["reference_width_m"],
            detection["local_width_m"],
            detection["width_ratio"],
            int(np.count_nonzero(estuary)),
            int(np.count_nonzero(channel & ~estuary)),
        )
    return estuary, transition


__all__ = ["automatic_estuary_masks"]
