"""Automatic river-to-estuary handoff from the canonical network.

The river provider owns one estuary decision: follow the outlet-connected
mainstem downstream, detect a sustained geometric widening, cut the canonical
network there, and remove the downstream network component from the river
prediction domain. Explicit OSM ocean and estuary cells establish coastal evidence; the
geometric rule is not a measured tidal limit. Near-ocean widening followed by
reconfinement is also supported. Mapped estuaries are retained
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
# Local widening is a fallback only, with closely sampled coastal context.
_LOCAL_COASTAL_DISTANCE_M = 1000.0
_LOCAL_MIN_WIDE_SPAN_M = 250.0
_LOCAL_MIN_RECONFINED_SPAN_M = 250.0
_LOCAL_MAX_SAMPLE_GAP_M = 125.0
# Geometric search limit, independent of the width detection rule.
_MAX_CUT_HALF_SPAN_M = 1000.0
_PARTITION_FAILURE = "river_estuary_cross_channel_cut_failed_to_partition_channel"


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


def _detect_width_transition(
    samples: pd.DataFrame, *, allow_local: bool = False
) -> dict[str, Any] | None:
    """Find sustained widening first, then a confined near-ocean widening."""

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
    local = False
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
        break
    else:
        if not allow_local:
            return None
        fallback_index = _local_widening_index(samples, progress, smoothed, threshold_m)
        if fallback_index is None:
            return None
        index = fallback_index
        local = True
    row = samples.iloc[index]
    local_width = float(smoothed[index])
    downstream = smoothed[index:]
    downstream = downstream[np.isfinite(downstream)]
    result: dict[str, Any] = {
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
    if local:
        result["detection_method"] = "local_coastal_widening"
    return result


def _local_widening_index(
    samples: pd.DataFrame,
    progress: np.ndarray,
    smoothed: np.ndarray,
    threshold_m: float,
) -> int | None:
    """Find a persistent wide reach with confined banks before and after it."""
    distance = samples["distance_to_outlet_m"].to_numpy(dtype=float)
    widths = samples["width_m"].to_numpy(dtype=float)
    if (
        not np.isfinite(progress).all()
        or not np.isfinite(widths).all()
        or np.any(widths <= 0)
        or not np.isfinite(distance).all()
        or not -1e-6 <= distance[-1] <= _LOCAL_MAX_SAMPLE_GAP_M
        or not np.allclose(
            distance + progress, distance[0] + progress[0], rtol=0, atol=1e-5
        )
    ):
        return None
    wide = smoothed >= threshold_m
    starts = np.flatnonzero(wide & np.r_[True, ~wide[:-1]])
    ends = np.flatnonzero(wide & np.r_[~wide[1:], True])
    for i, j in zip(starts, ends, strict=True):
        if (
            progress[i] - progress[0] < _MIN_PROFILE_SIDE_M
            or progress[-1] - progress[i] < _MIN_PROFILE_SIDE_M
            or distance[i] > _LOCAL_COASTAL_DISTANCE_M
            or progress[j] - progress[i] < _LOCAL_MIN_WIDE_SPAN_M
            or np.unique(progress[i : j + 1]).size < 3
            or j + 1 >= len(progress)
            or progress[-1] - progress[j + 1] < _LOCAL_MIN_RECONFINED_SPAN_M
        ):
            continue
        left = max(
            0,
            int(
                np.searchsorted(
                    progress, progress[i] - _MIN_PROFILE_SIDE_M, side="right"
                )
            )
            - 1,
        )
        # Gaps or another widening near either side are not positive evidence.
        if (
            progress[i] - progress[left] < _MIN_PROFILE_SIDE_M
            or np.any(np.diff(progress[left:]) > _LOCAL_MAX_SAMPLE_GAP_M)
            or not np.all(smoothed[left:i] < threshold_m)
            or not np.all(smoothed[j + 1 :] < threshold_m)
        ):
            continue
        return int(i)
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
    samples: pd.DataFrame | None = None,
) -> np.ndarray:
    """Cut the channel at the detected head and return its outlet-side component.

    The cut is geometric rather than NHDArea-zone based because one canonical
    Stream/River polygon can legitimately span both the fluvial river and the
    estuary. A temporary raster barrier is drawn bank-to-bank normal to the
    mainstem and dilated to close diagonal leaks. The outlet-connected
    component of the cut channel is the estuary. If the first cut fails,
    extend the same cross-section past connected side channels once. New
    fallback partitions must retain a connected upstream mainstem.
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
    endpoints = [
        _walk_to_channel_bank(
            channel=channel,
            transform=transform,
            origin_x=float(head_point.x),
            origin_y=float(head_point.y),
            unit_x=normal_x,
            unit_y=normal_y,
            step_m=step_m,
            sign=sign,
        )
        for sign in (-1.0, 1.0)
    ]
    outlet_row, outlet_col = outlet_pixel
    if not (0 <= outlet_row < channel.shape[0] and 0 <= outlet_col < channel.shape[1]):
        raise RuntimeError("river_estuary_outlet_sample_outside_channel_grid")
    connectivity = np.ones((3, 3), dtype=np.uint8)
    original, _ = label(channel, structure=connectivity)
    if original[outlet_pixel] == 0:
        raise RuntimeError("river_estuary_outlet_component_not_found")
    component = original == original[outlet_pixel]
    del original
    local = detection.get("detection_method") == "local_coastal_widening"
    margin = 3.0 * float(np.hypot(pixel_size_x_m, pixel_size_y_m))

    # Both cuts use the same rasterization, diagonal closure and connectivity.
    for extended in (False, True):
        if extended:
            if samples is None:
                break
            endpoints = []
            for sign in (-1.0, 1.0):
                endpoint = _channel_belt_endpoint(
                    channel,
                    component,
                    transform,
                    head_point,
                    normal_x * sign,
                    normal_y * sign,
                    step_m=0.5 * min(pixel_size_x_m, pixel_size_y_m),
                    clearance_m=margin,
                )
                if endpoint is None:
                    break
                endpoints.append(endpoint)
            if len(endpoints) != 2:
                break
        barrier = rasterize(
            [(LineString(endpoints), 1)],
            out_shape=channel.shape,
            transform=transform,
            fill=0,
            default_value=1,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        barrier = binary_dilation(barrier, structure=connectivity) & channel
        cut_channel = channel & ~barrier
        labels, _ = label(cut_channel, structure=connectivity)
        outlet_label = int(labels[outlet_pixel])
        if outlet_label <= 0:
            raise RuntimeError("river_estuary_outlet_component_not_found")
        estuary = labels == outlet_label
        if np.any(component & cut_channel & ~estuary):
            if not local and not extended:
                # Preserve successful historical cuts and their transition cells.
                return estuary
            if samples is not None:
                inland_label = _inland_component(
                    labels,
                    component,
                    samples,
                    detection,
                    outlet_label=outlet_label,
                    transform=transform,
                    margin=margin,
                )
                if inland_label is not None:
                    # Exclude cut cells and detached fragments conservatively.
                    # They are not independently identified as estuary.
                    inland = labels == inland_label
                    logging.getLogger(__name__).info(
                        "[RIVER][COASTAL_PARTITION] extended=%s inland=%d outlet=%d detached=%d cut=%d",
                        extended,
                        int(inland.sum()),
                        int(estuary.sum()),
                        int((component & cut_channel & ~inland & ~estuary).sum()),
                        int((component & barrier).sum()),
                    )
                    return component & ~inland
        # Release the first cut's full-grid arrays before attempting the second.
        del labels, cut_channel, barrier, estuary
    raise RuntimeError(_PARTITION_FAILURE)


def _channel_belt_endpoint(
    channel: np.ndarray,
    component: np.ndarray,
    transform,
    head: Point,
    unit_x: float,
    unit_y: float,
    *,
    step_m: float,
    clearance_m: float,
) -> tuple[float, float] | None:
    """Find a dry endpoint beyond the outermost connected wet intersection."""
    radius = _MAX_CUT_HALF_SPAN_M
    distances = np.linspace(0.0, radius, int(np.ceil(radius / step_m)) + 1)
    rr, cc = cast(
        tuple[np.ndarray, np.ndarray],
        rowcol(
            transform,
            cast(Sequence[float], head.x + unit_x * distances),
            cast(Sequence[float], head.y + unit_y * distances),
        ),
    )
    rr, cc = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    valid = (rr >= 0) & (rr < channel.shape[0]) & (cc >= 0) & (cc < channel.shape[1])
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(distances)
    rr, cc, distances = rr[:stop], cc[:stop], distances[:stop]
    wet = np.flatnonzero(component[rr, cc])
    if not wet.size:
        return None
    end = int(np.searchsorted(distances, distances[wet[-1]] + clearance_m))
    # A raster edge is not a dry bank. Do not end in unrelated water either.
    if end >= len(distances) or np.any(
        channel[rr[wet[-1] + 1 : end + 1], cc[wet[-1] + 1 : end + 1]]
    ):
        return None
    span = float(distances[end])
    return float(head.x + unit_x * span), float(head.y + unit_y * span)


def _inland_component(
    labels: np.ndarray,
    component: np.ndarray,
    samples: pd.DataFrame,
    detection: dict[str, Any],
    *,
    outlet_label: int,
    transform,
    margin: float,
) -> int | None:
    """Require connected mainstem samples on both correct sides of the cut."""
    rr, cc = cast(
        tuple[np.ndarray, np.ndarray],
        rowcol(
            transform,
            cast(Sequence[float], samples["x"].to_numpy(dtype=float)),
            cast(Sequence[float], samples["y"].to_numpy(dtype=float)),
        ),
    )
    rr, cc = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    if np.any((rr < 0) | (rr >= labels.shape[0]) | (cc < 0) | (cc >= labels.shape[1])):
        raise RuntimeError("river_estuary_mainstem_sample_outside_channel_grid")
    delta = samples["progress_downstream_m"].to_numpy(dtype=float) - float(
        detection["progress_downstream_m"]
    )
    upstream, downstream = delta < -margin, delta > margin
    if not upstream.any() or not downstream.any() or not np.all(component[rr, cc]):
        return None
    values = labels[rr, cc]
    inland = np.unique(values[upstream])
    if (
        inland.size != 1
        or inland[0] in (0, outlet_label)
        or not np.all(values[downstream] == outlet_label)
    ):
        return None
    return int(inland[0])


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
            del distance_to_coastal_seed_m
            connect_limit_m = 200.0
            # Include one raster half-diagonal so a line ending on the coastal
            # cell boundary is not rejected solely by pixel-center geometry.
            grid_tolerance_m = 0.5 * float(np.hypot(pixel_size_x_m, pixel_size_y_m))
            if outlet_distance_m <= connect_limit_m + grid_tolerance_m:
                # A mapped estuary alone must not enable the local-widening fallback.
                # Inspect only the marine proximity neighborhood, not another full grid.
                limit = connect_limit_m + grid_tolerance_m
                nr = int(np.ceil(limit / pixel_size_y_m))
                nc = int(np.ceil(limit / pixel_size_x_m))
                r0, r1 = max(0, outlet_row - nr), min(shape[0], outlet_row + nr + 1)
                c0, c1 = max(0, outlet_col - nc), min(shape[1], outlet_col + nc + 1)
                r, c = np.nonzero(outlet_seed[r0:r1, c0:c1])
                near_marine = bool(
                    np.any(
                        np.hypot(
                            (r + r0 - outlet_row) * pixel_size_y_m,
                            (c + c0 - outlet_col) * pixel_size_x_m,
                        )
                        <= limit
                    )
                )
                detection = _detect_width_transition(samples, allow_local=near_marine)
                reason = (
                    "no_sustained_threefold_widening"
                    if detection is None
                    else "detected"
                )
            else:
                reason = "mainstem_outlet_not_coastal_connected"

            if detection is not None:
                estuary = _outlet_side_estuary_mask(
                    samples=samples,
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

    if (
        detection is not None
        and detection.get("detection_method") == "local_coastal_widening"
    ):
        if not np.any(estuary) or not np.any(channel & ~estuary):
            raise RuntimeError("Coastal widening did not partition channel")
        log.info("[RIVER][COASTAL_WIDENING] %s", detection)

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
