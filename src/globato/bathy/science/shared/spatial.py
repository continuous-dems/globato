"""Canonical AOI parsing, working-CRS selection, and point reprojection.

AOI strings use the workflow command-line order ``W/E/S/N``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Tuple


def _parse_aoi_core(aoi: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    """Parse an AOI string into validated ``(W, E, S, N)`` bounds.

    Commas, slashes, and whitespace are accepted as separators. Invalid,
    non-finite, reversed, or out-of-range geographic bounds return ``None``.
    Bounds are never silently reordered because doing so can select a different
    study area than the operator requested.
    """
    if aoi in (None, ""):
        return None
    parts = [part for part in re.split(r"[,/\s]+", str(aoi).strip()) if part]
    if len(parts) != 4:
        return None
    try:
        west, east, south, north = (float(part) for part in parts)
    except (ValueError, TypeError):
        return None
    if not all(math.isfinite(value) for value in (west, east, south, north)):
        return None
    if not (-180.0 <= west < east <= 180.0):
        return None
    if not (-90.0 <= south < north <= 90.0):
        return None
    return west, east, south, north


def require_aoi_wesn(aoi: str) -> Tuple[float, float, float, float]:
    """Return validated AOI bounds or raise one consistent ``ValueError``."""

    result = _parse_aoi_core(aoi)
    if result is None:
        raise ValueError(
            f"Cannot parse AOI string: {aoi!r} "
            "(expected finite geographic W/E/S/N with W < E and S < N)"
        )
    return result


def format_aoi_wesn(bounds: Tuple[float, float, float, float]) -> str:
    """Format validated W/E/S/N bounds for stable commands and cache keys."""

    west, east, south, north = require_aoi_wesn(
        "/".join(str(value) for value in bounds)
    )
    values = tuple(
        0.0 if value == 0.0 else value for value in (west, east, south, north)
    )
    return "/".join(f"{value:.12g}" for value in values)


def aoi_contains(
    container_aoi: str,
    reference_aoi: str,
    *,
    tolerance: float = 1.0e-9,
) -> bool:
    """Return whether one validated AOI fully contains another."""

    container_w, container_e, container_s, container_n = require_aoi_wesn(container_aoi)
    reference_w, reference_e, reference_s, reference_n = require_aoi_wesn(reference_aoi)
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(
            f"aoi_containment_tolerance_must_be_nonnegative_finite:{tolerance}"
        )
    return bool(
        container_w <= reference_w + tol
        and container_e >= reference_e - tol
        and container_s <= reference_s + tol
        and container_n >= reference_n - tol
    )


def aoi_geometry(aoi: str, crs: Any, *, src_crs: str = "EPSG:4326"):
    """Transform the geographic AOI polygon, not its projected envelope.

    Callers specify the geographic datum of the bounds explicitly when it
    differs from WGS84.
    """
    from fetchez.spatial import Region, normalize_geometry

    region = Region(*require_aoi_wesn(aoi), srs=src_crs)
    return normalize_geometry(region, dst_crs=crs)


def project_aoi_bounds(
    aoi: str,
    dst_crs: str,
    *,
    src_crs: str = "EPSG:4269",
) -> tuple[float, float, float, float]:
    """Project validated geographic AOI bounds into ``dst_crs``."""

    from pyproj import Transformer

    west, east, south, north = require_aoi_wesn(aoi)
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs, ys = transformer.transform(
        [west, east, west, east],
        [south, south, north, north],
    )
    projected = tuple(float(value) for value in (*xs, *ys))
    if not all(math.isfinite(value) for value in projected):
        raise ValueError(f"aoi_projection_produced_nonfinite_bounds:{aoi}:{dst_crs}")
    return (
        min(projected[:4]),
        min(projected[4:]),
        max(projected[:4]),
        max(projected[4:]),
    )


def align_bounds_outward(
    bounds: tuple[float, float, float, float],
    resolution: float,
) -> tuple[float, float, float, float]:
    """Snap left/bottom down and right/top up to a positive grid resolution."""

    left, bottom, right, top = (float(value) for value in bounds)
    res = float(resolution)
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError(f"grid_resolution_must_be_positive:{resolution}")
    if not all(math.isfinite(value) for value in (left, bottom, right, top)):
        raise ValueError(f"grid_bounds_must_be_finite:{bounds}")
    if right <= left or top <= bottom:
        raise ValueError(f"grid_bounds_must_be_ordered:{bounds}")
    return (
        math.floor(left / res) * res,
        math.floor(bottom / res) * res,
        math.ceil(right / res) * res,
        math.ceil(top / res) * res,
    )


def require_projected_metre_crs(value: str) -> str:
    from pyproj import CRS

    try:
        crs = CRS.from_user_input(value)
    except Exception as exc:
        raise ValueError(f"working_srs_invalid:{value}") from exc
    if not crs.is_projected:
        raise ValueError(f"working_srs_requires_projected_crs:{value}")
    axes = tuple(crs.axis_info or ())
    factors = [
        float(axis.unit_conversion_factor)
        for axis in axes[:2]
        if axis.unit_conversion_factor is not None
    ]
    if len(factors) < 2 or any(
        not math.isclose(factor, 1.0, rel_tol=0.0, abs_tol=1.0e-12)
        for factor in factors
    ):
        raise ValueError(f"working_srs_requires_metre_units:{value}")
    return crs.to_string()
