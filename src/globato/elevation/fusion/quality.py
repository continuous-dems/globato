"""
globato.elevation.fusion.quality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Local quality factors for finalized elevation statistics.

Unlike collection consistency QC, these factors modify only the published
mean-weight band. They are not sufficient-statistic reweighting operations.
"""

from __future__ import annotations
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import scipy.ndimage


def neighborhood_count(valid, *, radius):
    size = (radius * 2) + 1
    return scipy.ndimage.uniform_filter(
        valid.astype(np.float64), size=size, mode="nearest"
    ) * (size * size)


def count_scrutiny_factor(count, *, min_count, max_count):
    return np.clip((max_count - count) / (max_count - min_count), 0.0, 1.0)


def candidate_statistics(z, valid, candidate_rows, candidate_cols, *, radius, method):
    """
    Calculate robust local statistics only for candidate cells.

    The neighborhood windows are materialized only at candidate cells,
    avoiding a callback for every pixel in the chunk.

    Returns:
        tuple of ``(center, robust_scale, neighbor_count)`` arrays,
        each with one value per candidate cell.
    """

    size = (radius * 2) + 1

    masked = np.where(valid, z, np.nan)
    padded = np.pad(
        masked,
        radius,
        mode="edge",
    )

    windows = sliding_window_view(
        padded,
        (size, size),
    )
    windows = windows[candidate_rows, candidate_cols]

    # Explicitly exclude the target cell from its own neighborhood.
    center = radius
    windows = windows.copy()
    windows[:, center, center] = np.nan

    valid_count = np.sum(
        np.isfinite(windows),
        axis=(1, 2),
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )
        local_median = np.nanmedian(
            windows,
            axis=(1, 2),
        )

    if method == "iqr":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            q25, q75 = np.nanpercentile(
                windows,
                [25.0, 75.0],
                axis=(1, 2),
            )
        robust_scale = (q75 - q25) / 1.349
    else:
        deviations = np.abs(windows - local_median[:, None, None])
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            mad = np.nanmedian(
                deviations,
                axis=(1, 2),
            )
        robust_scale = 1.4826 * mad

    return local_median, robust_scale, valid_count


def support_factor(count, valid, *, radius=5, floor=0.5, power=0.5, min_neighbors=4):
    """Relative support multiplier for a buffered window."""
    count = np.asarray(count, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if count.ndim != 2 or valid.shape != count.shape:
        raise ValueError("Count and validity must share a 2D shape")

    if (
        radius < 1
        or min_neighbors < 1
        or not 0 <= floor <= 1
        or not np.isfinite(power)
        or power <= 0
    ):
        raise ValueError("Invalid local support settings")

    size = (radius * 2) + 1

    count_values = np.where(valid, count, 0.0)

    local_count_sum = scipy.ndimage.uniform_filter(
        count_values,
        size=size,
        mode="nearest",
    ) * (size * size)

    local_valid_count = neighborhood_count(valid, radius=radius)
    sufficient = local_valid_count >= min_neighbors

    local_mean_count = np.divide(
        local_count_sum,
        local_valid_count,
        out=np.full_like(local_count_sum, np.nan),
        where=local_valid_count > 0,
    )

    relative_support = np.divide(
        count,
        local_mean_count,
        out=np.ones_like(count),
        where=np.isfinite(local_mean_count) & (local_mean_count > 0),
    )

    weak_support = np.clip(
        np.where(np.isfinite(relative_support), relative_support, 1.0),
        0.0,
        1.0,
    )

    support_factor = floor + ((1.0 - floor) * np.power(weak_support, power))

    support_factor = np.where(
        valid & sufficient,
        support_factor,
        1.0,
    )

    return support_factor


def consistency_factor(
    z,
    count,
    valid,
    *,
    radius=5,
    floor=0.5,
    method="mad",
    sigma=3.0,
    min_count=1,
    max_count=4,
    max_residual=20.0,
    min_neighbors=8,
):
    """Robust local elevation multiplier for a buffered window."""
    z = np.asarray(z, dtype=np.float64)
    count = np.asarray(count, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if z.ndim != 2 or count.shape != z.shape or valid.shape != z.shape:
        raise ValueError("Elevation, count and validity must share a 2D shape")

    if (
        method not in {"mad", "iqr"}
        or radius < 1
        or min_neighbors < 1
        or not 0 <= floor <= 1
    ):
        raise ValueError("Invalid local consistency settings")

    if (
        not np.all(np.isfinite([sigma, min_count, max_count, max_residual]))
        or sigma <= 0
        or min_count < 0
        or max_count <= min_count
        or max_residual <= 0
    ):
        raise ValueError("Invalid local consistency thresholds")

    factors = np.ones(count.shape, dtype=np.float64)
    # Identify the only cells that can possibly be changed.
    # Cells at/above max_count never enter the neighborhood
    # calculation at all.
    candidate_mask = valid & (count < max_count) & (count >= min_count)

    if not np.any(candidate_mask):
        return factors

    candidate_rows, candidate_cols = np.where(candidate_mask)

    local_center, robust_scale, neighbor_count = candidate_statistics(
        z,
        valid,
        candidate_rows,
        candidate_cols,
        radius=radius,
        method=method,
    )

    sufficient = neighbor_count >= min_neighbors

    target_z = z[candidate_rows, candidate_cols]
    residual = np.abs(target_z - local_center)

    # Avoid zero/near-zero robust scales while retaining absolute
    # residual sensitivity in very flat neighborhoods.
    scale_floor = max_residual / sigma
    robust_scale = np.maximum(
        robust_scale,
        scale_floor,
    )

    robust_score = residual / robust_scale

    excess = np.maximum(
        robust_score - sigma,
        0.0,
    )

    sigma_strength = np.clip(
        excess / sigma,
        0.0,
        1.0,
    )

    residual_strength = np.clip(
        residual / max_residual,
        0.0,
        1.0,
    )

    outlier_strength = np.maximum(
        sigma_strength,
        residual_strength,
    )

    scrutiny = count_scrutiny_factor(
        count[candidate_rows, candidate_cols],
        min_count=min_count,
        max_count=max_count,
    )

    penalty_strength = outlier_strength * scrutiny

    consistency_factor = 1.0 - ((1.0 - floor) * penalty_strength)

    apply = sufficient & np.isfinite(consistency_factor)

    factors[candidate_rows, candidate_cols] = np.where(apply, consistency_factor, 1.0)
    return factors


def finalized_quality_factor(final, *, kind="consistency", **kwargs):
    """Compute a local weight factor for FinalizedFusion; does not mutate it."""
    valid = (
        final.valid
        & np.isfinite(final.z)
        & np.isfinite(final.count)
        & np.isfinite(final.weight)
        & (final.count > 0)
        & (final.weight > 0)
    )
    if kind == "support":
        return support_factor(final.count, valid, **kwargs)

    if kind == "consistency":
        return consistency_factor(final.z, final.count, valid, **kwargs)

    raise ValueError("Unknown finalized quality kind")
