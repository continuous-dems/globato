"""Measured-source terrain explanations using surviving ORIGINAL source cells only.

A supported explanation is a veto, never an instruction to remove a cell.
The fixed tests do not change with aggressiveness. No reference surface, DEM smoothing,
measurement-density veto, or survey-count requirement enters these tests.
"""

import numpy as np

TOLERANCE_M = 1.75  # Fixed evidence tolerance, independent of filtering level.
PLANE_RADIUS = 4
MIN_PLANE_CELLS = 12


def _correlate_centre(p, w):
    """``ndi.correlate1d(..., w)`` at the centre of the last axis of ``p``.

    Adds the terms in the same order as SciPy (which pairs mirrored terms for
    symmetric and antisymmetric weights), so the result is bitwise identical
    to correlating the whole array.
    """
    r = len(w) // 2
    eps = np.finfo("float64").eps
    symmetric = all(abs(w[r + i] - w[r - i]) <= eps for i in range(1, r + 1))
    antisymmetric = not symmetric and all(
        abs(w[r + i] + w[r - i]) <= eps for i in range(1, r + 1)
    )
    if symmetric or antisymmetric:
        out = p[..., r] * w[r]
        for j in range(-r, 0):
            pair = (
                p[..., r + j] + p[..., r - j]
                if symmetric
                else p[..., r + j] - p[..., r - j]
            )
            out = out + pair * w[r + j]
        return out
    out = p[..., 2 * r] * w[2 * r]
    for j in range(-r, r):
        out = out + p[..., r + j] * w[r + j]
    return out


def _sum(p, wy, wx):
    """Weighted window sums at the patch centres: columns (wx), then rows (wy)."""
    return _correlate_centre(_correlate_centre(p, wx), wy)


def plane_protection(z, valid, candidates, tolerance=TOLERANCE_M, chunk=8192):
    """Centered least-squares plane outside flagged cells, checked for support.

    This is not an iterative robust regression: excluding the suspect cells,
    requiring four-quadrant support and bounding fit RMS guard its applicability.

    The plane is fitted only at candidate cells, the only cells it can protect,
    from the (2 * PLANE_RADIUS + 1)^2 window around each (cells outside the
    array count as missing). The sums are the same as correlating the whole
    array, so the result is too.
    """
    z = np.asarray(z, "float64")
    valid = np.asarray(valid, bool) & np.isfinite(z)
    candidates = np.asarray(candidates, bool)
    protect = np.zeros(z.shape, bool)
    rows, cols = np.nonzero(candidates & valid)
    if not rows.size:
        return protect
    use = valid & ~candidates
    r = PLANE_RADIUS
    size = 2 * r + 1
    w_all = np.pad(use.astype("float64"), r)
    v_all = np.pad(np.where(use, z, 0.0), r)
    w_windows = np.lib.stride_tricks.sliding_window_view(w_all, (size, size))
    v_windows = np.lib.stride_tricks.sliding_window_view(v_all, (size, size))
    x = np.arange(-r, r + 1, dtype="float64")
    one = np.ones_like(x)
    quadrants = [
        (ys.astype("float64"), xs.astype("float64"))
        for ys in (x < 0, x > 0)
        for xs in (x < 0, x > 0)
    ]
    for i in range(0, rows.size, chunk):
        at = (rows[i : i + chunk], cols[i : i + chunk])
        w = w_windows[at]
        v = v_windows[at]
        n = _sum(w, one, one)
        den = np.maximum(n, 1.0)
        sx = _sum(w, one, x)
        sy = _sum(w, x, one)
        xx = _sum(w, one, x * x) - sx * sx / den
        yy = _sum(w, x * x, one) - sy * sy / den
        xy = _sum(w, x, x) - sx * sy / den
        sz = _sum(v, one, one)
        xz = _sum(v, one, x) - sx * sz / den
        yz = _sum(v, x, one) - sy * sz / den
        determinant = xx * yy - xy * xy
        rank = determinant > 1e-8 * np.maximum(xx * yy, 1.0)
        ax = np.divide(
            xz * yy - yz * xy, determinant, out=np.zeros_like(den), where=rank
        )
        ay = np.divide(
            yz * xx - xz * xy, determinant, out=np.zeros_like(den), where=rank
        )
        predicted = (sz - ax * sx - ay * sy) / den
        residual_ss = _sum(v * v, one, one) - sz * sz / den - ax * xz - ay * yz
        rms = np.sqrt(np.maximum(residual_ss, 0.0) / den)
        support = (n >= MIN_PLANE_CELLS) & rank & (rms <= tolerance)
        for wy, wx in quadrants:
            support &= _sum(w, wy, wx) >= 2
        protect[at] = support & (np.abs(z[at] - predicted) <= tolerance)
    return protect
