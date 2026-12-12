"""plane_protection fits the plane only at candidate cells; its result must be
bitwise identical to the whole-array version it replaced (kept here)."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from globato.qc.stack import plane


def _sum(a, wy, wx):
    return ndi.correlate1d(
        ndi.correlate1d(a, wx, axis=1, mode="constant", cval=0),
        wy,
        axis=0,
        mode="constant",
        cval=0,
    )


def whole_array_protection(z, valid, candidates, tolerance):
    """The previous plane.plane_protection (protect mask only)."""
    z = np.asarray(z, "float64")
    valid = np.asarray(valid, bool) & np.isfinite(z)
    use = valid & ~np.asarray(candidates, bool)
    w = use.astype("float64")
    v = np.where(use, z, 0.0)
    x = np.arange(-plane.PLANE_RADIUS, plane.PLANE_RADIUS + 1, dtype="float64")
    one = np.ones_like(x)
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
    ax = np.divide(xz * yy - yz * xy, determinant, out=np.zeros_like(z), where=rank)
    ay = np.divide(yz * xx - xz * xy, determinant, out=np.zeros_like(z), where=rank)
    predicted = (sz - ax * sx - ay * sy) / den
    residual_ss = _sum(v * v, one, one) - sz * sz / den - ax * xz - ay * yz
    rms = np.sqrt(np.maximum(residual_ss, 0.0) / den)
    support = (n >= plane.MIN_PLANE_CELLS) & rank & (rms <= tolerance)
    for ys in (x < 0, x > 0):
        for xs in (x < 0, x > 0):
            support &= _sum(w, ys.astype(float), xs.astype(float)) >= 2
    return (
        np.asarray(candidates, bool)
        & valid
        & support
        & (np.abs(z - predicted) <= tolerance)
    )


def surface(seed, shape):
    """Tilted planes with noise, a ridge, sparse swaths and gaps (float32 like sources)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]].astype("float64")
    z = -500 + 0.3 * y - 0.7 * x + 15 * np.sin(x / 9.0) * (y > shape[0] / 2)
    z += rng.normal(0, rng.choice([0.2, 1.0, 3.0]), shape)
    valid = rng.random(shape) < rng.choice([0.3, 0.7, 0.95])
    valid[:, shape[1] // 3 : shape[1] // 3 + 6] = False  # a gap between swaths
    z[~valid] = np.nan
    candidates = rng.random(shape) < rng.choice([0.02, 0.15, 0.5])
    z[candidates] += rng.normal(0, 3, candidates.sum())  # some explainable, some not
    return z.astype("float32"), valid, candidates


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("tolerance", [plane.TOLERANCE_M, 0.5, 4.0])
def test_candidate_plane_matches_whole_array(seed, tolerance):
    z, valid, candidates = surface(seed, (97, 131))
    expected = whole_array_protection(z, valid, candidates, tolerance)
    actual = plane.plane_protection(z, valid, candidates, tolerance, chunk=500)
    np.testing.assert_array_equal(actual, expected)


def test_candidate_plane_protects_explained_cells_only():
    rng = np.random.default_rng(7)
    y, x = np.mgrid[:80, :80].astype("float64")
    z = -300 + 0.4 * y - 0.2 * x + rng.normal(0, 0.1, y.shape)
    valid = np.ones(z.shape, bool)
    candidates = np.zeros(z.shape, bool)
    candidates[10:70:6, 10:70:6] = True
    near = candidates.copy()
    near[:, 10:40] = False  # left half: on the plane (+0.5 m); right half: +10 m
    z[candidates & ~near] += 0.5
    z[near] += 10.0
    protect = plane.plane_protection(z.astype("float32"), valid, candidates)
    np.testing.assert_array_equal(protect, candidates & ~near)
    np.testing.assert_array_equal(
        protect,
        whole_array_protection(
            z.astype("float32"), valid, candidates, plane.TOLERANCE_M
        ),
    )


def test_no_candidates():
    z, valid, _ = surface(1, (40, 40))
    assert not plane.plane_protection(z, valid, np.zeros(z.shape, bool)).any()
