"""Cheap interpolated DEM geometry evidence, without reference surfaces or source survey labels.

Only measured sources are rejected later. This module never alters DEM depths.
"""

import numpy as np
from scipy import ndimage as ndi

# Public levels 1–3 use these cutoffs. A fixed broader set supplies protection
# evidence at every level; it is never exposed as a fourth filtering setting.
ELIGIBILITY_LEVEL = 4
LEVELS = {
    1: dict(local9=5.0, local25=8.0, flank=10.0, flank_similarity=16.0),
    2: dict(local9=3.5, local25=5.5, flank=7.0, flank_similarity=19.0),
    3: dict(local9=2.625, local25=4.125, flank=5.25, flank_similarity=19.0),
    4: dict(local9=1.75, local25=2.75, flank=3.5, flank_similarity=19.0),
}


def shift(a, dy, dx):
    """Never count rolled opposite-edge neighbors."""
    out = np.roll(a, (dy, dx), (0, 1)).copy()
    if dy > 0:
        out[:dy, :] = np.nan
    if dy < 0:
        out[dy:, :] = np.nan
    if dx > 0:
        out[:, :dx] = np.nan
    if dx < 0:
        out[:, dx:] = np.nan
    return out


DEFAULT_WINDOWS = (3, 9, 25)
DEFAULT_FLANKS = (4, 6, 9, 12)


def scaled_levels(scale=1.0):
    """Detection cutoffs with the metre thresholds scaled; similarity is fixed."""
    if scale == 1.0:
        return LEVELS
    return {
        level: dict(
            t,
            local9=t["local9"] * scale,
            local25=t["local25"] * scale,
            flank=t["flank"] * scale,
        )
        for level, t in LEVELS.items()
    }


def halo(windows=DEFAULT_WINDOWS, flanks=DEFAULT_FLANKS):
    """Cells of context every evidence operator needs around a block."""
    small, mid, large = windows
    return max(large // 2, mid // 2, max(flanks) + small // 2)


def _median_at(filled, size, rows, cols, chunk=4096):
    """``ndi.median_filter(filled, size, mode="nearest")`` at the given cells only.

    For an odd ``size`` the window holds an odd number of values, so the median
    is the middle value itself: the same float32 that the full filter gives.
    """
    half = size // 2
    padded = np.pad(filled, half, mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    middle = size * size // 2
    out = np.empty(rows.size, dtype=filled.dtype)
    for i in range(0, rows.size, chunk):
        window = patches[rows[i : i + chunk], cols[i : i + chunk]].reshape(
            -1, size * size
        )
        out[i : i + chunk] = np.partition(window, middle, axis=1)[:, middle]
    return out


def evidence(
    z,
    valid=None,
    levels=None,
    windows=DEFAULT_WINDOWS,
    flanks=DEFAULT_FLANKS,
    depth_crossover=0.0,
):
    """Removal-candidate masks per level.

    Window sizes are in grid cells; thresholds in ``levels`` are metres. A cell
    is flagged at a level when it departs from both the ``mid`` (9x9) and the
    ``large`` (25x25) median (local), or when at least two flank pairs agree it
    sits off their line and it departs from the large median by 3/4 of the
    local threshold (line).

    The large median is the expensive part, so it is taken only at cells that
    pass the other test at the loosest level given (both rules need one), which
    is usually a few percent of the block. The masks are the same as with the
    full filter.
    """
    levels = LEVELS if levels is None else levels
    small, mid, large = windows
    z = np.asarray(z, dtype="float32")
    valid = (
        np.isfinite(z)
        if valid is None
        else (np.asarray(valid, dtype=bool) & np.isfinite(z))
    )
    if not valid.any():
        raise ValueError("No valid DEM cells")
    # Nearest valid value is only an edge-padding aid; never publish pad as data.
    if not valid.all():
        locations = ndi.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = z[tuple(locations)]
    else:
        filled = z
    m3 = ndi.median_filter(filled, size=small, mode="nearest")
    m9 = ndi.median_filter(filled, size=mid, mode="nearest")
    local9 = np.abs(filled - m9)
    # Depth scaling: thresholds grow with the local median depth below the
    # crossover (scale 1 above it and on land), so deep-water noise that is a
    # small fraction of the depth is not taken for a blunder.
    if depth_crossover:
        scale = np.maximum(1.0, -m9 / np.float32(depth_crossover)).astype("float32")
    else:
        scale = None

    def lim(value, at=None):
        if scale is None:
            return value
        return value * (scale if at is None else scale[at])

    coherent_hits = {i: np.zeros(z.shape, dtype="uint8") for i in levels}
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for distance in flanks:
            lf = shift(m3, dr * distance, dc * distance)
            rt = shift(m3, -dr * distance, -dc * distance)
            offset = np.abs(filled - 0.5 * (lf + rt))
            flank_agreement = np.abs(lf - rt)
            for level, t in levels.items():
                hit = (offset >= lim(t["flank"])) & (
                    flank_agreement <= t["flank_similarity"]
                )
                coherent_hits[level] += hit.astype("uint8")
    # A level's local/line rule can only hold where these pre-tests pass at
    # that level, and each level passes only where some level does.
    pretest = {
        level: (local9 >= lim(t["local9"])) | (coherent_hits[level] >= 2)
        for level, t in levels.items()
    }
    candidates = np.zeros(z.shape, dtype=bool)
    for level in levels:
        candidates |= pretest[level]
    candidates &= valid
    rows, cols = np.nonzero(candidates)
    residual = np.abs(filled[rows, cols] - _median_at(filled, large, rows, cols))
    masks = {}
    for level, t in levels.items():
        at = (rows, cols)
        local = (local9[rows, cols] >= lim(t["local9"], at)) & (
            residual >= lim(t["local25"], at)
        )
        line = (coherent_hits[level][rows, cols] >= 2) & (
            residual >= lim(t["local25"], at) * 0.75
        )
        mask = np.zeros(z.shape, dtype=bool)
        mask[rows, cols] = local | line
        masks[level] = mask
    if not all(
        np.all(masks[a] <= masks[b]) for a, b in zip(sorted(masks), sorted(masks)[1:])
    ):
        raise RuntimeError("Aggressiveness masks must be nested")
    return dict(masks=masks)
