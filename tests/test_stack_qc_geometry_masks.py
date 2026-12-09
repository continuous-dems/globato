"""geometry.evidence takes the 25x25 median only at candidate cells; the masks
must equal those of the full-filter version it replaced (kept here)."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from globato.qc.stack import geometry


def full_filter_masks(z, levels, windows, flanks):
    """The previous geometry.evidence: every median over the whole block."""
    small, mid, large = windows
    z = np.asarray(z, dtype="float32")
    valid = np.isfinite(z)
    if not valid.all():
        locations = ndi.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = z[tuple(locations)]
    else:
        filled = z
    m3 = ndi.median_filter(filled, size=small, mode="nearest")
    m9 = ndi.median_filter(filled, size=mid, mode="nearest")
    m25 = ndi.median_filter(filled, size=large, mode="nearest")
    residual = filled - m25
    hits = {i: np.zeros(z.shape, dtype="uint8") for i in levels}
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for distance in flanks:
            lf = geometry.shift(m3, dr * distance, dc * distance)
            rt = geometry.shift(m3, -dr * distance, -dc * distance)
            offset = np.abs(filled - 0.5 * (lf + rt))
            agreement = np.abs(lf - rt)
            for level, t in levels.items():
                hits[level] += (
                    (offset >= t["flank"]) & (agreement <= t["flank_similarity"])
                ).astype("uint8")
    masks = {}
    for level, t in levels.items():
        local = (np.abs(filled - m9) >= t["local9"]) & (
            np.abs(residual) >= t["local25"]
        )
        line = (hits[level] >= 2) & (np.abs(residual) >= t["local25"] * 0.75)
        masks[level] = (local | line) & valid
    return masks


def terrain(seed, shape=(300, 340), holes=True):
    """Slope + canyon + ridge + noise, with spikes, a trench line and gaps."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]].astype("float32")
    z = -800 + 0.9 * y - 0.4 * x
    z += 40 * np.exp(-(((x - 0.6 * y - 90) / 18) ** 2))  # ridge
    z -= 60 * np.exp(-(((x + 0.3 * y - 220) / 10) ** 2))  # canyon
    z += rng.normal(0, 0.8, shape)
    spikes = rng.random(shape) < 0.01
    z[spikes] += rng.choice([-1, 1], spikes.sum()) * rng.uniform(2, 30, spikes.sum())
    z[shape[0] // 2, 20 : shape[1] - 40] -= 6  # a one-cell trench (line rule)
    if holes:
        z[rng.random(shape) < 0.02] = np.nan
        z[40:70, 250:300] = np.nan
    return z.astype("float32")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "scale,windows,flanks",
    [
        (1.0, geometry.DEFAULT_WINDOWS, geometry.DEFAULT_FLANKS),
        (0.5, geometry.DEFAULT_WINDOWS, geometry.DEFAULT_FLANKS),
        (2.0, (3, 7, 15), (2, 3, 5)),
    ],
)
def test_candidate_median_matches_full_filter(seed, scale, windows, flanks):
    z = terrain(seed, holes=seed != 0)
    levels = geometry.scaled_levels(scale)
    expected = full_filter_masks(z, levels, windows, flanks)
    actual = geometry.evidence(z, levels=levels, windows=windows, flanks=flanks)[
        "masks"
    ]
    assert set(actual) == set(expected)
    flagged = 0
    for level in expected:
        np.testing.assert_array_equal(actual[level], expected[level])
        flagged += int(expected[level].sum())
    assert flagged > 0  # the fixture exercises both rules, not only empty masks


def test_candidate_median_is_the_filter_value():
    z = terrain(3, shape=(80, 90), holes=False)
    rows, cols = np.nonzero(np.ones(z.shape, bool))
    np.testing.assert_array_equal(
        geometry._median_at(z, 25, rows, cols, chunk=1000).reshape(z.shape),
        ndi.median_filter(z, size=25, mode="nearest"),
    )


def _spike(depth, height, seed=0):
    rng = np.random.default_rng(seed)
    z = (-depth + rng.normal(0, 0.2, (60, 60))).astype("float32")
    z[30, 30] -= height
    return z


@pytest.mark.parametrize("depth", [40.0, 400.0, 2000.0])
def test_depth_scaling_off_by_default_matches_fixed_thresholds(depth):
    z = _spike(depth, 12.0)
    fixed = geometry.evidence(z)["masks"]
    off = geometry.evidence(z, depth_crossover=0.0)["masks"]
    for level in fixed:
        np.testing.assert_array_equal(fixed[level], off[level])


@pytest.mark.parametrize("depth", [40.0, 400.0, 690.0])
def test_depth_scaling_changes_nothing_shallower_than_the_crossover(depth):
    z = _spike(depth, 12.0)
    fixed = geometry.evidence(z)["masks"]
    scaled = geometry.evidence(z, depth_crossover=700.0)["masks"]
    for level in fixed:
        np.testing.assert_array_equal(fixed[level], scaled[level])


def test_depth_scaling_raises_thresholds_in_deep_water():
    # At 2,000 m the level-2 local limit is 3.5 * 2000 / 700 = 10 m.
    level = 2
    for height, fixed_hit, scaled_hit in (
        (5.0, False, False),
        (8.0, True, False),
        (25.0, True, True),
    ):
        z = _spike(2000.0, height)
        assert geometry.evidence(z)["masks"][level][30, 30] == fixed_hit, height
        assert (
            geometry.evidence(z, depth_crossover=700.0)["masks"][level][30, 30]
            == scaled_hit
        ), height


def test_depth_scale_setting_is_validated_and_keyed():
    from globato.qc.stack.settings import Settings

    assert "depth_scale_crossover_m" not in Settings().science()
    assert (
        Settings(depth_scale_crossover_m=700.0).science()["depth_scale_crossover_m"]
        == 700.0
    )
    for bad in (-1.0, float("nan"), True):
        with pytest.raises(ValueError):
            Settings(depth_scale_crossover_m=bad)
