"""Regression coverage for the bracketed longitudinal River bed trend."""

import geopandas as gpd
import numpy as np

from globato.bathy.science.river.science.backbone_profiles import (
    _apply_longitudinal_bed_trend,
)


def profile():
    s = np.arange(31, dtype=float) * 100
    p = gpd.GeoDataFrame(
        {"observed_offset_m": np.nan, "wse_proxy_z_m": 5.0, "channel_width_m": 125.0},
        index=range(len(s)),
    )
    bed = -2 + 3 * np.exp(-(((s - 1500) / 250) ** 2))
    return p, s, bed


def fit(p, s, bed):
    return _apply_longitudinal_bed_trend(
        p,
        s,
        bed,
        full_weight_radius_m=200.0,
        zero_weight_distance_m=800.0,
        reference_slope=-0.0001,
    )


def test_zero_one_and_duplicate_controls_preserve_bed():
    p, s, bed = profile()
    for ids in ([], [10], [10, 11]):
        p["observed_offset_m"] = np.nan
        p.loc[ids, "observed_offset_m"] = 3.0
        station = s.copy()
        station[11] = station[10]
        z, w = fit(p, station, bed)
        np.testing.assert_array_equal(z, bed)
        np.testing.assert_array_equal(w, 1.0)


def test_bracketed_trend_preserves_tails_and_anchor_boundaries():
    p, s, bed = profile()
    p.loc[[5, 25], "observed_offset_m"] = 3.0
    z, w = fit(p, s, bed)
    tails = (s <= 500) | (s >= 2500)
    np.testing.assert_array_equal(z[tails], bed[tails])
    np.testing.assert_array_equal(w[tails], 1.0)
    assert z[15] < bed[15]
    assert 0 < w[6] < 1
    assert w[15] == 0
    np.testing.assert_array_equal(p.loc[[5, 25], "observed_offset_m"], 3.0)
    # Fitting must not be driven by the extrapolated values outside the bracket.
    other = bed.copy()
    other[tails & (s != 500) & (s != 2500)] += 20
    zz, ww = fit(p, s, other)
    np.testing.assert_array_equal(z[~tails], zz[~tails])
    np.testing.assert_array_equal(w, ww)
    order = np.arange(len(s))[::-1]
    zz, ww = fit(p.iloc[order], s[order], bed[order])
    np.testing.assert_allclose(z, zz[order])
    np.testing.assert_allclose(w, ww[order])


def test_nonfinite_control_cannot_bound_a_gap():
    p, s, bed = profile()
    p.loc[5, "observed_offset_m"] = 3.0
    p.loc[25, "observed_offset_m"] = np.inf
    fitted, guidance = fit(p, s, bed)
    np.testing.assert_array_equal(fitted, bed)
    np.testing.assert_array_equal(guidance, 1.0)
