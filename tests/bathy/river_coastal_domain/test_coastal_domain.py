"""Native coastal fallback regression with the returned Klamath channel."""

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import Affine, from_origin, rowcol
from shapely import wkt
from shapely.geometry import LineString

from globato.bathy.science.river.science import estuary as e

FIXTURES = Path(__file__).parent / "fixtures"


def profile(wide_from=0, wide_to=0):
    x = np.arange(0.0, 6000.1, 25.0)
    d = x[-1] - x
    widths = np.full(x.shape, 100.0)
    widths[(d <= wide_from) & (d >= wide_to)] = 400.0
    return pd.DataFrame(
        dict(
            progress_downstream_m=x,
            distance_to_outlet_m=d,
            width_m=widths,
            x=x,
            y=0.0,
            reach_id="r",
            edge_id="e",
        )
    )


@pytest.fixture
def real_channel():
    p = json.loads((FIXTURES / "klamath_channel.json").read_text())
    channel = np.zeros(p["shape"], bool)
    for s, n in p["channel_true_runs_row_major"]:
        channel.ravel()[s : s + n] = True
    samples = pd.DataFrame(p["samples"])
    flows = gpd.GeoDataFrame(
        {"edge_id": list(p["mainstem_edge_wkt"])},
        geometry=[wkt.loads(g) for g in p["mainstem_edge_wkt"].values()],
        crs=p["crs"],
    )
    kw = dict(
        channel=channel,
        transform=Affine(*p["transform"][:6]),
        flows=flows,
        outlet_pixel=tuple(p["outlet_pixel"]),
        pixel_size_x_m=p["pixel_size_x_m"],
        pixel_size_y_m=p["pixel_size_y_m"],
    )
    return samples, kw


def test_actual_widths():
    f = pd.read_csv(FIXTURES / "klamath_widths.csv")
    assert e._detect_width_transition(f) is None
    d = e._detect_width_transition(f, allow_local=True)
    assert d is not None
    assert d["distance_to_outlet_m"] == pytest.approx(885.6241119582185)
    assert d["detection_method"] == "local_coastal_widening"
    assert d["reference_width_m"] == 100
    assert (
        e._detect_width_transition(f.sample(frac=1, random_state=123), allow_local=True)
        == d
    )
    # Local fallback must not alter a legacy result on truncated/gapped inputs.
    # The original sustained-width detector can independently accept a truncation.
    for incomplete in (
        f[f.distance_to_outlet_m > 200],
        f[~f.distance_to_outlet_m.between(600, 800)],
    ):
        assert e._detect_width_transition(
            incomplete, allow_local=True
        ) == e._detect_width_transition(incomplete)


@pytest.mark.parametrize("a,b", [(0, 0), (2400, 1900), (800, 700)])
def test_reject_noncoastal_or_short_widening(a, b):
    assert e._detect_width_transition(profile(a, b), allow_local=True) is None


def test_primary_success_unchanged(monkeypatch):
    # A straight channel has no bypass: the native first cut must be retained.
    f = profile(2500, 0)
    assert e._detect_width_transition(
        f, allow_local=True
    ) == e._detect_width_transition(f)
    channel = np.zeros((80, 100), bool)
    channel[35:45, 2:98] = True
    transform = from_origin(0, 800, 10, 10)
    flows = gpd.GeoDataFrame(
        {"edge_id": ["e"]}, geometry=[LineString([(25, 395), (975, 395)])]
    )
    x = np.arange(25.0, 976.0, 10.0)
    samples = pd.DataFrame(dict(x=x, y=395.0, progress_downstream_m=x - 25))
    detection = dict(edge_id="e", x=505.0, y=395.0, progress_downstream_m=480.0)
    kw = dict(
        channel=channel,
        transform=transform,
        flows=flows,
        outlet_pixel=(40, 97),
        pixel_size_x_m=10.0,
        pixel_size_y_m=10.0,
        detection=detection,
    )

    def fail(*args, **kwargs):
        pytest.fail("successful primary cut must not be extended")

    monkeypatch.setattr(e, "_channel_belt_endpoint", fail)
    result = e._outlet_side_estuary_mask(samples=samples, **kw)
    expected = np.zeros_like(channel)
    expected[35:45, 52:98] = True
    np.testing.assert_array_equal(result, expected)
    # New local detections require the same strict mainstem separation even
    # when the first cut succeeds. The cut cells are conservatively excluded.
    local = dict(detection, detection_method="local_coastal_widening")
    local_result = e._outlet_side_estuary_mask(
        samples=samples, **{**kw, "detection": local}
    )
    expected[35:45, 49:52] = True
    np.testing.assert_array_equal(local_result, expected)


def test_real_partition(real_channel):
    samples, kw = real_channel
    d = e._detect_width_transition(samples, allow_local=True)
    assert d is not None
    with pytest.raises(RuntimeError, match=e._PARTITION_FAILURE):
        e._outlet_side_estuary_mask(detection=d, **kw)
    original = kw["channel"].copy()
    mask = e._outlet_side_estuary_mask(samples=samples, detection=d, **kw)
    rr, cc = rowcol(kw["transform"], samples.x.to_numpy(), samples.y.to_numpy())
    rr, cc = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    delta = samples.progress_downstream_m.to_numpy() - d["progress_downstream_m"]
    margin = 3 * np.hypot(kw["pixel_size_x_m"], kw["pixel_size_y_m"])
    up, down = delta < -margin, delta > margin
    assert up.sum() == 751
    assert down.sum() == 31
    assert not mask[rr[up], cc[up]].any()
    assert mask[rr[down], cc[down]].all()
    assert mask.sum() == 7248
    assert (kw["channel"] & ~mask).sum() == 36380
    assert not np.any(mask & ~kw["channel"])
    assert mask[kw["outlet_pixel"]]
    np.testing.assert_array_equal(original, kw["channel"])
    # A historical widening whose first-bank cut fails uses the same repair.
    primary = dict(d)
    primary.pop("detection_method")
    np.testing.assert_array_equal(
        mask, e._outlet_side_estuary_mask(samples=samples, detection=primary, **kw)
    )


def test_extended_rejects_wrong_side_and_short_bound(real_channel, monkeypatch):
    samples, kw = real_channel
    d = e._detect_width_transition(samples, allow_local=True)
    assert d is not None
    with monkeypatch.context() as m:
        m.setattr(e, "_MAX_CUT_HALF_SPAN_M", 500.0)
        with pytest.raises(RuntimeError, match=e._PARTITION_FAILURE):
            e._outlet_side_estuary_mask(samples=samples, detection=d, **kw)
    wrong = samples.copy()
    wrong.loc[0, ["x", "y"]] = wrong.loc[len(wrong) - 1, ["x", "y"]].to_numpy()
    with pytest.raises(RuntimeError, match=e._PARTITION_FAILURE):
        e._outlet_side_estuary_mask(samples=wrong, detection=d, **kw)


def test_automatic_entry_and_mapped_gate(real_channel, monkeypatch):
    samples, kw = real_channel
    flows = kw["flows"]
    channel = kw["channel"]
    monkeypatch.setattr(e.gpd, "read_file", lambda *a, **k: flows)
    monkeypatch.setattr(e, "nhdarea_supported_reaches", lambda f: f)
    monkeypatch.setattr(e, "_select_outlet_mainstem", lambda f: f)
    monkeypatch.setattr(e, "_sample_mainstem_widths", lambda *a, **k: samples)
    seed = np.zeros_like(channel)
    seed[kw["outlet_pixel"]] = True

    def run(marine, mapped=None):
        return e.automatic_estuary_masks(
            channel,
            FIXTURES,
            transform=kw["transform"],
            target_crs=flows.crs,
            outlet_seed=marine,
            mapped_estuary=mapped,
        )

    mask, transition = run(seed)
    assert mask.sum() == 7248
    assert transition.sum() == 4236
    # Exact boolean grid hashes from the prior R10 candidate on this fixture.
    assert hashlib.sha256(mask.tobytes()).hexdigest() == (
        "17e3018799869bbaa040206457a97ee984ec6bdc8d57fe8da1fc056b60303efb"
    )
    assert hashlib.sha256(transition.tobytes()).hexdigest() == (
        "7e0401b7c6ef74737de4e1f038cf0a4687c3aba7ed678fca9b2ca8acdee210b6"
    )
    new, t = run(seed, mask.copy())
    np.testing.assert_array_equal(new, mask)
    np.testing.assert_array_equal(t, transition)
    # A mapped polygon alone cannot trigger the new morphology fallback.
    new, _ = run(np.zeros_like(seed), seed)
    np.testing.assert_array_equal(new, seed)
    with pytest.raises(
        RuntimeError, match="Coastal widening did not partition channel"
    ):
        run(seed, channel.copy())
