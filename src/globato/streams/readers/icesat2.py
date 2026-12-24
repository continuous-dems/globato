#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.streams.readers.icesat2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ICESat-2 Data Parser (ATL03, ATL24) ported from CUDEM for Fetchez-Globato.

:copyright: (c) 2010-2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import os
import glob
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import h5py as h5
import pandas as pd
import logging
from pyogrio.raw import read
import shapely
import json
import math
from shapely.strtree import STRtree

import fetchez
from fetchez import utils
from fetchez import spatial

# from fetchez.core import run_fetchez
from .base import BaseGlobatoReader

try:
    from sklearn.cluster import DBSCAN
    # from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

import rasterio

logger = logging.getLogger(__name__)

# Aux products that may be paired with an ATL03 granule of a different release.
# NSIDC reprocesses ATL24 on its own schedule, so its release rarely matches.
# Its join checks every photon against delta_time, which is the same in every
# release, and leaves the beam alone if the photon rows do not line up (see
# _atl24_rows_in_atl03). Everything else (ATL08 in particular) joins on photon
# index positions within one specific ATL03 release with no such check, so a
# granule from another release can misclassify photons without raising anything.
CROSS_RELEASE_AUX = frozenset({"ATL24"})


class AuxiliaryDataError(RuntimeError):
    """An auxiliary ICESat-2 granule (ATL08, ATL24) could not be fetched or applied.

    Raised instead of reading the ATL03 granule without it: the photons would come
    out without that product's classes (ground and canopy from ATL08, bathymetry
    from ATL24), which looks the same as a granule that simply has none of them.
    A granule for which no ATL08 or ATL24 exists at all is not an error; it is read
    without that product, as before.
    """


def _readable_h5(path):
    """Return True if path is a complete, openable HDF5 file."""
    try:
        with h5.File(path, "r"):
            return True
    except OSError:
        return False


# How far apart (seconds) ATL03 and ATL24 may put the same transmit pulse's
# delta_time and still be taken as one pulse. ATL24 keeps about 2.4e-7 s of
# precision, and a pulse's delta_time can differ in its last bit between two
# ATL03 releases (3e-8 s), so a converted value can miss by up to ~5e-7 s.
# Pulses are 1e-4 s apart, so 5e-6 s is well clear of both.
ATL24_PULSE_TOLERANCE = 5e-6

# How closely (meters) ATL24 and ATL03 must agree on an un-refracted photon's
# ellipsoid height for it to count as the same photon, and the share of those
# photons that must agree for a row offset to be trusted. Two ATL03 releases put
# a photon's height within about 3 cm of each other. See `_offset_from_heights`.
ATL24_HEIGHT_TOLERANCE = 0.1
ATL24_HEIGHT_MIN_SHARE = 0.9

# Photon class codes ATL03Reader writes to ``ph_h_classed``, each with a
# description, in the order its help text lists them. ATL03Reader.meta_desc is
# built from this, so read this rather than parsing that text.
PHOTON_CLASSES = {
    0: "Noise (if enabled)",
    1: "Ground (ATL08)",
    2: "Canopy (ATL08)",
    3: "Top Canopy (ATL08)",
    6: "Land Ice (ATL06)",
    7: "Buildings (Dynamic Algo / Bing Mask)",
    40: "Seafloor (ATL24 / Dynamic Algo)",
    41: "Nearshore Water Surface (ATL24 / Dynamic Algo)",
    42: "Inland Water Surface (ATL13 / Dynamic Algo)",
    44: "Open Ocean Surface (ATL12 / Geoid Fallback)",
    -1: "Unclassified",
}


def _newest_first(filenames):
    """Sort granule paths so the highest release/version/revision comes first.

    The numeric fields in an ATL filename are zero-padded, so a plain string
    sort orders them correctly (e.g. ``_006_01_002_01`` before ``_006_01_001_01``).
    """
    return sorted(filenames, key=os.path.basename, reverse=True)


def _as_atl24_time(atl03_dt, epoch):
    """Put an ATL03 ``delta_time`` through the round trip ATL24's is stored with.

    ATL24's value is ATL03's after a trip through absolute time in a float64:
    seconds since the ATLAS epoch, to GPS nanoseconds, and back. That costs it
    everything below about 2.4e-7 s, so the raw values of the two products are
    equal for only ~1 photon in 10, while the converted ones are bit-equal.
    """
    return ((np.asarray(atl03_dt) + epoch) * 1e9) / 1e9 - epoch


def _read_sorted_block(column, first, last):
    """Read only the part of an ascending h5 column that spans a range of values.

    ATL08 and ATL24 cover the whole granule, and a spatially subsetted ATL03
    file overlaps a small part of it, so reading every column in full is most
    of the cost of applying them. Their photons are stored in order (ATL24 by
    ``delta_time``, ATL08 by ``ph_segment_id``), which lets the overlap be
    found by bisection and read as one block.

    Args:
        column: The beam's h5py dataset (not yet read).
        first: Smallest value wanted, in the column's units (for ATL24, see
            `_as_atl24_time`).
        last: Largest value wanted.

    Returns:
        ``(start, block)``: the row the block starts at and its values. The
        block is made of whole storage chunks, so it usually runs a little past
        the range on both sides. ``None`` if the column turns out not to be in
        ascending order, in which case it has to be read in full.
    """
    n = len(column)
    if n == 0:
        return 0, column[0:0]
    step = column.chunks[0] if column.chunks else 10_000

    # Bisect on the file itself, a value at a time, remembering what was read.
    probed = {}

    def first_row_where(is_past):
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if mid not in probed:
                probed[mid] = float(column[mid])
            lo, hi = (lo, mid) if is_past(probed[mid]) else (mid + 1, hi)
        return lo

    begin = first_row_where(lambda t: t >= first)
    end = first_row_where(lambda t: t > last)

    # Bisection is only right if the column is in ascending order. The values
    # it read are scattered over the whole file, so they make a cheap spot check.
    rows = sorted(probed)
    if any(probed[a] > probed[b] for a, b in zip(rows, rows[1:])):
        return None

    # No photon in the range: the ATL03 file lies in a stretch the file has no
    # photons for (usually past its last one). There is nothing to read, and
    # the widening below would index an empty block when the file ends on a
    # chunk boundary.
    if begin == end:
        return begin, column[begin:begin]

    # Read whole chunks: part of a chunk costs as much to read as all of it.
    start = (begin // step) * step
    stop = min(n, -(-max(end, begin + 1) // step) * step)
    block = column[start:stop]

    # The block holds every photon of the range once it begins before the range
    # and ends after it (or reaches an end of the file). Widen it a chunk at a
    # time on whichever side does not show that yet.
    while True:
        short_before = start > 0 and not block[0] < first
        short_after = stop < n and not block[-1] > last
        if not (short_before or short_after):
            break
        if short_before:
            wider = max(0, start - step)
            block = np.concatenate((column[wider:start], block))
            start = wider
        if short_after:
            wider = min(n, stop + step)
            block = np.concatenate((block, column[stop:wider]))
            stop = wider

    if np.any(np.diff(block) < 0):
        return None
    return start, block


def _offset_from_heights(offsets, index_ph, atl24_h, atl03_h):
    """Pick the row offset that puts ATL24's photons on ATL03 photons of their height.

    Args:
        offsets: The row offsets to choose from, each of which keeps every photon
            on a row of the ATL03 beam.
        index_ph: ``index_ph`` of photons that ATL24 does not refract.
        atl24_h: Their ellipsoid heights in ATL24.
        atl03_h: Ellipsoid height of every photon of the ATL03 beam, in file order.

    Returns:
        The offset at which the most heights agree, or ``None`` if too few agree
        there or another offset does as well.
    """
    if not len(index_ph):
        return None
    share = np.array(
        [
            np.mean(
                np.abs(atl24_h - atl03_h[index_ph - offset]) <= ATL24_HEIGHT_TOLERANCE
            )
            for offset in offsets
        ]
    )
    best = np.flatnonzero(share == share.max())
    if share.max() < ATL24_HEIGHT_MIN_SHARE or len(best) > 1:
        return None
    return offsets[best[0]]


def _atl24_rows_in_atl03(
    atl03_dt,
    atl24_dt,
    atl24_index_ph,
    epoch,
    tolerance=ATL24_PULSE_TOLERANCE,
    *,
    atl03_h=None,
    atl24_h=None,
    unrefracted=None,
):
    """Find the ATL03 heights row of each ATL24 photon.

    ATL24's ``index_ph`` is the photon's row in the full ATL03 granule. A
    spatially subsetted ATL03 file holds one contiguous run of those rows, so
    ``row = index_ph - offset`` with one offset per beam (0 for a full granule).
    The subset does not record the offset, but ``delta_time`` fixes it: a photon
    has to land on a row of its own transmit pulse.

    Pulses are compared after putting ATL03's ``delta_time`` through the round
    trip ATL24's was stored with (see `_as_atl24_time`), and a photon belongs
    to the nearest ATL03 pulse within ``tolerance``.

    Where few ATL24 photons fall in the ATL03 file, or none is the first or last
    of its pulse, more than one offset can fit the pulses. The heights then settle
    it, if they are given: at the right offset, the photons ATL24 does not refract
    have the same height in both products.

    Args:
        atl03_dt: ``heights/delta_time`` of one ATL03 beam, in file order.
        atl24_dt: ``delta_time`` of the same beam in ATL24.
        atl24_index_ph: ``index_ph`` of the same beam in ATL24.
        epoch: ``ancillary_data/atlas_sdp_gps_epoch``, in GPS seconds.
        tolerance: Seconds. See `ATL24_PULSE_TOLERANCE`.
        atl03_h: Ellipsoid height of each ATL03 photon.
        atl24_h: Ellipsoid height (``ellipse_h``) of each ATL24 photon.
        unrefracted: Flags the ATL24 photons that ATL24 does not refract. The
            three are used together, and only if the pulses leave a choice.

    Returns:
        ``(in_file, rows)``. ``in_file`` flags the ATL24 photons whose pulse is
        in the ATL03 file, and ``rows`` holds the ATL03 row of each of those, or
        is ``None`` if several offsets fit and the heights do not single one out.
        ``None`` in place of the pair if the two products contradict each other:
        no offset fits, or a photon lands outside its pulse, or two photons land
        on one row.
    """
    # Put ATL03's delta_time through ATL24's round trip, so that the two
    # products hold bit-equal values for the same transmit pulse.
    atl03_key = _as_atl24_time(atl03_dt, epoch)

    # The distinct pulses in the ATL03 file (sorted), and the first and last
    # heights row that each one occupies.
    pulses, first_row = np.unique(atl03_key, return_index=True)
    last_row = len(atl03_key) - 1 - np.unique(atl03_key[::-1], return_index=True)[1]

    # Look up each ATL24 photon's nearest pulse. ATL24 covers the whole granule,
    # so most of its photons belong to pulses a subsetted ATL03 does not have.
    atl24_dt = np.asarray(atl24_dt)
    after = np.clip(np.searchsorted(pulses, atl24_dt), 0, len(pulses) - 1)
    before = np.maximum(after - 1, 0)
    pulse = np.where(
        np.abs(pulses[before] - atl24_dt) <= np.abs(pulses[after] - atl24_dt),
        before,
        after,
    )
    in_file = np.abs(pulses[pulse] - atl24_dt) <= tolerance
    if not np.any(in_file):
        return in_file, np.array([], dtype=np.int64)

    # Each photon bounds the offset: its row must fall between the first and
    # last row of its pulse. Take the tightest lower and upper bounds over all
    # photons. If they cross, no offset fits; if they do not meet, several do.
    pulse = pulse[in_file]
    index_ph = np.asarray(atl24_index_ph)[in_file].astype(np.int64)
    offset = np.max(index_ph - last_row[pulse])
    highest = np.min(index_ph - first_row[pulse])
    if offset > highest:
        return None
    if offset < highest:
        if atl03_h is None or atl24_h is None or unrefracted is None:
            return in_file, None
        use = np.asarray(unrefracted)[in_file]
        offset = _offset_from_heights(
            np.arange(offset, highest + 1),
            index_ph[use],
            np.asarray(atl24_h)[in_file][use],
            np.asarray(atl03_h),
        )
        if offset is None:
            return in_file, None

    # Check the result before trusting it: every row must exist, belong to the
    # photon's own pulse, and be claimed by one photon only.
    rows = index_ph - offset
    if rows.min() < 0 or rows.max() >= len(atl03_key):
        return None
    if np.any(np.abs(atl03_key[rows] - atl24_dt[in_file]) > tolerance):
        return None
    if len(np.unique(rows)) != len(rows):
        return None
    return in_file, rows


def _atl24_release_shift(times, differences, at, window=1.0, min_count=10):
    """Estimate how far ATL24's photon positions sit from this ATL03 file's.

    ATL24 takes its geolocation from the ATL03 release it was built from, which
    need not be the release being read. ATL24 V002 is built from release 006, and
    against release 007 its photons sit 0.05 to 1.7 m away horizontally and up to
    3 cm vertically: a rigid shift, the same for every beam of a granule,
    different from one granule to the next, drifting by centimetres along one.
    For a photon ATL24 does not refract, the difference between the two products
    is that shift and nothing else, so those photons measure it. What is left of
    a seafloor photon's difference once the shift is taken away is ATL24's
    refraction correction.

    Each estimate is the median over the reference photons within ``window``
    seconds of track centred on the photon's time. Where that holds fewer than
    ``min_count`` photons, the window grows by half of ``window`` on each side
    until it holds enough or takes in every reference photon there is. Growing
    it both ways keeps the estimate centred on the photon, so the drift along
    the track costs little: about 7 cm over a whole granule, so under a
    centimetre for any window that stays within a minute or so of the photon.
    The reference photons are the ones paired with this ATL03 file, so the
    window can never reach past the file's own extent.

    Args:
        times: ``delta_time`` of photons that ATL24 does not refract.
        differences: ``{name: ATL24 minus ATL03}`` for those photons.
        at: ``delta_time`` values to estimate the shift at.
        window: Seconds of track (about 7 km) an estimate starts from.
        min_count: Photons an estimate needs.

    Returns:
        ``{name: shift}`` at each of ``at``, or ``None`` if the file holds
        fewer than ``min_count`` reference photons in all.
    """
    if len(times) < min_count:
        return None
    order = np.argsort(times)
    times = np.asarray(times)[order]
    values = {name: np.asarray(v)[order] for name, v in differences.items()}

    # Seafloor photons come in dense runs (a pulse every 1e-4 s), so estimate
    # once per hundredth of a window and share it: the shift moves well under
    # a millimetre across that, and the medians are what this step costs.
    cell = window / 100
    cells, which = np.unique(np.round(np.asarray(at) / cell), return_inverse=True)
    centre = cells * cell

    # Widen every window that is short of photons, all of them at once, until
    # none is short or none can grow any further.
    half = np.full(len(centre), window / 2)
    while True:
        lo = np.searchsorted(times, centre - half, "left")
        hi = np.searchsorted(times, centre + half, "right")
        short = (hi - lo < min_count) & ((lo > 0) | (hi < len(times)))
        if not np.any(short):
            break
        half[short] += window / 2

    shift = {name: np.empty(len(centre)) for name in values}
    for i, (a, b) in enumerate(zip(lo, hi)):
        for name, v in values.items():
            shift[name][i] = np.median(v[a:b])
    return {name: v[which] for name, v in shift.items()}


# ==============================================
# External masks
# ==============================================
# Mask trees already built in this process, keyed by everything that went into
# them. A run over one region reads granule after granule, each through a reader
# of its own, and building a tree means parsing every building footprint in the
# region (gigabytes of GeoJSON for a city), so each tree is built once per region.
# A city's tree is on the order of a gigabyte, so only the most recent few regions
# are kept: enough for the readers of one run, small enough for a laptop.
_MASK_TREE_CACHE: dict[tuple, STRtree | None] = {}
_MASK_TREE_CACHE_SIZE = 4


def _cached_mask_tree(key, build):
    """The tree for ``key``, built with ``build()`` the first time it is asked for."""
    if key not in _MASK_TREE_CACHE:
        tree = build()
        while len(_MASK_TREE_CACHE) >= _MASK_TREE_CACHE_SIZE:
            _MASK_TREE_CACHE.pop(next(iter(_MASK_TREE_CACHE)))
        _MASK_TREE_CACHE[key] = tree
    return _MASK_TREE_CACHE[key]


def _read_mask_geometries(path, region_geom):
    """The geometries of a vector file that intersect ``region_geom``.

    Only the geometry column is parsed, GDAL drops features outside the region's
    box while reading, and the exact test runs over all of them at once rather
    than one Python call per feature.
    """
    _, _, geometry_wkb, _ = read(
        path, columns=[], read_geometry=True, bbox=region_geom.bounds
    )
    geoms = shapely.from_wkb(geometry_wkb)
    return geoms[shapely.intersects(geoms, region_geom)]


def _points_in_tree(tree, x, y):
    """Flag the points (x, y) that fall inside any geometry of ``tree``.

    ``STRtree.query(points, predicate="intersects")`` runs the predicate with
    the points prepared and the tree's geometries not, so a coastline polygon of
    tens of thousands of vertices is walked in full for every photon, which
    takes minutes over a granule. Here the tree supplies bounding-box candidates
    only, and the exact test runs once per candidate polygon over all of its
    points with ``intersects_xy``, which uses the polygon's prepared index when
    it has one. Same answers, hundreds of times faster on big polygons.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    hit = np.zeros(len(x), dtype=bool)
    if tree is None or len(x) == 0:
        return hit
    points, polys = tree.query(shapely.points(x, y))
    if len(polys) == 0:
        return hit
    order = np.argsort(polys, kind="stable")
    points, polys = points[order], polys[order]
    starts = np.flatnonzero(np.r_[True, polys[1:] != polys[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(polys)]):
        sel = points[a:b]
        hit[sel] |= shapely.intersects_xy(tree.geometries[polys[a]], x[sel], y[sel])
    return hit


def _per_photon(per_segment, seg_ph_cnt, n_photons):
    """Spread one value per geolocation segment over that segment's photons.

    The photons of a beam are stored segment after segment, ``seg_ph_cnt[i]`` of
    them for segment ``i``, so this is a repeat cut to the photons the file has.
    """
    return np.repeat(per_segment, seg_ph_cnt)[:n_photons]


def _rolling_stats(values, window, min_periods, quantiles=(), extremes=False):
    """Centred rolling-window quantiles (and extremes) of a 1-D array.

    The same numbers as pandas' ``Series.rolling(window, center=True,
    min_periods).quantile(q)`` (and ``.max()``, ``.min()``), window bounds,
    edge handling and interpolation included, but from one sort of each
    window instead of one pass over the array per statistic, which comes out
    two to three times faster on a beam of photons. pandas is used as is when
    the array holds NaN, whose skipping is not worth reproducing.

    Returns:
        A list of float64 arrays: one per quantile, in order, then the window
        maximum and minimum if ``extremes``.
    """
    x = np.asarray(values)
    if not np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float64)
    n = len(x)
    n_out = len(quantiles) + (2 if extremes else 0)
    if n and np.isnan(x).any():
        roll = pd.Series(x).rolling(window=window, center=True, min_periods=min_periods)
        out = [roll.quantile(q).to_numpy() for q in quantiles]
        if extremes:
            out += [roll.max().to_numpy(), roll.min().to_numpy()]
        return out
    out = [np.full(n, np.nan) for _ in range(n_out)]

    def fill(rows, sorted_windows):
        """Statistics of whole windows, sorted along their last axis."""
        nobs = sorted_windows.shape[-1]
        for k, q in enumerate(quantiles):
            at = q * (nobs - 1)
            low = int(at)
            if at == low:
                out[k][rows] = sorted_windows[..., low]
            else:
                lower = sorted_windows[..., low].astype(np.float64)
                upper = sorted_windows[..., low + 1].astype(np.float64)
                out[k][rows] = lower + (upper - lower) * (at - low)
        if extremes:
            out[len(quantiles)][rows] = sorted_windows[..., -1]
            out[len(quantiles) + 1][rows] = sorted_windows[..., 0]

    # pandas centres the window for row i on [i - before, i - before + window).
    before = window // 2
    first_full, last_full = before, n - (window - before)
    if last_full >= first_full:
        windows = sliding_window_view(x, window)  # row j is x[j : j + window]
        chunk = 1 << 14
        for a in range(0, last_full - first_full + 1, chunk):
            b = min(a + chunk, last_full - first_full + 1)
            fill(slice(first_full + a, first_full + b), np.sort(windows[a:b], axis=1))
    for i in [i for i in range(n) if i < first_full or i > last_full]:
        window_i = np.sort(x[max(0, i - before) : min(n, i - before + window)])
        if len(window_i) >= min_periods:
            fill(i, window_i)
    return out


def _photon_index_within_segment(seg_ph_cnt, n_photons):
    """Each photon's ordinal within its segment, counting from 1."""
    seg_starts = np.concatenate(([0], np.cumsum(seg_ph_cnt)[:-1]))
    total = int(np.sum(seg_ph_cnt))
    return np.arange(1, total + 1)[:n_photons] - _per_photon(
        seg_starts, seg_ph_cnt, n_photons
    )


# ==============================================
# IceSat2Reader (generic)
# ==============================================
class IceSat2Reader(BaseGlobatoReader):
    """Base class for ICESat-2 Readers."""

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        self.fn = path
        self.verbose = kwargs.get("verbose", False)
        self.cache_dir = kwargs.get("cache_dir", ".")

    def yield_chunks(self):
        raise NotImplementedError


# ==============================================
# ATL-24 Dataset (Bathymetry)
# ==============================================
class ATL24Reader(IceSat2Reader):
    """ICESat-2 ATL24 (Bathymetry) Data Parser."""

    name = "atl24-point-reader"
    meta_category = "point-stream"
    meta_dtype = "icesat-atl24"
    meta_desc = "Read icesat2 ATL24 data into a point stream"
    meta_extensions = ["h5"]

    def __init__(
        self, path, min_confidence=None, classes="40", water_surface="ortho", **kwargs
    ):
        super().__init__(path, **kwargs)
        self.orientDict = {0: "l", 1: "r", 21: "error"}
        self.water_surface = (
            water_surface
            if water_surface in ["surface", "ortho", "ellipse"]
            else "ortho"
        )
        self.min_confidence = utils.float_or(min_confidence)

        self.classes = []
        if classes is not None:
            self.classes = [int(x) for x in str(classes).split("/")]

    def yield_chunks(self):
        """Yield points from ATL24 HDF5 file."""

        with h5.File(self.fn, "r") as f:
            for b in range(1, 4):
                for p in ["l", "r"]:
                    beam = f"gt{b}{p}"
                    if beam not in f:
                        continue

                    try:
                        # Read Arrays
                        lat_ph = f[f"{beam}/lat_ph"][...]
                        lon_ph = f[f"{beam}/lon_ph"][...]
                        class_ph = f[f"{beam}/class_ph"][...]
                        conf_ph = f[f"{beam}/confidence"][...]

                        ## Select Height Type
                        if self.water_surface == "surface":
                            ph_height = f[f"{beam}/surface_h"][...]
                        elif self.water_surface == "ellipse":
                            ph_height = f[f"{beam}/ellipse_h"][...]
                        else:
                            ph_height = f[f"{beam}/ortho_h"][...]

                        # Metadata columns
                        laser_arr = np.full(ph_height.shape, beam, dtype="object")
                        fn_arr = np.full(ph_height.shape, self.fn, dtype="object")

                        dataset = pd.DataFrame(
                            {
                                "latitude": lat_ph,
                                "longitude": lon_ph,
                                "photon_height": ph_height,
                                "laser": laser_arr,
                                "fn": fn_arr,
                                "confidence": conf_ph,
                                "ph_h_classed": class_ph,
                            }
                        )

                        # Filter by Class
                        if self.classes:
                            dataset = dataset[
                                dataset["ph_h_classed"].isin(self.classes)
                            ]

                        # Filter by Confidence
                        if self.min_confidence is not None:
                            dataset = dataset[
                                dataset["confidence"] >= self.min_confidence
                            ]

                        if dataset.empty:
                            continue

                        # Normalize columns for Globato (x, y, z)
                        dataset.rename(
                            columns={
                                "longitude": "x",
                                "latitude": "y",
                                "photon_height": "z",
                            },
                            inplace=True,
                        )

                        if hasattr(self, "region") and self.region:
                            xmin = getattr(self.region, "xmin", self.region[0])
                            xmax = getattr(self.region, "xmax", self.region[1])
                            ymin = getattr(self.region, "ymin", self.region[2])
                            ymax = getattr(self.region, "ymax", self.region[3])

                            dataset = dataset[
                                (dataset["x"] >= xmin)
                                & (dataset["x"] <= xmax)
                                & (dataset["y"] >= ymin)
                                & (dataset["y"] <= ymax)
                            ]

                        if dataset.empty:
                            continue

                        # Convert to Numpy Recarray for Globato StreamFactory
                        yield dataset.to_records(index=False)

                    except KeyError as e:
                        logger.warning(f"Missing dataset in {beam}: {e}")
                        continue


# ==============================================
# ATL03 Dataset (full) - classified
# ==============================================
class ATL03Reader(IceSat2Reader):
    """ICESat-2 ATL03 (Global Geolocated Photon Data) Parser."""

    name = "atl03-point-reader"
    meta_category = "point-stream"
    meta_dtype = "icesat-atl03"
    meta_desc = (
        "\n    Read icesat2 ATL03 data into a point stream\n\n    Classes:\n"
        + "".join(f"      {code}: {desc}\n" for code, desc in PHOTON_CLASSES.items())
        + "    "
    )
    meta_extensions = ["h5"]

    def __init__(
        self,
        path,
        vertical_datum="geoid",
        classes=None,
        confidence_levels="2/3/4",
        region=None,
        reject_failed_qa=True,
        append_atl24=False,
        min_bathy_confidence=None,
        use_external_masks=False,
        known_bathymetry=None,
        known_bathy_threshold=5.0,
        use_dbscan=False,
        dbscan_eps=1.5,
        dbscan_min_samples=10,
        atl_version=None,
        bldg_tree=None,
        land_tree=None,
        strict_aux=True,
        **kwargs,
    ):

        super().__init__(path, **kwargs)

        # A failure to fetch or apply an ATL08 or ATL24 granule raises
        # AuxiliaryDataError by default. With strict_aux off it is logged as a
        # warning and the granule is read without that product, as it used to be.
        self.strict_aux = utils.str2bool(strict_aux) is not False

        # Mask trees a caller has already built (see _get_bldg_tree and
        # _get_land_tree); with use_external_masks, any left as None is looked
        # up or built when the file is read.
        self.bldg_tree = bldg_tree
        self.land_tree = land_tree

        # The ATL03 release this reader is allowed to process (e.g. "007").
        # None accepts whatever release the file happens to be.
        self.atl_version = (
            str(atl_version).strip().zfill(3) if atl_version not in (None, "") else None
        )

        self.vertical_datum = (
            vertical_datum
            if vertical_datum
            in ["ellipsoid", "ellipsoid-mean-tide", "geoid", "geoid-mean-tide"]
            else "ellipsoid"
        )
        self.classes = (
            [int(x) for x in str(classes).split("/")] if classes is not None else []
        )
        self.confidence_levels = (
            [int(x) for x in str(confidence_levels).split("/")]
            if confidence_levels is not None
            else []
        )
        if isinstance(region, str):
            self.region = spatial.parse_region(region)[0]
        else:
            self.region = region

        self.reject_failed_qa = reject_failed_qa
        self.append_atl24 = append_atl24
        self.min_bathy_confidence = utils.float_or(min_bathy_confidence)
        self.use_external_masks = use_external_masks

        # --- SciKit Algo Classification Options ---
        self.known_bathymetry = known_bathymetry
        self.known_bathy_threshold = utils.float_or(known_bathy_threshold, 5.0)
        self.use_dbscan = use_dbscan
        self.dbscan_eps = utils.float_or(dbscan_eps, 1.5)
        self.dbscan_min_samples = utils.int_or(dbscan_min_samples, 10)

        self.orientDict = {0: "l", 1: "r", 21: "error"}

    def generate_inf(self, out_path=None):
        """Generate inf file that reads HDF5 metadata natively, bypassing chunks."""

        out_path = out_path or f"{self.path}.inf"
        try:
            with h5.File(self.path, "r") as f:
                w = f.attrs.get("geospatial_lon_min", -180.0)
                e = f.attrs.get("geospatial_lon_max", 180.0)
                s = f.attrs.get("geospatial_lat_min", -90.0)
                n = f.attrs.get("geospatial_lat_max", 90.0)

            wkt = f"POLYGON (({w} {n}, {e} {n}, {e} {s}, {w} {s}, {w} {n}))"
            meta = {
                "numpts": 0,  # Update this to extract numpys from header
                "minmax": [float(w), float(e), float(s), float(n), -math.inf, math.inf],
                "wkt": wkt,
            }

            with open(out_path, "w") as out:
                json.dump(meta, out, indent=4)

            return meta

        except Exception as e:
            logger.debug(f"Failed to extract native HDF5 bounds: {e}")
            return {}

    # ==============================================
    # Fetch AUX ATL* Data (Stubbed for Fetchez)
    # ==============================================
    def _aux_failed(self, message, cause=None):
        """Raise AuxiliaryDataError, or with strict_aux off, warn and let the read go on."""
        if self.strict_aux:
            raise AuxiliaryDataError(message) from cause
        logger.warning(f"{message} Continuing without it (strict_aux is off).")

    def fetch_atlxx(self, atl03_fn, short_name="ATL08"):
        """Return the path of the ATLxx granule that goes with an ATL03 granule.

        It is taken from the ATL03 file's folder or the cache if a readable copy is
        there (an unreadable one in the cache is deleted and fetched again), and
        otherwise looked up at NASA and downloaded into the cache.

        Returns None if no such granule exists, which is routine (open ocean has no
        ATL08, and most of the world no ATL24): the ATL03 granule is then read
        without that product. Raises AuxiliaryDataError if the lookup or the
        download fails, so that a failure is not taken for a missing granule; with
        strict_aux off, logs a warning and returns None instead.
        """

        try:
            from fetchez.modules import earthdata
        except ImportError:
            logger.warning(
                "Fetchez Earthdata module not found. Cannot fetch aux ATL data."
            )
            return None

        bn = os.path.basename(atl03_fn)
        parts = bn.split("_")
        if len(parts) < 4:
            return None

        atlxx_filter = "_".join(parts[1:4])
        atlxx_filter_no_ver = "_".join(parts[1:3])

        # Match on timestamp, track and release. Only products that are safe
        # to pair across releases may fall back to timestamp and track alone.
        filters = [atlxx_filter]
        if short_name.upper() in CROSS_RELEASE_AUX:
            filters.append(atlxx_filter_no_ver)

        # Check Local/Cache
        for d in [os.path.dirname(atl03_fn), self.cache_dir]:
            for filt in filters:
                matches = glob.glob(os.path.join(d, f"{short_name}_{filt}*.h5"))
                for match in _newest_first(matches):
                    if _readable_h5(match):
                        return match
                    # A partial download, most likely. Only the cache is ours to
                    # clean up; a file elsewhere is left alone.
                    if os.path.abspath(d) == os.path.abspath(self.cache_dir):
                        logger.warning(
                            f"{os.path.basename(match)} in the cache is not a readable "
                            "HDF5 file (an interrupted download?); deleting it and "
                            "fetching it again."
                        )
                        os.remove(match)
                    else:
                        logger.warning(
                            f"Ignoring {match}: it is not a readable HDF5 file."
                        )

        for filt in filters:
            fetcher = earthdata.IceSat2(
                src_region=None,
                verbose=self.verbose,
                outdir=os.path.abspath(self.cache_dir),
                short_name=short_name,
                filename_filter=filt,
                version="",
            )
            try:
                fetcher.run()
            except Exception as e:
                self._aux_failed(
                    f"Looking up the {short_name} granule for {bn} failed: {e}", e
                )
                return None

            if fetcher.results:
                # Same ordering as the cache check above, so a cached file and a
                # fresh search agree on which granule wins.
                fetcher.results.sort(
                    key=lambda e: os.path.basename(e.get("dst_fn", "")),
                    reverse=True,
                )
                entry = fetcher.results[0]
                dst_fn = entry["dst_fn"]
                try:
                    status = fetcher.fetch_entry(entry, check_size=True)
                except Exception as e:
                    status = e
                if status == 0 and _readable_h5(dst_fn):
                    return dst_fn
                # Don't leave a partial file for the cache check to find next time.
                if os.path.exists(dst_fn):
                    os.remove(dst_fn)
                self._aux_failed(
                    f"Downloading {os.path.basename(dst_fn)} ({short_name} for {bn}) "
                    f"failed (status {status!r})."
                )
                return None

        # Debug, not a warning: plenty of ATL03 granules (open ocean, for one)
        # never had an ATL08 product, so this is routine.
        if short_name.upper() not in CROSS_RELEASE_AUX:
            logger.debug(
                f"No {short_name} granule of release {parts[3]} found for {bn}; "
                f"{short_name} classifications will not be applied."
            )

        return None

    # ==============================================
    # Processing Methods (Ported from CUDEM)
    # ==============================================
    def apply_atl09_data(self, df, atl09_fn, laser):
        """Map ATL09 Apparent Surface Reflectance to ATL03 photons."""

        try:
            with h5.File(atl09_fn, "r") as f:
                target_profile = None
                current_gt = laser[:3]
                for p_num in range(1, 4):
                    profile = f"profile_{p_num}"
                    if profile not in f:
                        continue
                    if f"profile_{current_gt[-1]}" == profile:
                        target_profile = profile
                        break

                if target_profile is None:
                    target_profile = f"profile_{laser[2]}"
                if target_profile not in f:
                    return df

                grp = f[f"{target_profile}/high_rate"]
                if "apparent_surf_reflec" not in grp:
                    return df

                reflec = grp["apparent_surf_reflec"][...]
                seg_beg = grp["ds_segment_id_beg"][...]
                seg_end = grp["ds_segment_id_end"][...]
                reflec[reflec > 1e30] = np.nan

                min_seg = df["ph_segment_id"].min()
                max_seg = df["ph_segment_id"].max()
                overlap_mask = (seg_end >= min_seg) & (seg_beg <= max_seg)
                if not np.any(overlap_mask):
                    return df

                r_sub = reflec[overlap_mask]
                b_sub = seg_beg[overlap_mask]
                e_sub = seg_end[overlap_mask]

                lookup_len = max_seg - min_seg + 1
                lookup_arr = np.full(lookup_len, np.nan, dtype=np.float32)

                for r_val, s_start, s_stop in zip(r_sub, b_sub, e_sub):
                    start_idx = max(0, s_start - min_seg)
                    stop_idx = min(lookup_len, s_stop - min_seg + 1)
                    if start_idx < stop_idx:
                        lookup_arr[start_idx:stop_idx] = r_val

                ph_offsets = df["ph_segment_id"].values - min_seg
                valid_offsets = (ph_offsets >= 0) & (ph_offsets < lookup_len)

                if "reflectance" not in df.columns:
                    df["reflectance"] = np.nan

                mapped_values = lookup_arr[ph_offsets[valid_offsets]]
                df.loc[df.index[valid_offsets], "reflectance"] = mapped_values
        except Exception as e:
            logger.warning(f"Failed to apply ATL09 data: {e}")
        return df

    def calculate_pseudo_reflectance(self, df, is_strong=True):
        try:
            if is_strong:
                signal_mask = df["confidence"] >= 3
                divisor = 29.0
                min_photons = 0
            else:
                signal_mask = df["confidence"] >= 4
                divisor = 7.25
                min_photons = 5

            if not np.any(signal_mask):
                df["reflectance"] = np.nan
                return df

            segment_counts = (
                df.loc[signal_mask, ["ph_segment_id"]].groupby("ph_segment_id").size()
            )
            if min_photons > 0:
                segment_counts = segment_counts.where(
                    segment_counts >= min_photons, np.nan
                )

            pseudo_reflec = segment_counts / divisor
            pseudo_reflec = pseudo_reflec.clip(upper=4.0)
            df["reflectance"] = df["ph_segment_id"].map(pseudo_reflec)

        except Exception as e:
            logger.warning(f"Pseudo-reflectance calculation failed: {e}")
        return df

    def apply_atl08_classifications(self, df, atl08_fn, laser, seg_id, seg_starts):
        """Copy ATL08's photon classes onto the ATL03 photons of one beam.

        ATL08 names a photon by its geolocation segment and its ordinal within
        it; the photon's row in ``df`` is the segment's first row (``seg_starts``,
        aligned with ``seg_id``) plus that ordinal.
        """
        try:
            with h5.File(atl08_fn, "r") as f:
                if laser not in f:
                    return df
                sig = f[f"/{laser}/signal_photons"]
                ph_seg = df["ph_segment_id"].to_numpy()
                if len(ph_seg) == 0:
                    return df
                # The segments of this file's photons: one entry per run of
                # equal ids is enough for a membership test, and costs no hashing.
                relevant_segments = ph_seg[np.r_[True, ph_seg[1:] != ph_seg[:-1]]]

                # ATL08 covers the whole granule, in segment order, so only
                # the stretch this file's segments span is read.
                found = _read_sorted_block(
                    sig["ph_segment_id"],
                    relevant_segments.min(),
                    relevant_segments.max(),
                )
                if found is None:
                    block, atl08_seg = slice(None), sig["ph_segment_id"][...]
                else:
                    block = slice(found[0], found[0] + len(found[1]))
                    atl08_seg = found[1]
                mask = np.isin(atl08_seg, relevant_segments)
                if not np.any(mask):
                    return df
                atl08_flag = sig["classed_pc_flag"][block]
                atl08_idx = sig["classed_pc_indx"][block]

                # Look each ATL08 segment up in seg_id by bisection.
                wanted = atl08_seg[mask]
                order = np.argsort(seg_id, kind="stable")
                at = order[
                    np.clip(np.searchsorted(seg_id[order], wanted), 0, len(seg_id) - 1)
                ]
                valid_seg_mask = seg_id[at] == wanted
                atl03_indices = seg_starts[at[valid_seg_mask]] + (
                    atl08_idx[mask][valid_seg_mask] - 1
                )

                valid_idx_mask = (atl03_indices >= 0) & (atl03_indices < len(df))
                final_indices = atl03_indices[valid_idx_mask]

                values_to_assign = atl08_flag[mask][valid_seg_mask][valid_idx_mask]
                df.loc[df.index[final_indices], "ph_h_classed"] = values_to_assign
        except Exception as e:
            self._aux_failed(
                f"Applying ATL08 file {os.path.basename(atl08_fn)} to {laser} of "
                f"{os.path.basename(self.fn)} failed: {e}",
                e,
            )
        return df

    def apply_atl12_classifications(self, df, atl12_fn, laser):
        try:
            with h5.File(atl12_fn, "r") as f:
                if laser not in f:
                    return df
                path = f"/{laser}/ssh_segments/stats"
                if path not in f or "segment_id_beg" not in f[path]:
                    return df

                atl12_seg = f[f"{path}/segment_id_beg"][...]
                is_ocean = df["ph_segment_id"].isin(atl12_seg)
                mask = is_ocean & (df["ph_h_classed"] < 40)
                df.loc[mask, "ph_h_classed"] = 44
        except Exception as e:
            logger.warning(f"Failed to apply ATL12 classifications: {e}")
        return df

    def apply_atl13_classifications(self, df, atl13_fn, laser):
        try:
            with h5.File(atl13_fn, "r") as f:
                if laser not in f:
                    return df
                if f"/{laser}/segment_id_beg" not in f:
                    return df
                atl13_seg = f[f"/{laser}/segment_id_beg"][...]
                is_water = df["ph_segment_id"].isin(atl13_seg)
                _classes = [1, 41, 44]
                mask = is_water & (df["ph_h_classed"].isin(_classes))
                df.loc[mask, "ph_h_classed"] = 42
        except Exception as e:
            logger.warning(f"Failed to apply ATL13 classifications: {e}")
        return df

    def apply_atl24_classifications(self, df, atl24_fn, laser, geoseg_beg, geoseg_end):
        try:
            with h5.File(atl24_fn, "r") as f:
                if laser not in f:
                    return df
                grp = f[laser]
                if df.empty:
                    return df
                try:
                    epoch = float(
                        np.ravel(f["ancillary_data/atlas_sdp_gps_epoch"][...])[0]
                    )
                    # Read only the stretch of ATL24 that overlaps this ATL03
                    # file, or all of it if it is not stored in time order.
                    atl03_time = _as_atl24_time(df["delta_time"].to_numpy(), epoch)
                    found = _read_sorted_block(
                        grp["delta_time"],
                        atl03_time.min() - ATL24_PULSE_TOLERANCE,
                        atl03_time.max() + ATL24_PULSE_TOLERANCE,
                    )
                    if found is None:
                        block, atl24_dt = slice(None), grp["delta_time"][...]
                    else:
                        block = slice(found[0], found[0] + len(found[1]))
                        atl24_dt = found[1]
                    atl24_class = grp["class_ph"][block]
                    atl24_index_ph = grp["index_ph"][block]
                    atl24_conf = grp["confidence"][block]
                    atl24_lat = grp["lat_ph"][block]
                    atl24_lon = grp["lon_ph"][block]
                    atl24_z = grp["ortho_h"][block]
                    atl24_ellipse_h = grp["ellipse_h"][block]
                    atl24_surface_h = grp["surface_h"][block]
                except KeyError as e:
                    self._aux_failed(
                        f"ATL24 file {os.path.basename(atl24_fn)} is missing a "
                        f"dataset in {laser}: {e}",
                        e,
                    )
                    return df

                is_bathy = atl24_class == 40
                if self.min_bathy_confidence is not None:
                    is_bathy &= atl24_conf >= self.min_bathy_confidence
                if not np.any(is_bathy):
                    return df

                # ATL24 leaves the sea surface un-refracted, and unclassified
                # photons at or above it.
                unrefracted = (atl24_class == 41) | (
                    (atl24_class == 0) & (atl24_surface_h - atl24_z <= 0)
                )
                atl03_h_ph = (
                    df["photon_meantide"].to_numpy()
                    - df["photon_tide_f2m"].to_numpy()
                    + df["photon_geoid"].to_numpy()
                    + df["photon_f2m"].to_numpy()
                )

                # Join ATL24 → ATL03 photon by photon. delta_time is per
                # transmit pulse, and a pulse usually returns several photons,
                # so it cannot pick out the seafloor photon on its own. df must
                # still hold every heights row of this beam, in file order.
                found = _atl24_rows_in_atl03(
                    df["delta_time"].to_numpy(),
                    atl24_dt,
                    atl24_index_ph,
                    epoch,
                    atl03_h=atl03_h_ph,
                    atl24_h=atl24_ellipse_h,
                    unrefracted=unrefracted,
                )
                if found is None:
                    self._aux_failed(
                        f"ATL24 photons of {os.path.basename(atl24_fn)} do not line "
                        f"up with {laser} in {os.path.basename(self.fn)}."
                    )
                    return df
                in_file, all_rows = found
                if all_rows is None:
                    # This beam's few photons cannot be placed. That says nothing
                    # against the rest of the granule, so go on with that.
                    n_bathy = np.count_nonzero(is_bathy & in_file)
                    if n_bathy:
                        logger.warning(
                            f"Cannot tell which photons of {laser} in "
                            f"{os.path.basename(self.fn)} are the {n_bathy} seafloor "
                            f"photon(s) of {os.path.basename(atl24_fn)}, so they are "
                            "not labeled: neither pulse times nor heights settle it."
                        )
                    return df

                # all_rows runs over the ATL24 photons flagged in_file, in order.
                rows = all_rows[is_bathy[in_file]]
                is_bathy &= in_file
                if len(rows):
                    # ATL24's positions come from the ATL03 release it was built
                    # from. Measure how far that puts them from this file's, on
                    # the photons ATL24 leaves un-refracted, and take it off, so
                    # that bathymetry keeps ATL24's refraction correction but
                    # sits among this file's photons like every other class.
                    unrefracted &= in_file
                    ref_rows = all_rows[unrefracted[in_file]]
                    atl03_lat = df["latitude"].to_numpy()
                    atl03_lon = df["longitude"].to_numpy()
                    shift = _atl24_release_shift(
                        atl24_dt[unrefracted],
                        {
                            "lat": atl24_lat[unrefracted] - atl03_lat[ref_rows],
                            "lon": atl24_lon[unrefracted] - atl03_lon[ref_rows],
                            "h": atl24_ellipse_h[unrefracted] - atl03_h_ph[ref_rows],
                        },
                        atl24_dt[is_bathy],
                    )
                    if shift is None:
                        logger.warning(
                            f"Too few un-refracted ATL24 photons in {laser} of "
                            f"{os.path.basename(self.fn)} to tie ATL24 positions to "
                            "this ATL03 file; bathymetry keeps ATL24's positions"
                        )
                        shift = {"lat": 0.0, "lon": 0.0, "h": 0.0}

                    matched = df.index[rows]
                    df.loc[matched, "ph_h_classed"] = atl24_class[is_bathy].astype(int)
                    df.loc[matched, "bathy_confidence"] = atl24_conf[is_bathy]
                    df.loc[matched, "latitude"] = atl24_lat[is_bathy] - shift["lat"]
                    df.loc[matched, "longitude"] = atl24_lon[is_bathy] - shift["lon"]

                    # ATL24's ortho_h is a tide-free EGM2008 orthometric height —
                    # the same frame as this reader's "geoid" output (h_ortho).
                    # Convert it into whatever vertical_datum was requested using
                    # the matched ATL03 photon's own geoid/tide terms, so bathy
                    # photons land in the same frame as every other class instead
                    # of silently staying geoid-referenced.
                    atl24_ortho = (atl24_z[is_bathy] - shift["h"]).astype(atl24_z.dtype)
                    p_geoid_m = df["photon_geoid"].to_numpy()[rows]
                    p_f2m_m = df["photon_f2m"].to_numpy()[rows]
                    p_tide_f2m_m = df["photon_tide_f2m"].to_numpy()[rows]

                    if self.vertical_datum == "geoid-mean-tide":
                        converted = atl24_ortho + p_tide_f2m_m - p_f2m_m
                    elif self.vertical_datum == "ellipsoid-mean-tide":
                        converted = atl24_ortho + p_geoid_m + p_tide_f2m_m
                    elif self.vertical_datum == "geoid":
                        converted = atl24_ortho
                    else:
                        converted = atl24_ortho + p_geoid_m  # ellipsoid

                    df.loc[matched, "photon_height"] = converted
        # A granule read without its bathymetry looks the same as one that has
        # none, so a file that can't be read, or a step here that breaks, stops
        # the read rather than leaving the seafloor unclassified unnoticed.
        except AuxiliaryDataError:
            raise
        except Exception as e:
            self._aux_failed(
                f"Applying ATL24 file {os.path.basename(atl24_fn)} to {laser} of "
                f"{os.path.basename(self.fn)} failed: {e}",
                e,
            )
        return df

    def classify_outliers_algo(self, df, multiplier=3.0):
        try:
            candidate_mask = (df["confidence"] >= 3) & (df["ph_h_classed"] != 0)
            if not np.any(candidate_mask):
                return df
            subset = df.loc[candidate_mask, ["ph_segment_id", "photon_height"]]
            quartiles = (
                subset.groupby("ph_segment_id")["photon_height"]
                .quantile([0.25, 0.75])
                .unstack()
            )
            mapped_q1 = subset["ph_segment_id"].map(quartiles[0.25])
            mapped_q3 = subset["ph_segment_id"].map(quartiles[0.75])
            iqr = mapped_q3 - mapped_q1
            lower_bound = mapped_q1 - (multiplier * iqr)
            upper_bound = mapped_q3 + (multiplier * iqr)
            is_outlier = (subset["photon_height"] < lower_bound) | (
                subset["photon_height"] > upper_bound
            )
            outlier_indices = subset.index[is_outlier]
            if len(outlier_indices) > 0:
                df.loc[outlier_indices, "ph_h_classed"] = 0
        except Exception as e:
            logger.warning(f"Outlier classification failed: {e}")
        return df

    def classify_bathymetry_algo(self, df, chunk_size=3000, overlap=100):
        # Known Bathymetry Check
        if self.known_bathymetry:
            try:
                pts = list(zip(df["longitude"].values, df["latitude"].values))
                with rasterio.open(self.known_bathymetry) as src:
                    ref_z = np.fromiter(
                        (x[0] for x in src.sample(pts)), dtype=np.float32
                    )

                diff = np.abs(df["photon_height"].values - ref_z)
                is_bathy = diff <= self.known_bathy_threshold
                mask = is_bathy & (df["ph_h_classed"] >= 40)
                df.loc[mask, "ph_h_classed"] = 40
            except Exception as e:
                logger.warning(f"Known bathymetry classification failed: {e}")

        # DBSCAN
        if self.use_dbscan and HAS_SKLEARN:
            try:
                mask_candidates = (
                    (df["ph_h_classed"].isin([-1, 0, 1, 41, 42, 44]))
                    & (df["photon_height"] < 0)
                    & (df["photon_height"] > -100)
                )
                if np.count_nonzero(mask_candidates) < self.dbscan_min_samples:
                    return df

                candidate_indices = df.index[mask_candidates]
                subset = df.loc[candidate_indices].copy()
                subset.sort_values("latitude", inplace=True)

                total_points = len(subset)
                chunk_step = chunk_size - overlap
                confirmed_bathy_indices = set()

                for i in range(0, total_points, chunk_step):
                    chunk = subset.iloc[i : i + chunk_size].copy()
                    if len(chunk) < self.dbscan_min_samples:
                        continue

                    lat_scale = (chunk["latitude"] - chunk["latitude"].min()) * 111000
                    X = np.column_stack(
                        (lat_scale.values, chunk["photon_height"].values * 5.0)
                    )

                    db = DBSCAN(
                        eps=self.dbscan_eps,
                        min_samples=self.dbscan_min_samples,
                        metric="euclidean",
                        n_jobs=-1,
                    )
                    labels = db.fit_predict(X)

                    unique_labels = set(labels)
                    if -1 in unique_labels:
                        unique_labels.remove(-1)

                    for k in unique_labels:
                        valid_chunk_indices = chunk.index[labels == k]
                        confirmed_bathy_indices.update(valid_chunk_indices)

                if confirmed_bathy_indices:
                    final_mask = df.index.isin(confirmed_bathy_indices)
                    df.loc[final_mask, "ph_h_classed"] = 40
            except Exception as e:
                logger.warning(f"DBSCAN classification failed: {e}")
        return df

    def classify_buildings_algo(
        self,
        df,
        min_height=4,
        max_roughness=0.25,
        max_range=2.0,
        max_thickness=0.5,
        roughness_window=35,
        ground_window=60,
        min_reflectance=0.6,
        dark_veto_threshold=0.25,
        max_building_length=150,
    ):
        # Works on arrays, by row position: the frame's index plays no part.
        try:
            logger.debug("Attempting to discover building photons...")
            height = df["photon_height"].to_numpy()
            classed = df["ph_h_classed"].to_numpy()
            is_signal = (df["confidence"].to_numpy() >= 3) & (classed != 0)
            if not np.any(is_signal):
                return df

            # A running 5th percentile of every photon's height, noise
            # included, stands in for the ground.
            (ground_proxy,) = _rolling_stats(
                height, ground_window, ground_window // 3, quantiles=(0.05,)
            )
            if np.isnan(ground_proxy).any():
                ground_proxy = pd.Series(ground_proxy).bfill().ffill().to_numpy()
            hag = height.astype(np.float64) - ground_proxy

            is_elevated = (hag >= min_height) & is_signal
            if not np.any(is_elevated):
                return df

            elevated = np.flatnonzero(is_elevated)
            elevated_height = height[elevated]
            # The standard deviation stays with pandas: its running update
            # does not round the way a direct one does.
            local_roughness = (
                pd.Series(elevated_height)
                .rolling(window=roughness_window, center=True, min_periods=5)
                .std()
                .to_numpy()
            )
            high, low, top, bottom = _rolling_stats(
                elevated_height,
                roughness_window,
                5,
                quantiles=(0.90, 0.10),
                extremes=True,
            )
            local_range = top - bottom
            local_thickness = high - low

            mask_geo = (
                (local_roughness <= max_roughness)
                & (local_range <= max_range)
                & (local_thickness <= max_thickness)
            )
            reflectance = None
            if "reflectance" in df.columns:
                reflectance = df["reflectance"].to_numpy()[elevated]
                is_too_dark = reflectance < dark_veto_threshold
                mask_geo = mask_geo & (~is_too_dark)

            mask_rad = np.zeros(len(elevated), dtype=bool)
            if reflectance is not None and not np.isnan(reflectance).all():
                mask_rad = (
                    (local_roughness <= 1.5)
                    & (reflectance >= min_reflectance)
                    & (local_range <= 3.0)
                    & (local_thickness <= 1.5)
                )

            candidates = elevated[mask_geo | mask_rad]
            if len(candidates) == 0:
                return df

            # Candidates more than 20 rows apart belong to different groups.
            breaks = np.flatnonzero(np.diff(candidates) > 20) + 1
            starts = np.r_[0, breaks]
            ends = np.r_[breaks, len(candidates)]
            max_photon_span = max_building_length / 0.7
            group_spans = candidates[ends - 1] - candidates[starts]

            is_wall_jump = np.r_[False, np.abs(np.diff(height)) > min_height]
            group_has_wall = np.logical_or.reduceat(is_wall_jump[candidates], starts)

            valid_group = (group_spans <= max_photon_span) & group_has_wall
            final_rows = candidates[np.repeat(valid_group, ends - starts)]

            if len(final_rows) > 0:
                protected_classes = [40, 41, 42, 44]
                mask = np.zeros(len(df), dtype=bool)
                mask[final_rows] = True
                mask &= ~np.isin(classed, protected_classes)
                df.loc[mask, "ph_h_classed"] = 7
                logger.debug(
                    f"Classified {np.count_nonzero(mask)} photons as Buildings"
                )
            else:
                logger.debug("No building photons classified")
        except Exception as e:
            logger.warning(f"Building classification failed: {e}")
        return df

    def classify_nearshore_roughness(
        self,
        df,
        height_window=2.5,
        max_roughness=1.5,
        use_reflectance=True,
        surf_reflectance=0.4,
    ):
        try:
            signal_mask = (df["confidence"] >= 3) & (df["ph_h_classed"] != 0)
            if not np.any(signal_mask):
                return df

            aggs = {"photon_height": ["median", "std"]}
            if use_reflectance and "reflectance" in df.columns:
                aggs["reflectance"] = "median"
            signal_df = df.loc[signal_mask, ["ph_segment_id", *aggs]]
            grouped = signal_df.groupby("ph_segment_id")
            seg_stats = grouped.agg(aggs)
            seg_stats.columns = [
                "_".join(col).strip() for col in seg_stats.columns.values
            ]

            is_near_geoid = seg_stats["photon_height_median"].abs() <= height_window
            is_calm = is_near_geoid & (seg_stats["photon_height_std"] <= 0.3)

            is_surf = np.zeros(len(seg_stats), dtype=bool)
            if use_reflectance and "reflectance_median" in seg_stats.columns:
                is_surf = (
                    is_near_geoid
                    & (seg_stats["photon_height_std"] > 0.3)
                    & (seg_stats["photon_height_std"] <= max_roughness)
                    & (seg_stats["reflectance_median"] >= surf_reflectance)
                )
            elif not use_reflectance:
                is_surf = is_near_geoid & (
                    seg_stats["photon_height_std"] <= max_roughness
                )

            valid_water_segs = seg_stats.index[is_calm | is_surf]
            if len(valid_water_segs) == 0:
                return df

            is_water_segment = df["ph_segment_id"].isin(valid_water_segs)
            is_within_window = df["photon_height"].abs() <= height_window
            mask = is_water_segment & is_within_window & (df["ph_h_classed"] < 40)
            df.loc[mask, "ph_h_classed"] = 41
        except Exception as e:
            logger.warning(f"Nearshore classification failed: {e}")
        return df

    def classify_inland_water_algo(
        self,
        df,
        max_roughness=0.3,
        max_reflectance=0.25,
        max_range=0.75,
        fill_gaps=True,
        gap_window=15,
        fill_threshold=0.3,
    ):
        try:
            if "reflectance" not in df.columns:
                return df
            signal_mask = (df["confidence"] >= 3) & (df["ph_h_classed"] != 0)
            if not np.any(signal_mask):
                return df
            signal_df = df.loc[
                signal_mask, ["ph_segment_id", "photon_height", "reflectance"]
            ]

            grouped = signal_df.groupby("ph_segment_id")
            seg_stats = grouped.agg(
                {
                    "photon_height": ["std", "count", "max", "min"],
                    "reflectance": "median",
                }
            )
            seg_stats.columns = [
                "_".join(col).strip() for col in seg_stats.columns.values
            ]
            seg_stats["height_ptp"] = (
                seg_stats["photon_height_max"] - seg_stats["photon_height_min"]
            )

            is_dark_water = (
                (seg_stats["photon_height_std"] <= max_roughness)
                & (seg_stats["reflectance_median"] <= max_reflectance)
                & (seg_stats["photon_height_count"] > 3)
            )
            is_specular_water = (seg_stats["reflectance_median"] > 1.5) & (
                seg_stats["photon_height_std"] <= max_roughness
            )
            is_sparse_water = (
                (seg_stats["photon_height_count"] >= 3)
                & (seg_stats["photon_height_count"] <= 10)
                & (seg_stats["photon_height_std"] <= 0.1)
            )

            seg_stats["is_water"] = (
                is_dark_water | is_specular_water | is_sparse_water
            ).astype(int)

            if fill_gaps:
                seg_stats.sort_index(inplace=True)
                neighbor_water_rate = (
                    seg_stats["is_water"]
                    .rolling(window=gap_window, center=True, min_periods=1)
                    .mean()
                )
                is_safe_to_overwrite = (seg_stats["height_ptp"] <= 4.0) & (
                    seg_stats["photon_height_std"] <= 2.5
                )
                is_gap_fill = (
                    (neighbor_water_rate > fill_threshold)
                    & (is_safe_to_overwrite)
                    & (seg_stats["is_water"] == 0)
                )
                seg_stats.loc[is_gap_fill, "is_water"] = 1

            valid_water_segs = seg_stats.index[seg_stats["is_water"] == 1]
            if len(valid_water_segs) == 0:
                return df

            is_water_photon = df["ph_segment_id"].isin(valid_water_segs)
            mask = is_water_photon & (df["ph_h_classed"] < 40)
            df.loc[mask, "ph_h_classed"] = 42
        except Exception as e:
            logger.warning(f"Inland water classification failed: {e}")
        return df

    def classify_canopy_algo(
        self,
        df,
        min_height=1.5,
        ground_window=1000,
        roughness_window=21,
        min_roughness=0.4,
        max_reflectance=0.45,
    ):
        """Attept to identify false-positive ground photons in dense vegetation and reclassifies them as canopy."""

        try:
            logger.debug("Attempting to reclassify false-positive canopy photons...")

            # Only target photons currently classified as Ground (1) or Unclassified (-1)
            target_mask = (df["confidence"] >= 3) & (df["ph_h_classed"].isin([-1, 1]))
            if not np.any(target_mask):
                return df

            subset = df[target_mask].copy()

            ground_proxy = (
                subset["photon_height"]
                .rolling(
                    window=ground_window, center=True, min_periods=ground_window // 4
                )
                .quantile(0.05)
            )
            ground_proxy = ground_proxy.bfill().ffill()

            hag = subset["photon_height"] - ground_proxy
            roller = subset["photon_height"].rolling(
                window=roughness_window, center=True, min_periods=5
            )
            subset["local_roughness"] = roller.std()

            is_canopy = (hag >= min_height) & (
                subset["local_roughness"] >= min_roughness
            )

            if "reflectance" in subset.columns and subset["reflectance"].notna().any():
                is_dark = subset["reflectance"] <= max_reflectance
                is_canopy = is_canopy & is_dark

            canopy_indices = subset.index[is_canopy]
            if len(canopy_indices) > 0:
                df.loc[canopy_indices, "ph_h_classed"] = 2  # Set to ATL08 Canopy Class
                logger.info(
                    f"Reclassified {len(canopy_indices)} false ground photons to Canopy (Class 2)"
                )

        except Exception as e:
            logger.warning(f"Canopy classification failed: {e}")

        return df

    def _mask_cache_key(self, source):
        cache_dir = os.path.abspath(self.cache_dir) if self.cache_dir else None
        region = tuple(round(float(v), 6) for v in self.region.to_list())
        return (source, region, cache_dir)

    def _get_land_tree(self):
        """The OSM coastline landmask of the region as an STRtree, built once per process."""

        if not self.region:
            return None

        return _cached_mask_tree(
            self._mask_cache_key("osm_landmask"), self._build_land_tree
        )

    def _build_land_tree(self):
        region_geom = self.region.to_shapely()
        geoms = []

        try:
            land_results = fetchez.get(
                "osm_landmask",
                region=self.region.to_list(),
                outdir=self.cache_dir,
                ignore_failures=False,
            )
            if not land_results:
                return None

            for res in land_results:
                path = res if isinstance(res, str) else res.get("dst_fn")
                if path and os.path.exists(path):
                    geoms.extend(_read_mask_geometries(path, region_geom))
            if geoms:
                # A coastline polygon runs to tens of thousands of vertices.
                # Prepared, a point-in-polygon test on it walks an index of its
                # edges instead of all of them (see _points_in_tree).
                shapely.prepare(geoms)
                return STRtree(geoms)
        except Exception as e:
            logger.warning(f"Failed to build external landmask tree: {e}")
            raise

        return None

    def _get_bldg_tree(self, source="bing"):
        """The building footprints of the region as an STRtree, built once per process."""

        if not self.region:
            return None

        return _cached_mask_tree(
            self._mask_cache_key(source.lower()), lambda: self._build_bldg_tree(source)
        )

    def _build_bldg_tree(self, source="bing"):
        region_geom = self.region.to_shapely()
        geoms = []
        bldg_results = None
        if source.lower() == "bing":
            # Bing Buildings -> Class 7 (Buildings/Noise)
            bldg_results = fetchez.get(
                "bing",
                region=self.region.to_list(),
                outdir=self.cache_dir,
                hooks=["unzip"],
                ignore_failures=False,
            )
        elif source.lower() == "gba":
            # Global Building Atlas -> Class 7 (Buildings/Noise)
            bldg_results = fetchez.get(
                "gba",
                region=self.region.to_list(),
                outdir=self.cache_dir,
                ignore_failures=False,
            )

        if not bldg_results:
            return None

        for res in bldg_results:
            geoms.extend(_read_mask_geometries(res, region_geom))
        if not geoms:
            return None

        # Not prepared: footprints are small, so the exact test on one is cheap,
        # and a prepared index on each of a city's million footprints would
        # multiply the tree's memory.
        return STRtree(geoms)

    def _photons_worth_testing(self, classed, may_become):
        """Rows a mask step has to test, or None for all of them.

        A mask step leaves a photon's class alone or turns it into one of
        ``may_become`` (directly, or through the per-photon steps after it).
        When the reader is filtering by class and none of those is wanted, a
        photon whose class is not wanted either is dropped whichever way the
        test goes, so it is not tested. The steps after the landmask decide
        each photon from its own height, reflectance, position and signal
        flag (a nonzero class), and from segment statistics of the same,
        never from which nonzero class the landmask assigns, except the
        DBSCAN and known-bathymetry passes, which start from classes; with
        either of those on, every photon is tested. The caller adds back any
        photons whose signal flag the step could change.
        """
        if not self.classes or any(c in self.classes for c in may_become):
            return None
        if self.known_bathymetry or (self.use_dbscan and HAS_SKLEARN):
            return None
        return np.isin(classed, self.classes)

    def classify_offshore_by_landmask(self, df, land_tree):
        """Turn land classes that sit out in the water into open ocean (44), or
        nearshore surface (41) when within 5 m of the geoid."""

        classed = df["ph_h_classed"].to_numpy()
        # Only land classifications can be rogue; photons in valid water
        # classes (40-Bathy, 42-Inland Lakes, etc.) are left as they are, so
        # they are not tested. Nor are photons the reader will drop whatever
        # the test says (see _photons_worth_testing): a rogue photon ends up
        # as 44 or 41, or as 42 or 7 in a later step. Noise photons (class 0)
        # are always tested: the steps after this one take a photon's signal
        # flag from its class being nonzero, so turning a noise photon into
        # open ocean changes the segment statistics they build.
        test = ~np.isin(classed, [40, 41, 42, 44])
        worth = self._photons_worth_testing(classed, (44, 41, 42, 7))
        if worth is not None:
            test &= worth | (classed == 0)
        rogue_offshore_land = np.zeros(len(df), dtype=bool)
        rogue_offshore_land[test] = ~_points_in_tree(
            land_tree,
            df["longitude"].to_numpy()[test],
            df["latitude"].to_numpy()[test],
        )

        # Wipe them out and default them to open ocean
        df.loc[rogue_offshore_land, "ph_h_classed"] = 44

        # Set near-surface offshore returns to serve as nearshore/coastline
        is_near_surface = rogue_offshore_land & (
            np.abs(df["photon_height"].to_numpy()) <= 5.0
        )
        df.loc[is_near_surface, "ph_h_classed"] = 41
        return df

    def classify_by_mask_tree(self, dataset, tree, classification, except_classes=[]):
        """Uses pyogrio and Shapely STRtree for point-in-polygon classification."""

        if tree is None:
            return dataset

        try:
            x_vals = (
                dataset["x"].values
                if "x" in dataset.columns
                else dataset["longitude"].values
            )
            y_vals = (
                dataset["y"].values
                if "y" in dataset.columns
                else dataset["latitude"].values
            )
            classed = dataset["ph_h_classed"].to_numpy()
            # Photons the step could not change are not tested.
            test = ~np.isin(classed, except_classes)
            worth = self._photons_worth_testing(classed, (classification,))
            if worth is not None:
                test &= worth
            inside = np.zeros(len(dataset), dtype=bool)
            inside[test] = _points_in_tree(tree, x_vals[test], y_vals[test])

            if np.any(inside):
                dataset.loc[inside, "ph_h_classed"] = classification

                logger.debug(
                    f"External mask classified {np.count_nonzero(inside)} photons."
                )
            else:
                logger.debug("no photons classified by external mask")
        except Exception as e:
            logger.warning(f"Failed to apply mask: {e}")

        return dataset

    # ==============================================
    # Main Reader
    # ==============================================
    def read_atl03(
        self,
        f,
        laser_num,
        orientation=None,
        atl08_fn=None,
        atl09_fn=None,
        atl24_fn=None,
        atl06_fn=None,
        atl12_fn=None,
        atl13_fn=None,
        bldg_tree=None,
        land_tree=None,
    ):
        if orientation is None:
            orientation = f["/orbit_info/sc_orient"][0]
        laser = "gt" + laser_num + self.orientDict[orientation]
        if laser not in f or "heights" not in f[laser]:
            logger.debug(f"Laser {laser} not found in dataset: {self.fn}")
            return None

        try:
            true_sc_orient = f["/orbit_info/sc_orient"][0]
        except KeyError:
            true_sc_orient = 0
        side = laser[-1]
        is_strong = (true_sc_orient == 0 and side == "l") or (
            true_sc_orient == 1 and side == "r"
        )

        try:
            h_grp = f[f"/{laser}/heights"]
            geo_grp = f[f"/{laser}/geolocation"]
            geophys_grp = f[f"/{laser}/geophys_corr"]
            anc = f["ancillary_data"]

            lat = h_grp["lat_ph"][...]
            lon = h_grp["lon_ph"][...]
            h_ph = h_grp["h_ph"][...]
            conf = h_grp["signal_conf_ph"][..., 0]
            dt = h_grp["delta_time"][...]
            seg_ph_cnt = geo_grp["segment_ph_cnt"][...]
            seg_id = geo_grp["segment_id"][...]
            geoseg_beg = anc["start_geoseg"][0]
            geoseg_end = anc["end_geoseg"][0]
            surf_type = geo_grp["surf_type"][...]
            geoid = geophys_grp["geoid"][...]
            geoid_f2m = geophys_grp["geoid_free2mean"][...]
            dem_h = geophys_grp["dem_h"][...]
            tide_earth_f2m = geophys_grp["tide_earth_free2mean"][...]
        except KeyError as e:
            logger.debug(f"Could not parse h5 keys: {e}")
            return None

        ph_seg_ids = np.repeat(seg_id, seg_ph_cnt)
        seg_is_ocean = surf_type[:, 1]
        ph_is_ocean = np.repeat(seg_is_ocean, seg_ph_cnt)

        min_len = min(len(ph_seg_ids), len(h_ph))
        ph_seg_ids = ph_seg_ids[:min_len]
        lat = lat[:min_len]
        lon = lon[:min_len]
        h_ph = h_ph[:min_len]
        conf = conf[:min_len]
        dt = dt[:min_len]

        ph_index_counters = _photon_index_within_segment(seg_ph_cnt, min_len)

        p_geoid = _per_photon(geoid, seg_ph_cnt, min_len)
        p_f2m = _per_photon(geoid_f2m, seg_ph_cnt, min_len)
        p_dem = _per_photon(dem_h, seg_ph_cnt, min_len)
        tide_earth_f2m[tide_earth_f2m > 1e30] = 0.0
        p_tide_earth_f2m = _per_photon(tide_earth_f2m, seg_ph_cnt, min_len)

        h_ellipsoid = h_ph + p_tide_earth_f2m  # mean-tide wgs84 ellipsoid
        h_ortho = h_ph - p_geoid  # tide-free egm2008
        h_meantide = h_ellipsoid - (p_geoid + p_f2m)  # mean-tide egm2008
        h_dem = p_dem - (p_geoid + p_f2m)

        if self.vertical_datum == "geoid-mean-tide":
            z_out = h_meantide
        elif self.vertical_datum == "geoid":
            z_out = h_ortho
        elif self.vertical_datum == "ellipsoid-mean-tide":
            z_out = h_ellipsoid  # h_ph - p_tide_earth_f2m
        else:
            z_out = h_ph

        df = pd.DataFrame(
            {
                "latitude": lat,
                "longitude": lon,
                "photon_height": z_out,
                "laser": laser,
                "fn": self.fn,
                "confidence": conf,
                "delta_time": dt,
                "photon_h_dem": h_dem,
                "photon_meantide": h_meantide,
                "photon_geoid": p_geoid,
                "photon_f2m": p_f2m,
                "photon_tide_f2m": p_tide_earth_f2m,
                "ph_h_classed": -1,
                "bathy_confidence": -1.0,
                "ph_segment_id": ph_seg_ids,
                "ph_index_within_seg": ph_index_counters,
            }
        )
        # Some downstream packages may break when trying to write
        # the laser column with xarray as an object, so we
        # explicitly cast it to S4 here.
        df["laser"] = df["laser"].astype("|S4")

        seg_starts = np.concatenate(([0], np.cumsum(seg_ph_cnt)[:-1]))

        if atl08_fn:
            logger.debug("Apply ATL08 Classifications")
            df = self.apply_atl08_classifications(
                df, atl08_fn, laser, seg_id, seg_starts
            )
        if atl09_fn:
            logger.debug("Apply ATL09 Classifications")
            df = self.apply_atl09_data(df, atl09_fn, laser)
        if "reflectance" not in df.columns or df["reflectance"].isna().all():
            logger.debug("Apply Reflectance Classifications")
            df = self.calculate_pseudo_reflectance(df, is_strong=is_strong)

        logger.debug("Apply Open Ocean Classification")
        is_open_ocean = (ph_is_ocean == 1) & (np.abs(h_ortho) < 2)
        df.loc[is_open_ocean, "ph_h_classed"] = 44
        df = self.classify_outliers_algo(df, multiplier=3.0)

        if atl24_fn:
            logger.debug("Apply ATL24 Classifications")
            df = self.apply_atl24_classifications(
                df, atl24_fn, laser, geoseg_beg, geoseg_end
            )
        if atl13_fn:
            logger.debug("Apply ATL13 Classifications")
            df = self.apply_atl13_classifications(df, atl13_fn, laser)
        if atl12_fn:
            logger.debug("Apply ATL12 Classifications")
            df = self.apply_atl12_classifications(df, atl12_fn, laser)

        if self.use_external_masks and land_tree is not None:
            logger.debug(
                "Enforcing absolute landmask to eliminate rogue offshore land classes"
            )
            df = self.classify_offshore_by_landmask(df, land_tree)

        logger.debug("Apply Near-Shore Classifications")
        df = self.classify_nearshore_roughness(df)
        logger.debug("Apply Inland Water Classifications")
        df = self.classify_inland_water_algo(
            df, max_roughness=0.45, max_reflectance=0.2, max_range=1, fill_gaps=True
        )
        # logger.debug("Apply Canopy Classifications")
        # df = self.classify_canopy_algo(df)

        logger.debug("Apply Building Classifications")
        df = self.classify_buildings_algo(df)

        if self.known_bathymetry or (self.use_dbscan and HAS_SKLEARN):
            logger.debug("Apply Supplemental Bathymetry Classifications")
            df = self.classify_bathymetry_algo(df)

        # df = self.apply_external_masks(df)
        if self.use_external_masks:
            if bldg_tree:
                logger.debug("Apply External Building Classifications")
                df = self.classify_by_mask_tree(
                    df, bldg_tree, 7, except_classes=[40, 41, 42, 44]
                )

        df = df.drop(columns=["photon_geoid", "photon_f2m", "photon_tide_f2m"])

        return df

    def yield_chunks(self):  # We use yield_chunks here instead of raw chunks
        """Pipeline to yield classified points."""

        # bing_geom = None
        # osm_geom = None
        # osm_lakes = None

        if self.atl_version:
            parts = os.path.basename(self.fn).split("_")
            release = parts[3] if len(parts) >= 4 else None
            if release is None:
                logger.warning(
                    f"Cannot read an ATL03 release from the filename of {self.fn}; "
                    f"unable to confirm it is release {self.atl_version}."
                )
            elif release != self.atl_version:
                logger.error(
                    f"Skipping {self.fn}: it is ATL03 release {release}, but "
                    f"release {self.atl_version} was requested."
                )
                return

        bldg_tree = self.bldg_tree
        land_tree = self.land_tree
        if self.use_external_masks:
            # bldg_tree = self._get_bldg_tree(source="gba")
            if bldg_tree is None:
                bldg_tree = self._get_bldg_tree(source="bing")
            if land_tree is None:
                land_tree = self._get_land_tree()

        # Fetch Aux ATLXX Data
        atl08_fn = self.fetch_atlxx(self.fn, "ATL08") if self.classes else None
        atl24_fn = self.fetch_atlxx(self.fn, "ATL24") if self.classes else None
        # atl12_fn = self.fetch_atlxx(self.fn, "ATL12") if self.classes else None
        # atl13_fn = self.fetch_atlxx(self.fn, "ATL13") if self.classes else None
        atl06_fn = None
        atl09_fn = None

        with h5.File(self.fn, "r") as f:
            if self.reject_failed_qa and "quality_assessment" in f:
                if f["/quality_assessment/qa_granule_pass_fail"][0] != 0:
                    logger.warning(f"Skipping failed granule {self.fn}")
                    return

            for i in range(1, 4):
                for orient in range(2):
                    dataset = self.read_atl03(
                        f,
                        str(i),
                        orientation=orient,
                        atl08_fn=atl08_fn,
                        atl09_fn=atl09_fn,
                        atl24_fn=atl24_fn,
                        atl06_fn=atl06_fn,
                        bldg_tree=bldg_tree,
                        land_tree=land_tree,
                    )

                    if dataset is None or dataset.empty:
                        continue

                    if self.confidence_levels:
                        dataset = dataset[
                            dataset["confidence"].isin(self.confidence_levels)
                        ]

                    if self.classes:
                        dataset = dataset[dataset["ph_h_classed"].isin(self.classes)]

                    if dataset.empty:
                        continue

                    # Rename to Standard Schema
                    dataset.rename(
                        columns={
                            "longitude": "x",
                            "latitude": "y",
                            "photon_height": "z",
                        },
                        inplace=True,
                    )

                    if self.region:
                        xmin = getattr(self.region, "xmin", self.region[0])
                        xmax = getattr(self.region, "xmax", self.region[1])
                        ymin = getattr(self.region, "ymin", self.region[2])
                        ymax = getattr(self.region, "ymax", self.region[3])

                        dataset = dataset[
                            (dataset["x"] >= xmin)
                            & (dataset["x"] <= xmax)
                            & (dataset["y"] >= ymin)
                            & (dataset["y"] <= ymax)
                        ]

                    if dataset.empty:
                        continue

                    yield dataset.to_records(index=False)


# ==============================================
# Testing reader/stream hook
# ==============================================
# class ATL03Stream(FetchHook):
#     name = "atl03_stream"
#     meta_stage = "format"
#     meta_category = "format-stream"

#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         self.params = kwargs

#     def run(self, entries):
#         for mod, entry in entries:
#             dst_fn = entry.get("dst_fn")

#             if dst_fn and dst_fn.endswith(".h5") and os.path.exists(dst_fn):
#                 logger.info(
#                     f"[{self.name}] Initiating raw ATL03 stream for {os.path.basename(dst_fn)}"
#                 )

#                 reader = ATL03RawReader(dst_fn, **self.params)
#                 entry["stream"] = reader.yield_chunks()
#                 entry["stream_type"] = "xyz_recarray"

#         return entries


# class ATL03RawReader:
#     """A reader for raw ICESat-2 ATL03 HDF5 files.
#     Yields chunks of NumPy structured arrays containing photons across all 6 beams.

#     Usage:
#       --hook read_atl03
#     """

#     def __init__(self, src_fn, chunk_size=1000000, **kwargs):
#         self.src_fn = src_fn
#         self.chunk_size = int(chunk_size)
#         self.beams = ["gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"]

#     def yield_chunks(self):
#         try:
#             with h5.File(self.src_fn, "r") as f:
#                 for beam in self.beams:
#                     if beam not in f or f"{beam}/heights" not in f:
#                         continue

#                     h_grp = f[f"{beam}/heights"]

#                     if not all(k in h_grp for k in ["lon_ph", "lat_ph", "h_ph"]):
#                         logger.warning(
#                             f"[{self.src_fn}] Missing spatial arrays in beam {beam}"
#                         )
#                         continue

#                     total_pts = h_grp["h_ph"].shape[0]
#                     if total_pts == 0:
#                         continue

#                     logger.debug(
#                         f"[{self.src_fn}] Streaming {total_pts} photons from {beam}..."
#                     )

#                     for i in range(0, total_pts, self.chunk_size):
#                         chunk_end = min(i + self.chunk_size, total_pts)
#                         n_pts = chunk_end - i

#                         dt = [
#                             ("x", "f8"),
#                             ("y", "f8"),
#                             ("z", "f4"),
#                             ("w", "f4"),
#                             ("delta_time", "f8"),
#                             ("beam", "S4"),
#                         ]

#                         chunk_arr = np.zeros(n_pts, dtype=dt)
#                         chunk_arr["x"] = h_grp["lon_ph"][i:chunk_end]
#                         chunk_arr["y"] = h_grp["lat_ph"][i:chunk_end]
#                         chunk_arr["z"] = h_grp["h_ph"][i:chunk_end]

#                         if "delta_time" in h_grp:
#                             chunk_arr["delta_time"] = h_grp["delta_time"][i:chunk_end]
#                         chunk_arr["beam"] = beam.encode("utf-8")

#                         if "signal_conf_ph" in h_grp:
#                             # ATL03 confidence is an (N, 5) array for 5 surface types.
#                             # Taking the max across axis 1 securely grabs the highest
#                             # confidence rating this photon received across any algorithm!
#                             conf_block = h_grp["signal_conf_ph"][i:chunk_end]
#                             if conf_block.ndim == 2:
#                                 chunk_arr["w"] = np.max(conf_block, axis=1)
#                             else:
#                                 chunk_arr["w"] = conf_block

#                         yield chunk_arr

#         except Exception as e:
#             logger.error(f"[ATL03] Failed to parse ATL03 {self.src_fn}: {e}")
