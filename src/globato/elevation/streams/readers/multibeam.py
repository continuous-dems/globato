#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.streams.readers.multibeam
~~~~~~~~~~~~~~~~~~~

Multibeam Reader.
Provides a native Python reader for MB-System Format 71 (.fbt).
Falls back to MB-System subprocess calls for raw vendor formats.

:copyright: (c) 2010-2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import os
import struct
import logging
import numpy as np
import pandas as pd

from .base import BaseGlobatoReader

from globato.utils import yield_cmd
from fetchez.utils import float_or

logger = logging.getLogger(__name__)


# MB-System format 71 (.fbt) record IDs and data-record headers.
FBT_V1, FBT_V2, FBT_V3 = 25700, 28270, 17476
FBT_V4, FBT_V5 = 22068, 22069
FBT_COMMENT1, FBT_COMMENT2 = 8995, 25443
FBT_HEADERS = {
    FBT_V5: (96, "dddddfffffffiiiiffbBBB"),
    FBT_V4: (88, "dddddfffffffhhhhffbBBB"),
    FBT_V3: (46, "hhhhhHHHHHHhhhhhiihhh"),
    FBT_V2: (42, "hhhhhHHHHHHhhhhhhhhhh"),
    FBT_V1: (36, "hhhhhHHHHHHhhhhhhh"),
}


def _fbt_records(buf):
    """Parse the data-record headers of an .fbt file.

    Returns per-record lists: byte offset of the beam flags, big-endian,
    beams_bath, beams_amp, lon, lat, sensor_depth, heading, depth_scale and
    distance_scale. Records are skipped, and reading stops, exactly where the
    record-by-record reader did.
    """
    unpack_from = struct.unpack_from
    size = len(buf)
    pos = 0
    records = []
    while pos + 2 <= size:
        le_flag = unpack_from("<H", buf, pos)[0]
        be_flag = unpack_from(">H", buf, pos)[0]
        pos += 2

        # Check Asymmetric Modern Flags
        if le_flag in (FBT_V4, FBT_V5):
            endian, flag = "<", le_flag
        elif be_flag in (FBT_V4, FBT_V5):
            endian, flag = ">", be_flag

        # Check Symmetric Legacy Flags
        elif le_flag in (FBT_V1, FBT_V2, FBT_V3, FBT_COMMENT1, FBT_COMMENT2):
            flag, endian = le_flag, "<"  # Default for comments
            if flag in (FBT_V1, FBT_V2, FBT_V3):
                # Peek at the year to determine the true endianness of the data.
                # (Note: Old files often stored 2-digit years like '98')
                if pos + 2 > size:
                    raise ValueError("truncated legacy record")
                y_le = unpack_from("<h", buf, pos)[0]
                endian = "<" if 0 <= y_le <= 2050 else ">"
        else:
            continue

        # Process Comments
        if flag == FBT_COMMENT2:
            pos += 128
            continue
        if flag == FBT_COMMENT1:
            pos += 36 + 128
            continue

        # Read Data Headers
        h_size, fmt = FBT_HEADERS[flag]
        if pos + h_size > size:
            break
        h = unpack_from(endian + fmt, buf, pos)
        pos += h_size
        if flag in (FBT_V4, FBT_V5):
            lon, lat, sensor_depth = h[1], h[2], h[3]
            heading = h[5]
            beams_bath, beams_amp, pixels_ss = h[12], h[13], h[14]
            depth_scale, distance_scale = h[16], h[17]
        else:
            lon = (h[5] / 60.0) + (h[6] / 600000.0)
            lat = (h[7] / 60.0) + (h[8] / 600000.0) - 90.0
            heading = h[9] * 360.0 / 65536.0
            beams_bath, beams_amp, pixels_ss = h[11], h[12], h[13]
            depth_scale, distance_scale = h[14] / 1000.0, h[15] / 1000.0
            sensor_depth = h[16] / 1000.0 if flag == FBT_V3 else 0.0

        if beams_bath < 0 or beams_amp < 0 or pixels_ss < 0 or beams_bath > 10000:
            logger.warning("Corrupt array lengths parsed. Falling back to mblist.")
            continue

        if lon > 180:
            lon -= 360

        # Beam flags (1 byte) and bath, across- and along-track (2 bytes each),
        # then amplitudes; a record whose arrays are cut off ends the file.
        need = beams_bath * 7 + (beams_amp * 2 if beams_amp > 0 else 0)
        if pos + need > size:
            break
        records.append(
            (
                pos,
                endian == ">",
                beams_bath,
                beams_amp,
                lon,
                lat,
                sensor_depth,
                heading,
                depth_scale,
                distance_scale,
            )
        )
        pos += need
        if pixels_ss > 0:
            pos += pixels_ss * 2 * 3
    return records


def _int16_at(data, offsets, big):
    """Signed 16-bit values at byte ``offsets`` (any alignment) of ``data``."""
    lo = data[offsets].astype(np.uint16)
    hi = data[offsets + 1].astype(np.uint16)
    return np.where(big, (lo << 8) | hi, lo | (hi << 8)).view(np.int16)


# Beams decoded per chunk. Peak memory is a few hundred bytes per beam, so a
# chunk of 1 million beams needs a few hundred MB, whatever the file's size.
FBT_CHUNK_BEAMS = 1_000_000

_FBT_FIELDS = (
    "start",
    "big",
    "n",
    "n_amp",
    "lon",
    "lat",
    "sensor_depth",
    "heading",
    "depth_scale",
    "distance_scale",
)


class FbtFile:
    """An .fbt file opened for reading its beams in chunks of whole pings.

    The data-record headers are parsed once on opening (``self.headers`` is
    None when the file holds no data records). ``chunks`` then decodes the
    beam arrays a batch of pings at a time, with the same per-beam arithmetic
    as decoding the whole file at once, so the values are the same.
    """

    def __init__(self, path):
        import mmap

        self.headers = None
        self._file = open(path, "rb")
        self._buf = None
        try:
            if os.fstat(self._file.fileno()).st_size == 0:
                return
            self._buf = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            records = _fbt_records(self._buf)
        except BaseException:
            self.close()
            raise
        if records:
            cols = [np.array(v) for v in zip(*records)]
            self.headers = dict(zip(_FBT_FIELDS, cols))
            self.headers["n"] = self.headers["n"].astype(np.int64)
            self.headers["n_amp"] = self.headers["n_amp"].astype(np.int64)
            self.headers["start"] = self.headers["start"].astype(np.int64)
            # Amplitudes are kept only where there is one per sounding;
            # anywhere else the record reader used float zeros, file-wide.
            has_amp = (self.headers["n_amp"] > 0) & (
                self.headers["n_amp"] == self.headers["n"]
            )
            self.headers["has_amp"] = has_amp
            self.float_amplitude = not has_amp.all()

    def close(self):
        if self._buf is not None:
            self._buf.close()
            self._buf = None
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def n_pings(self):
        return 0 if self.headers is None else len(self.headers["n"])

    def batches(self, chunk_beams=FBT_CHUNK_BEAMS):
        """(first, end) ping ranges of about ``chunk_beams`` beams each."""
        n = self.headers["n"]
        if not chunk_beams:
            return [(0, len(n))]
        cum = np.cumsum(n)
        bounds = [0]
        while bounds[-1] < len(n):
            lo = bounds[-1]
            base = cum[lo - 1] if lo else 0
            hi = int(np.searchsorted(cum, base + chunk_beams, side="right"))
            bounds.append(max(hi, lo + 1))
        return list(zip(bounds[:-1], bounds[1:]))

    def chunks(self, chunk_beams=FBT_CHUNK_BEAMS, light=False):
        """Yield the beam columns of each batch of pings.

        With ``light`` only beamflag, amplitude, ping and a ``null_island``
        mask are decoded (positions only for pings that could be within
        0.1 degree of 0, 0), for a cheap first pass over the file.
        """
        for lo, hi in self.batches(chunk_beams):
            cols = self._decode(lo, hi, light)
            if cols is not None:
                yield cols

    def _decode(self, lo, hi, light):
        h = {k: v[lo:hi] for k, v in self.headers.items()}
        n = h["n"]
        record = np.repeat(np.arange(hi - lo), n)
        if record.size == 0:
            return None
        beam = np.arange(record.size) - np.repeat(np.cumsum(n) - n, n)
        at = h["start"][record]
        nb = n[record]
        big_beam = h["big"][record]
        data = np.frombuffer(self._buf, np.uint8)
        try:
            beamflag = data[at + beam]
            amplitude = np.zeros(record.size, np.int16)
            take = h["has_amp"][record]
            amplitude[take] = _int16_at(
                data, (at + 7 * nb + 2 * beam)[take], big_beam[take]
            )
            if self.float_amplitude:
                amplitude = amplitude.astype("float64")
            if light:
                cols = {
                    "beamflag": beamflag,
                    "amplitude": amplitude,
                    "ping": record + lo,
                }
                # |delta_x|, |delta_y| <= 2 * 32768 * distance_scale metres.
                reach = 2 * 32768 * np.abs(h["distance_scale"]) / 111111.0
                cos_lat = np.abs(np.cos(np.radians(h["lat"])))
                far = (np.abs(h["lon"]) >= 0.1 + reach / cos_lat) | (
                    np.abs(h["lat"]) >= 0.1 + reach
                )
                if far.all():
                    cols["null_island"] = np.zeros(record.size, bool)
                    return cols
            bath_raw = _int16_at(data, at + nb + 2 * beam, big_beam)
            acrosstrack_raw = _int16_at(data, at + 3 * nb + 2 * beam, big_beam)
            alongtrack_raw = _int16_at(data, at + 5 * nb + 2 * beam, big_beam)
        finally:
            del data

        # Apply Scaling
        bath = ((bath_raw * h["depth_scale"][record]) + h["sensor_depth"][record]) * -1
        xtrack = acrosstrack_raw * h["distance_scale"][record]
        ltrack = alongtrack_raw * h["distance_scale"][record]

        heading = h["heading"]
        heading_rad = np.radians(heading)
        cos_h = np.cos(heading_rad)[record]
        sin_h = np.sin(heading_rad)[record]

        # Calculate physical offsets in meters
        # (MB-System standard: X-Track is Starboard, L-Track is Forward)
        delta_x = (ltrack * sin_h) + (xtrack * cos_h)
        delta_y = (ltrack * cos_h) - (xtrack * sin_h)

        # Convert meters to degrees
        lon, lat = h["lon"], h["lat"]
        x_pos = lon[record] + (delta_x / (111111.0 * np.cos(np.radians(lat)))[record])
        y_pos = lat[record] + (delta_y / 111111.0)

        if light:
            return {
                "beamflag": beamflag,
                "amplitude": amplitude,
                "ping": record + lo,
                "null_island": (np.abs(x_pos) < 0.1) & (np.abs(y_pos) < 0.1),
            }
        return {
            "x": x_pos,
            "y": y_pos,
            "z": bath,
            "beamflag": beamflag,
            "crosstrack_distance": xtrack,
            "heading": heading[record],
            "ping": record + lo,
            "amplitude": amplitude,
        }


def read_fbt_beams(path, chunk_beams=None):
    """Beam columns of an .fbt file, or None when it holds no data records.

    Decodes the whole file at once unless ``chunk_beams`` is given, when the
    columns are decoded in chunks and joined (the same values either way).
    """
    with FbtFile(path) as fbt:
        if fbt.headers is None:
            return None
        parts = list(fbt.chunks(chunk_beams))
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


class MBSReader(BaseGlobatoReader):
    """Providing an mbsystem parser.

    Process MB-System supported multibeam data files.
    Prefers native python struct parsing for .fbt files.
    """

    name = "multibeam-point-reader"
    meta_category = "point-stream"
    meta_dtype = "multibeam (mbs)"
    meta_desc = "Read multibeam data into a point stream"
    meta_extensions = ["fbt"]

    def __init__(
        self,
        path: str,
        region=None,
        mb_fmt=None,
        mb_exclude="A",
        want_mbgrid=False,
        want_binned=False,
        min_year=None,
        auto_weight=True,
        auto_uncertainty=True,
        want_filtered=False,
        want_flagged=False,
        rot_threshold=2.0,
        roll_threshold=5.0,
        pitch_threshold=5.0,
        kinematic_penalty=0.2,
        amp_penalty=0.5,
        fbt_chunk_beams=FBT_CHUNK_BEAMS,
        **kwargs,
    ):
        super().__init__(path, **kwargs)
        self.src_fn = path

        self.region = region
        self.mb_fmt = mb_fmt
        self.mb_exclude = mb_exclude
        self.want_mbgrid = want_mbgrid
        self.want_binned = want_binned
        self.min_year = min_year
        self.auto_weight = auto_weight
        self.auto_uncertainty = auto_uncertainty
        self.want_filtered = want_filtered
        self.want_flagged = want_flagged

        self.rot_threshold = float_or(rot_threshold, 2.0)
        self.roll_threshold = float_or(roll_threshold, 5.0)
        self.pitch_threshold = float_or(pitch_threshold, 5.0)
        self.kinematic_penalty = float_or(kinematic_penalty, 0.2)
        self.amp_penalty = float_or(amp_penalty, 0.5)
        chunk_beams = float_or(fbt_chunk_beams)
        self.fbt_chunk_beams = (
            FBT_CHUNK_BEAMS if chunk_beams is None else int(chunk_beams)
        )

        self.weight = 1
        # if self.src_srs is None:
        #     self.src_srs = 'epsg:4326'

    def _get_mbs_meta(self, src_inf):
        """Extract metadata from mbsystem inf file."""

        meta = {"format": None, "date": None, "perc_good": None}

        if not os.path.exists(src_inf):
            return meta

        try:
            with open(src_inf, errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue

                    if parts[0].strip() == "MBIO":
                        meta["format"] = parts[4]
                    elif parts[0] == "Time:":
                        meta["date"] = parts[3]

                    if ":" in line:
                        p = line.split(":")
                        if p[0].strip() == "Number of Good Beams":
                            meta["perc_good"] = p[1].split()[-1].split("%")[0]
        except Exception:
            pass

        return meta

    def _dynamic_weight_factors(self, df, meta, kinematic_factor, amp_factor):
        import datetime

        current_year = datetime.datetime.now().year
        file_year = int(meta["date"]) if meta.get("date") else current_year - 10

        age_factor = np.clip(
            0.5 + 0.5 * ((file_year - 1980) / (current_year - 1980)),
            0.25,
            1.0,
        )

        quality_factor = 1.0
        if meta.get("perc_good"):
            quality_factor = float(meta["perc_good"]) / 100.0

        theta = np.arctan2(
            df["crosstrack_distance"].abs(),
            df["z"].abs(),
        )
        acoustic_factor = np.clip(np.cos(theta) ** 2, 0.4, 1.0)

        soft_quality = np.power(
            age_factor * quality_factor * acoustic_factor * amp_factor,
            0.25,
        )

        return soft_quality * kinematic_factor * (self.weight or 1.0)

    def read_native_fbt(self):
        """Natively reads MB-System Format 71 (.fbt) binary files.
        Supports modern V4/V5 formats and legacy V1/V2/V3 formats.

        Returns a generator of DataFrames, one per chunk of about
        ``fbt_chunk_beams`` beams, or None to fall back to mblist.
        """

        logger.debug(f"Attempting native Python binary read for {self.src_fn}")

        try:
            fbt = FbtFile(self.src_fn)
        except Exception as e:
            logger.debug(f"Native Python FBT read failed: {e}. Falling back to mblist.")
            return None

        if fbt.headers is None:
            fbt.close()
            return None

        try:
            weighting = self._fbt_weighting(fbt) if self.auto_weight else None
        except Exception as e:
            fbt.close()
            logger.debug(f"Native Python FBT read failed: {e}. Falling back to mblist.")
            return None

        return self._fbt_frames(fbt, weighting)

    def _fbt_kept(self, null_island, beamflag):
        """Beams kept: GPS dropouts (Null Island) and, unless wanted, flagged."""
        keep = ~null_island
        if not self.want_flagged:
            keep &= beamflag == 0
        return keep

    def _fbt_weighting(self, fbt):
        """File-wide inputs to the dynamic weights, from a light first pass.

        The amplitude penalty uses the 5th-95th percentile of the kept beams'
        amplitudes, and the turn penalty each kept ping's heading change since
        the previous kept ping, both over the whole file.
        """
        amps = []
        kept_ping = np.zeros(fbt.n_pings, bool)
        for cols in fbt.chunks(self.fbt_chunk_beams, light=True):
            keep = self._fbt_kept(cols["null_island"], cols["beamflag"])
            amps.append(cols["amplitude"][keep])
            kept_ping[cols["ping"][keep]] = True

        amplitude = pd.Series(np.concatenate(amps)) if amps else pd.Series([])
        amp_range = None
        if len(amplitude) and amplitude.max() > amplitude.min():
            # (5th to 95th percentile) to ignore anomalous spikes
            amp_range = (amplitude.quantile(0.05), amplitude.quantile(0.95))
        del amps, amplitude

        pings = np.flatnonzero(kept_ping)
        ping_headings = pd.Series(fbt.headers["heading"][pings], index=pings)
        heading_diffs = ping_headings.diff().abs()
        heading_diffs = np.minimum(heading_diffs, 360 - heading_diffs)
        rot = np.zeros(fbt.n_pings)
        rot[pings] = heading_diffs.fillna(0).to_numpy()

        src_inf = self.src_fn.replace(".fbt", ".inf")
        return {
            "meta": self._get_mbs_meta(src_inf),
            "amp_range": amp_range,
            "rot": rot,
        }

    def _fbt_frames(self, fbt, weighting):
        with fbt:
            for columns in fbt.chunks(self.fbt_chunk_beams):
                df = pd.DataFrame(columns)
                del columns
                df = df[
                    self._fbt_kept(
                        ((df["x"].abs() < 0.1) & (df["y"].abs() < 0.1)).to_numpy(),
                        df["beamflag"].to_numpy(),
                    )
                ]
                if df.empty:
                    continue
                yield self._fbt_points(df, weighting)

    def _fbt_points(self, df, weighting):
        if self.auto_uncertainty:
            u_depth = df["z"].abs() * 0.01  # 1% of depth
            u_xtrack = (
                df["crosstrack_distance"].abs() * 0.05
                if "crosstrack_distance" in df.columns
                else 0.0
            )
            # u_speed = df["speed"] * 0.51 if "speed" in df.columns else 0.0

            df["u"] = np.sqrt(u_depth**2 + u_xtrack**2)  # + u_speed**2)
        else:
            df["u"] = 0.0

        df["w"] = self.weight if self.weight else 1.0
        if weighting is not None:
            df["rot"] = weighting["rot"][df["ping"].to_numpy()]

            kinematic_factor = np.where(
                df["rot"] > self.rot_threshold, self.kinematic_penalty, 1.0
            )

            if weighting["amp_range"] is not None:
                p5, p95 = weighting["amp_range"]

                # Normalize the amplitude from 0.0 to 1.0
                amp_norm = (df["amplitude"] - p5) / (p95 - p5 + 1e-5)

                # Map the 0.0 -> 1.0 range onto our penalty floor -> 1.0
                amp_factor = np.clip(
                    self.amp_penalty + (amp_norm * (1.0 - self.amp_penalty)),
                    self.amp_penalty,
                    1.0,
                )
            else:
                amp_factor = 1.0

            df["w"] = self._dynamic_weight_factors(
                df, weighting["meta"], kinematic_factor, amp_factor
            )

        else:
            df["w"] = self.weight or 1.0

        df.drop(columns=["heading", "ping", "rot"], inplace=True, errors="ignore")

        return df

    def _yield_raw_chunks(self):
        """Yield data, attempting native reader for .fbt files with a subprocess fallback."""
        if self.src_fn.lower().endswith(".fbt"):
            frames = self.read_native_fbt()
            if frames is not None:
                for df in frames:
                    yield df.to_records(index=False)
                return

        dataset = self.read_mblist_ds()
        if dataset is not None and not dataset.empty:
            yield dataset.to_records(index=False)

    def read_mblist_ds(self):
        """Reads mblist data into a DataFrame, calculates uncertainty/weights,
        and filters noise.
        """

        src_inf = f"{self.src_fn}.inf"
        meta = self._get_mbs_meta(src_inf)

        mb_format = meta["format"]
        if self.src_fn.endswith(".fbt"):
            mb_format = None

        # Base Weight Calculation (Age Decay)
        age_weight = 1.0
        if self.auto_weight:
            if meta["date"]:
                # Decay weight based on age (1980 baseline)
                age_weight = min(
                    0.99, max(0.01, 1 - ((2024 - int(meta["date"])) / (2024 - 1980)))
                )

            if self.weight is not None:
                self.weight *= age_weight

        # Build mblist Command
        if self.region is not None:
            w, e, s, n = self.region
            region_arg = f" -R{w}/{e}/{s}/{n}"
        else:
            region_arg = ""

        fmt_arg = f" -F{mb_format}" if mb_format else ""

        # O-flags: XYZ, Distance(D), Angle(A), Grazing(G), Flag(g),
        # Pitch(P), p(draft), Roll(R), r(heave), Speed(S), Course(C), c(headings), etc.
        # cmd_full = f"mblist -M{self.mb_exclude} -OXYZDAGgFPpRrSCcELH#{region_arg} -I{self.src_fn}{fmt_arg}"
        cmd_full = f"mblist -M{self.mb_exclude} -OXYZDAGgFPpRrSCcELH#a{region_arg} -I{self.src_fn}{fmt_arg}"

        column_names = [
            "x",
            "y",
            "z",
            "crosstrack_distance",
            "crosstrack_slope",
            "flat_bottom_grazing_angle",
            "seafloor_grazing_angle",
            "beamflag",
            "pitch",
            "draft",
            "roll",
            "heave",
            "speed",
            "sonar_alt",
            "sonar_depth",
            "alongtrack_distance",
            "cumulative_alongtrack_distance",
            "heading",
            "beam_number",
            "w",
            "u",
            "amplitude",
        ]

        # Execute mblist and Parse
        try:
            raw_data = [
                [float(x) for x in line.strip().split("\t")]
                for line in yield_cmd(cmd_full, verbose=False)
            ]
        except ValueError:
            logger.error("Parsed invalid data in mblist output.")
            return pd.DataFrame(columns=column_names)

        if not raw_data:
            return pd.DataFrame(columns=column_names)

        df = pd.DataFrame(raw_data)

        rename_map = {
            0: "x",
            1: "y",
            2: "z",
            3: "crosstrack_distance",
            4: "crosstrack_slope",
            5: "flat_bottom_grazing_angle",
            6: "seafloor_grazing_angle",
            7: "beamflag",
            8: "'pitch",
            9: "draft",
            10: "roll",
            11: "heave",
            12: "speed",
            13: "sonar_alt",
            14: "sonar_depth",
            15: "alongtrack_distance",
            16: "cumulative_alongtrack_distance",
            17: "heading",
            18: "beam_number",
            19: "amplitude",
        }
        df.rename(columns=rename_map, inplace=True)
        df = df[rename_map.values()]

        if self.auto_weight:
            kinematic_factor = np.ones(len(df))

            if "roll" in df.columns:
                kinematic_factor = np.where(
                    df["roll"].abs() > self.roll_threshold,
                    self.kinematic_penalty,
                    kinematic_factor,
                )
            if "pitch" in df.columns:
                kinematic_factor = np.where(
                    df["pitch"].abs() > self.pitch_threshold,
                    self.kinematic_penalty,
                    kinematic_factor,
                )

            df["ping_boundary"] = (df["heading"].diff().abs() > 1e-4).cumsum()
            ping_rot = df.groupby("ping_boundary")["heading"].first().diff().abs()
            ping_rot = np.minimum(ping_rot, 360 - ping_rot).fillna(0)
            df["rot"] = df["ping_boundary"].map(ping_rot)

            kinematic_factor = np.where(
                df["rot"] > self.rot_threshold, self.kinematic_penalty, kinematic_factor
            )

            if (
                "amplitude" in df.columns
                and df["amplitude"].max() > df["amplitude"].min()
            ):
                p5 = df["amplitude"].quantile(0.05)
                p95 = df["amplitude"].quantile(0.95)
                amp_norm = (df["amplitude"] - p5) / (p95 - p5 + 1e-5)
                amp_factor = np.clip(
                    self.amp_penalty + (amp_norm * (1.0 - self.amp_penalty)),
                    self.amp_penalty,
                    1.0,
                )
            else:
                amp_factor = 1.0

            df["w"] = self._dynamic_weight_factors(
                df, meta, kinematic_factor, amp_factor
            )

        else:
            df["w"] = self.weight or 1.0

        if self.want_filtered:
            df = self._filter_mbs_data(df)

        return df

    def _filter_mbs_data(self, df):
        """Internal filter to clean noise based on aux columns."""

        initial_count = len(df)

        if "beamflag" in df.columns:
            df = df[df["beamflag"] == 0]
        if "speed" in df.columns:
            df = df[df["speed"] > 2.0]
        if "roll" in df.columns:
            df = df[df["roll"].abs() < 10.0]
        if "seafloor_grazing_angle" in df.columns:
            df = df[df["seafloor_grazing_angle"].abs() > 20.0]
        if "crosstrack_slope" in df.columns:
            df = df[df["crosstrack_slope"].abs() < 50.0]

        removed_count = initial_count - len(df)
        if (
            hasattr(self, "verbose")
            and getattr(self, "verbose", False)
            and initial_count > 0
        ):
            perc_removed = (removed_count / initial_count) * 100
            logger.info(
                f"Removed {removed_count} of {initial_count} points "
                f"({perc_removed:.2f}%) based on quality metrics."
            )

        return df

    def yield_points(self):
        dataset = self.read_mblist_ds()
        yield dataset
