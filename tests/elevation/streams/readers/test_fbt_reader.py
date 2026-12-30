"""The vectorized .fbt reader returns exactly what the record-by-record one did."""

import logging
import os
import struct

import numpy as np
import pytest

from globato.elevation.streams.readers.multibeam import (
    FBT_COMMENT1,
    FBT_COMMENT2,
    FBT_V1,
    FBT_V2,
    FBT_V3,
    FBT_V4,
    FBT_V5,
    FBT_HEADERS,
    MBSReader,
    read_fbt_beams,
)

logger = logging.getLogger(__name__)


def reference_beams(path):
    """The record-by-record reader this module replaced (globato 6e33d3e)."""
    all_x, all_y, all_z, all_flags, all_xtrack = [], [], [], [], []
    all_heading, all_ping, all_amp = [], [], []
    ping_counter = 0

    # MB-System format ID constants
    ID_V1, ID_V2, ID_V3 = 25700, 28270, 17476
    ID_V4, ID_V5 = 22068, 22069
    ID_COMMENT1, ID_COMMENT2 = 8995, 25443

    try:
        with open(path, "rb") as f:
            while True:
                flag_bytes = f.read(2)
                if not flag_bytes or len(flag_bytes) < 2:
                    break  # EOF

                le_flag = struct.unpack("<H", flag_bytes)[0]
                be_flag = struct.unpack(">H", flag_bytes)[0]

                # Check Asymmetric Modern Flags
                if le_flag in [ID_V4, ID_V5]:
                    endian = "<"
                    flag = le_flag
                elif be_flag in [ID_V4, ID_V5]:
                    endian = ">"
                    flag = be_flag

                # Check Symmetric Legacy Flags
                elif le_flag in [ID_V1, ID_V2, ID_V3, ID_COMMENT1, ID_COMMENT2]:
                    flag = le_flag
                    endian = "<"  # Default for comments

                    # Peek at the year to determine the true endianness of the data!
                    if flag in [ID_V1, ID_V2, ID_V3]:
                        year_bytes = f.read(2)
                        f.seek(-2, os.SEEK_CUR)  # Rewind the peek

                        # If Little Endian yields a sane year (0-2050), it's Little Endian.
                        # (Note: Old files often stored 2-digit years like '98')
                        y_le = struct.unpack("<h", year_bytes)[0]
                        if 0 <= y_le <= 2050:
                            endian = "<"
                        else:
                            endian = ">"
                else:
                    # logger.debug("Unknown FBT flag. Falling back to mblist.")
                    # return None
                    continue

                # Process Comments
                if flag == ID_COMMENT2:
                    f.read(128)
                    continue
                elif flag == ID_COMMENT1:
                    f.read(36 + 128)
                    continue

                # Read Data Headers
                if flag == ID_V5:
                    h_size = 96
                    h_bytes = f.read(h_size)
                    if len(h_bytes) < h_size:
                        break
                    h = struct.unpack(endian + "dddddfffffffiiiiffbBBB", h_bytes)
                    lon, lat, sensor_depth = h[1], h[2], h[3]
                    heading = h[5]
                    beams_bath, beams_amp, pixels_ss = h[12], h[13], h[14]
                    depth_scale, distance_scale = h[16], h[17]

                elif flag == ID_V4:
                    h_size = 88
                    h_bytes = f.read(h_size)
                    if len(h_bytes) < h_size:
                        break
                    h = struct.unpack(endian + "dddddfffffffhhhhffbBBB", h_bytes)
                    lon, lat, sensor_depth = h[1], h[2], h[3]
                    heading = h[5]
                    beams_bath, beams_amp, pixels_ss = h[12], h[13], h[14]
                    depth_scale, distance_scale = h[16], h[17]

                elif flag == ID_V3:
                    h_size = 46
                    h_bytes = f.read(h_size)
                    if len(h_bytes) < h_size:
                        break
                    h = struct.unpack(endian + "hhhhhHHHHHHhhhhhiihhh", h_bytes)
                    lon = (h[5] / 60.0) + (h[6] / 600000.0)
                    lat = (h[7] / 60.0) + (h[8] / 600000.0) - 90.0
                    heading = h[9] * 360.0 / 65536.0
                    beams_bath, beams_amp, pixels_ss = h[11], h[12], h[13]
                    depth_scale, distance_scale, sensor_depth = (
                        h[14] / 1000.0,
                        h[15] / 1000.0,
                        h[16] / 1000.0,
                    )

                elif flag == ID_V2:
                    h_size = 42
                    h_bytes = f.read(h_size)
                    if len(h_bytes) < h_size:
                        break
                    h = struct.unpack(endian + "hhhhhHHHHHHhhhhhhhhhh", h_bytes)
                    lon = (h[5] / 60.0) + (h[6] / 600000.0)
                    lat = (h[7] / 60.0) + (h[8] / 600000.0) - 90.0
                    heading = h[9] * 360.0 / 65536.0
                    beams_bath, beams_amp, pixels_ss = h[11], h[12], h[13]
                    depth_scale, distance_scale, sensor_depth = (
                        h[14] / 1000.0,
                        h[15] / 1000.0,
                        0.0,
                    )

                elif flag == ID_V1:
                    h_size = 36
                    h_bytes = f.read(h_size)
                    if len(h_bytes) < h_size:
                        break
                    h = struct.unpack(endian + "hhhhhHHHHHHhhhhhhh", h_bytes)
                    lon = (h[5] / 60.0) + (h[6] / 600000.0)
                    lat = (h[7] / 60.0) + (h[8] / 600000.0) - 90.0
                    heading = h[9] * 360.0 / 65536.0
                    beams_bath, beams_amp, pixels_ss = h[11], h[12], h[13]
                    depth_scale, distance_scale, sensor_depth = (
                        h[14] / 1000.0,
                        h[15] / 1000.0,
                        0.0,
                    )

                if (
                    beams_bath < 0
                    or beams_amp < 0
                    or pixels_ss < 0
                    or beams_bath > 10000
                ):
                    logger.warning(
                        "Corrupt array lengths parsed. Falling back to mblist."
                    )
                    continue
                    # return None

                if lon > 180:
                    lon -= 360

                # Read Data Arrays
                b_flags = f.read(beams_bath)
                if len(b_flags) < beams_bath:
                    break
                beamflags = np.frombuffer(b_flags, dtype=np.uint8)

                b_bath = f.read(beams_bath * 2)
                if len(b_bath) < beams_bath * 2:
                    break
                bath_raw = np.frombuffer(b_bath, dtype=f"{endian}i2")

                b_xtrack = f.read(beams_bath * 2)
                if len(b_xtrack) < beams_bath * 2:
                    break
                acrosstrack_raw = np.frombuffer(b_xtrack, dtype=f"{endian}i2")

                b_ltrack = f.read(beams_bath * 2)
                if len(b_ltrack) < beams_bath * 2:
                    break
                alongtrack_raw = np.frombuffer(b_ltrack, dtype=f"{endian}i2")

                if beams_amp > 0:
                    b_amp = f.read(beams_amp * 2)
                    if len(b_amp) < beams_amp * 2:
                        break
                    amp_raw = np.frombuffer(b_amp, dtype=f"{endian}i2")
                else:
                    amp_raw = np.zeros(beams_bath)

                if pixels_ss > 0:
                    f.read(pixels_ss * 2 * 3)

                # if beams_amp > 0:
                #     f.read(beams_amp * 2)
                # if pixels_ss > 0:
                #     f.read(pixels_ss * 2 * 3)

                # Apply Scaling
                bath = ((bath_raw * depth_scale) + sensor_depth) * -1
                xtrack = acrosstrack_raw * distance_scale
                ltrack = alongtrack_raw * distance_scale

                heading_rad = np.radians(heading)
                cos_h = np.cos(heading_rad)
                sin_h = np.sin(heading_rad)

                # Calculate physical offsets in meters
                # (MB-System standard: X-Track is Starboard, L-Track is Forward)
                delta_x = (ltrack * sin_h) + (xtrack * cos_h)
                delta_y = (ltrack * cos_h) - (xtrack * sin_h)

                # Convert meters to degrees
                x_pos = lon + (delta_x / (111111.0 * np.cos(np.radians(lat))))
                y_pos = lat + (delta_y / 111111.0)

                all_x.append(x_pos)
                all_y.append(y_pos)
                all_z.append(bath)
                all_flags.append(beamflags)
                all_xtrack.append(xtrack)

                all_heading.append(np.full(beams_bath, heading))
                all_ping.append(np.full(beams_bath, ping_counter))

                if len(amp_raw) == beams_bath:
                    all_amp.append(amp_raw)
                else:
                    all_amp.append(np.zeros(beams_bath))

                ping_counter += 1

    except Exception:
        return None

    if not all_x:
        return None

    return {
        "x": np.concatenate(all_x),
        "y": np.concatenate(all_y),
        "z": np.concatenate(all_z),
        "beamflag": np.concatenate(all_flags),
        "crosstrack_distance": np.concatenate(all_xtrack),
        "heading": np.concatenate(all_heading),
        "ping": np.concatenate(all_ping),
        "amplitude": np.concatenate(all_amp),
    }


def _record(flag, endian, rng, beams, amps=None, pixels=0, year=2017):
    """One data record: flag, header, flags, bath, across, along, amp, sidescan."""
    amps = beams if amps is None else amps
    size, fmt = FBT_HEADERS[flag]
    if flag in (FBT_V4, FBT_V5):
        h = [
            1.5e9,
            rng.uniform(-121, 181),  # lon > 180 is wrapped
            rng.uniform(30, 40),
            rng.uniform(0, 10),
            0.0,
            rng.uniform(0, 360),
            *rng.uniform(-1, 1, 6),
            beams,
            amps,
            pixels,
            0,
            0.01,
            0.05,
            0,
            0,
            0,
            0,
        ]
    else:
        h = [year, 1, 2, 3, 4]
        h += [int(rng.integers(0, 21600)), int(rng.integers(0, 60000))]
        h += [int(rng.integers(5000, 7000)), int(rng.integers(0, 60000))]
        h += [int(rng.integers(0, 65535)), 0, beams, amps, pixels, 10, 50]
        h += [700] if flag == FBT_V3 else [0]
        h += [0] * (len(fmt) - len(h))
    head = struct.pack(endian + fmt, *h)
    assert len(head) == size
    body = rng.integers(0, 256, beams, dtype=np.uint8).tobytes()
    for _ in range(3):
        body += rng.integers(-30000, 30000, beams).astype(endian + "i2").tobytes()
    if amps > 0:
        body += rng.integers(-500, 500, amps).astype(endian + "i2").tobytes()
    body += bytes(6 * pixels)
    return struct.pack(endian + "H", flag) + head + body


def _write(path, parts):
    path.write_bytes(b"".join(parts))
    return str(path)


def _same(path):
    want = reference_beams(path)
    try:
        got = read_fbt_beams(path)
    except Exception:  # read_native_fbt returns None, as the old reader did
        got = None
    if want is None:
        assert got is None
        return
    assert got is not None
    assert list(got) == list(want)
    for key in want:
        assert got[key].dtype == want[key].dtype, key
        np.testing.assert_array_equal(got[key], want[key], strict=True)
    # Decoding in small chunks of whole pings gives the same columns (floats
    # to the last bit, as NumPy's vectorized math may round them differently).
    chunked = read_fbt_beams(path, chunk_beams=7)
    assert list(chunked) == list(want)
    for key in want:
        assert chunked[key].dtype == want[key].dtype, key
        if want[key].dtype.kind == "f":
            np.testing.assert_allclose(chunked[key], want[key], rtol=1e-15, atol=0)
        else:
            np.testing.assert_array_equal(chunked[key], want[key], strict=True)


@pytest.mark.parametrize("flag", [FBT_V1, FBT_V2, FBT_V3, FBT_V4, FBT_V5])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_each_record_version_and_byte_order(tmp_path, flag, endian):
    rng = np.random.default_rng(flag)
    parts = [_record(flag, endian, rng, int(b)) for b in rng.integers(1, 300, 40)]
    _same(_write(tmp_path / "f.fbt", parts))


def test_mixed_records_comments_junk_and_odd_offsets(tmp_path):
    rng = np.random.default_rng(3)
    parts = []
    for i in range(120):
        flag = [FBT_V5, FBT_V4, FBT_V3, FBT_V2, FBT_V1][i % 5]
        parts.append(_record(flag, "<>"[i % 3 == 0], rng, int(rng.integers(0, 50))))
        if i % 7 == 0:
            parts.append(struct.pack("<H", FBT_COMMENT2) + bytes(128))
        if i % 11 == 0:
            parts.append(struct.pack("<H", FBT_COMMENT1) + bytes(164))
        if i % 13 == 0:
            parts.append(b"\x01\x00")  # unknown flag: skipped two bytes at a time
    _same(_write(tmp_path / "f.fbt", parts))


def test_amplitude_mismatch_zero_beams_and_sidescan(tmp_path):
    rng = np.random.default_rng(5)
    parts = [
        _record(FBT_V5, "<", rng, 20),
        _record(FBT_V5, "<", rng, 20, amps=7),  # amplitudes dropped: float zeros
        _record(FBT_V5, "<", rng, 0, amps=3),
        _record(FBT_V5, "<", rng, 12, amps=0, pixels=9),
        _record(FBT_V4, ">", rng, 30, pixels=4),
    ]
    _same(_write(tmp_path / "f.fbt", parts))
    # Amplitudes on every record keep their int16 values.
    _same(_write(tmp_path / "g.fbt", parts[:1] + parts[4:]))


def test_corrupt_lengths_are_skipped(tmp_path, caplog):
    rng = np.random.default_rng(7)
    bad = _record(FBT_V5, "<", rng, 5)
    head = bytearray(bad[:98])
    struct.pack_into("<i", head, 2 + 64, -3)  # beams_bath < 0
    parts = [_record(FBT_V5, "<", rng, 8), bytes(head), _record(FBT_V5, "<", rng, 9)]
    _same(_write(tmp_path / "f.fbt", parts))


@pytest.mark.parametrize("cut", [1, 2, 50, 97, 98, 120, 400])
def test_truncated_files(tmp_path, cut):
    rng = np.random.default_rng(cut)
    parts = [_record(FBT_V5, "<", rng, 40) for _ in range(3)]
    data = b"".join(parts)
    _same(_write(tmp_path / "f.fbt", [data[: len(data) - cut]]))
    legacy = b"".join(_record(FBT_V2, "<", rng, 10) for _ in range(2))
    _same(_write(tmp_path / "g.fbt", [legacy + struct.pack("<H", FBT_V2)]))


def test_empty_and_comment_only_files(tmp_path):
    _same(_write(tmp_path / "e.fbt", []))
    _same(_write(tmp_path / "c.fbt", [struct.pack("<H", FBT_COMMENT2) + bytes(128)]))


@pytest.mark.skipif(
    not os.environ.get("GLOBATO_FBT_SAMPLES"),
    reason="set GLOBATO_FBT_SAMPLES to a folder of real .fbt files",
)
def test_real_files():
    folder = os.environ["GLOBATO_FBT_SAMPLES"]
    paths = sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(folder)
        for f in files
        if f.endswith(".fbt")
    )
    assert paths
    for path in paths:
        _same(path)


@pytest.mark.parametrize("auto_weight", [True, False])
@pytest.mark.parametrize("want_flagged", [True, False])
def test_reader_chunks_match_one_pass(tmp_path, auto_weight, want_flagged):
    """Weights use file-wide amplitude percentiles and heading changes, so
    reading in chunks gives the same points as reading the file at once."""
    rng = np.random.default_rng(11)
    parts = [_record(FBT_V5, "<", rng, int(b)) for b in rng.integers(1, 60, 80)]
    path = _write(tmp_path / "f.fbt", parts)

    def read(chunk):
        reader = MBSReader(
            path,
            auto_weight=auto_weight,
            want_flagged=want_flagged,
            fbt_chunk_beams=chunk,
        )
        chunks = list(reader._yield_raw_chunks())
        return len(chunks), np.concatenate(chunks)

    n_whole, whole = read(10**9)
    n_parts, parts = read(50)
    assert n_whole == 1 and n_parts > 1
    assert parts.dtype == whole.dtype
    for name in whole.dtype.names:
        if whole[name].dtype.kind == "f":
            np.testing.assert_allclose(parts[name], whole[name], rtol=1e-15, atol=0)
        else:
            np.testing.assert_array_equal(parts[name], whole[name])
