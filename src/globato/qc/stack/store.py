"""Decoded source measurements, read once per filter run.

Every removal pass, the working stacks, restoration and the survey checks read
the same QC-grid side-stacks: 7-band float64, LZW, pixel-interleaved GeoTIFFs,
so each read decodes all seven bands. The store decodes each source once, keeps
only its cells with data (any band non-zero), and is read back by
``SourcePool.source`` and the working-stack rebuild. Values are the stored
float64 bands, so results are the same as reading the GeoTIFF.

A source that is not a 7-band float64 grid without nodata is not stored; its
reads keep the GeoTIFF path.
"""

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

BLOCK = 256
OBSERVATION = np.dtype([("y", "<i4"), ("x", "<i4"), ("bands", "<f8", (7,))])
LOADED = 4096  # memory-mapped sources kept open per process


def path_for(folder, source_id):
    return Path(folder) / (hashlib.sha256(source_id.encode()).hexdigest()[:24] + ".npy")


def index_for(path):
    """Start of each block's observations (block ids row-major, plus the end)."""
    return Path(path).with_suffix(".index.npy")


def _blocks_across(record):
    return (record["grid"]["shape"][1] + BLOCK - 1) // BLOCK


def write_source(record, folder):
    """Decode one source and write its observations; returns the path or None.

    Coordinates are the source's own (row, column), so readers on any target
    grid can use them. Observations are written block by block (256 x 256
    source cells, row-major), with an index of where each block starts. The
    index is written last, so a source without one is incomplete.
    """
    out = path_for(folder, record["source_id"])
    h, w = record["grid"]["shape"]
    parts = []
    counts = []
    with rasterio.open(record["path"]) as ds:
        if (
            ds.nodata is not None
            or ds.count != 7
            or set(ds.dtypes) != {"float64"}
            or ds.shape != (h, w)
        ):
            return None
        for y0 in range(0, h, BLOCK):
            for x0 in range(0, w, BLOCK):
                y1, x1 = min(y0 + BLOCK, h), min(x0 + BLOCK, w)
                b = ds.read(window=Window(x0, y0, x1 - x0, y1 - y0))
                rows, cols = np.nonzero((b != 0).any(axis=0))
                counts.append(rows.size)
                if not rows.size:
                    continue
                part = np.empty(rows.size, OBSERVATION)
                part["y"] = rows + y0
                part["x"] = cols + x0
                part["bands"] = b[:, rows, cols].T
                parts.append(part)
    data = np.concatenate(parts) if parts else np.empty(0, OBSERVATION)
    starts = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    for path, array in ((out, data), (index_for(out), starts)):
        temporary = path.with_name(path.name + ".partial.npy")
        np.save(temporary, array)
        temporary.replace(path)
    return str(out)


def _write_job(job):
    return write_source(*job)


def build(records, folder, workers=1):
    """Decode every source into ``folder`` (sources in parallel)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(r, str(folder)) for r in records]
    workers = min(int(workers or 1), len(jobs))
    if workers <= 1:
        return [_write_job(job) for job in jobs]
    from .parallel import process_pool

    with process_pool(workers) as executor:
        return list(executor.map(_write_job, jobs, chunksize=4))


class SourceStore:
    """Read side: one source's observations inside a window of that source."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._loaded = OrderedDict()

    def _load(self, record):
        sid = record["source_id"]
        hit = self._loaded.get(sid)
        if hit is not None:
            self._loaded.move_to_end(sid)
            return hit
        p = path_for(self.folder, sid)
        if not index_for(p).exists():
            hit = False
        else:
            hit = (np.load(p, mmap_mode="r"), np.load(index_for(p)))
        self._loaded[sid] = hit
        while len(self._loaded) > LOADED:
            self._loaded.popitem(last=False)
        return hit

    def window(self, record, y0, y1, x0, x1):
        """(rows, cols, bands) of observations in source rows y0:y1, columns
        x0:x1, relative to (y0, x0). ``bands`` is (n, 7) float64; every cell not
        listed has all seven bands 0. None when the source is not stored.
        """
        hit = self._load(record)
        if hit is False:
            return None
        data, starts = hit
        across = _blocks_across(record)
        pieces = []
        for by in range(y0 // BLOCK, (y1 - 1) // BLOCK + 1):
            lo = starts[by * across + x0 // BLOCK]
            hi = starts[by * across + (x1 - 1) // BLOCK + 1]
            if hi > lo:
                pieces.append(data[lo:hi])
        if not pieces:
            return (
                np.empty(0, np.intp),
                np.empty(0, np.intp),
                np.empty((0, 7), "float64"),
            )
        obs = np.concatenate(pieces)
        y, x = obs["y"], obs["x"]
        obs = obs[(y >= y0) & (y < y1) & (x >= x0) & (x < x1)]
        return (
            (obs["y"] - y0).astype(np.intp),
            (obs["x"] - x0).astype(np.intp),
            obs["bands"],
        )

    def bands(self, record, window):
        """Seven-band float64 array for a rasterio ``Window`` of the source,
        equal to ``ds.read(window=window)``; None when not stored."""
        y0, x0 = int(window.row_off), int(window.col_off)
        h, w = int(window.height), int(window.width)
        found = self.window(record, y0, y0 + h, x0, x0 + w)
        if found is None:
            return None
        rows, cols, values = found
        out = np.zeros((7, h, w), "float64")
        out[:, rows, cols] = values.T
        return out
