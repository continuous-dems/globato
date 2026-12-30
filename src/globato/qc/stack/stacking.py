"""Exact block rebuilds from original FusionState; no subtraction or interpolation.

Keep the native source order and native reduction policy. Only changed mask blocks
need original sources again. Other blocks are copied from the preceding state.
"""

import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
import shutil
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window

from globato.elevation.fusion import (
    FusionState,
    FusionStore,
    finalize,
)
from globato.elevation.fusion.reduction import FusionReduction

from .grid import grid_offset
from .sources import SourcePool


logger = logging.getLogger(__name__)


class WorkingState:
    """Private, reconstructable FusionState used by Stack QC.

    A previous state can seed a new working raster. This is block
    reconstruction, not resumable point accumulation.

    Completion is managed by WorkingSurface's QC receipt.
    """

    def __init__(
        self,
        grid,
        state,
        output,
        *,
        strategy="mean",
        weight_threshold="1",
        previous_state=None,
        sparse_state=True,
        compress_state=False,
    ):
        self.grid = grid
        self.state_fn = str(state)
        self.output_fn = str(output)
        self.sparse_state = sparse_state
        self.seeded = previous_state is not None

        self.reduction = FusionReduction(
            strategy=strategy,
            weight_threshold=weight_threshold,
        )

        state = Path(state)

        if state.exists():
            raise FileExistsError(state)

        if self.seeded:
            # Validate the source before creating a writable copy.
            with FusionStore.open(previous_state, grid=grid):
                pass

            shutil.copyfile(previous_state, state)

            self.store = FusionStore.open(
                state,
                mode="r+",
                grid=grid,
            )
        else:
            self.store = FusionStore.create(
                state,
                grid,
                sparse=sparse_state,
                compress="lzw" if compress_state else None,
            )

    @property
    def dataset(self):
        return self.store.dataset

    def reduce_state(self, current, incoming):
        return self.reduction.reduce(current, incoming)

    def write(self, data, window):
        self.store.write(FusionState(data), window)

    def finalize(self, statistics=False):
        self.close()

        return str(
            finalize(
                self.state_fn,
                self.output_fn,
                statistics=statistics,
            )
        )

    def close(self):
        if not self.store.dataset.closed:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def written_blocks(path):
    """Stored blocks of a tiled GeoTIFF as (block height, width, {(row, col)}).

    A sparse GeoTIFF block that was never written reads as zeros, so a source
    window covering only unwritten blocks holds no measurements. None when the
    file cannot be opened or is not a GeoTIFF.
    """
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError:
        return None
    with src:
        if src.driver != "GTiff":
            return None
        by, bx = src.block_shapes[0]
        ny = (src.height + by - 1) // by
        nx = (src.width + bx - 1) // bx
        stored = {
            (y, x)
            for y in range(ny)
            for x in range(nx)
            if src.get_tag_item(f"BLOCK_OFFSET_{x}_{y}", "TIFF", bidx=1)
        }
    return by, bx, stored


def _holds_data(info, window):
    """False only when every block under ``window`` was never written."""
    if info is None:
        return True
    by, bx, stored = info
    rows = range(
        int(window.row_off) // by, (int(window.row_off + window.height) - 1) // by + 1
    )
    cols = range(
        int(window.col_off) // bx, (int(window.col_off + window.width) - 1) // bx + 1
    )
    return any((y, x) in stored for y in rows for x in cols)


def _recorded_grid(record):
    """The source grid recorded in its inventory entry, if complete.

    Callers check the source file's fingerprint first, so it still matches.
    """
    g = record.get("grid", {})
    if not {"crs", "affine", "shape"} <= set(g):
        return None
    return SimpleNamespace(
        crs=CRS.from_string(g["crs"]),
        transform=Affine(*g["affine"]),
        height=int(g["shape"][0]),
        width=int(g["shape"][1]),
    )


def overlap(record, window):
    dy, dx = record["offset"]
    h, w = record["grid"]["shape"]
    y0, x0 = max(dy, window.row_off), max(dx, window.col_off)
    y1 = min(dy + h, window.row_off + window.height)
    x1 = min(dx + w, window.col_off + window.width)
    if y1 <= y0 or x1 <= x0:
        return None
    source = Window(x0 - dx, y0 - dy, x1 - x0, y1 - y0)
    target = (
        slice(int(y0 - window.row_off), int(y1 - window.row_off)),
        slice(int(x0 - window.col_off), int(x1 - window.col_off)),
    )
    return source, target


def flags(pool, manifest, record, window):
    if manifest is None or record.get("role") == "reference":
        return np.zeros((int(window.height), int(window.width)), dtype="uint8")
    data = pool.ds(manifest["masks"][record["source_id"]]["mask"]).read(
        1, window=window
    )
    if np.any((data != 0) & (data != 1)):
        raise ValueError("Invalid source rejection flags")
    return data


def _block_state(
    pool,
    old,
    records,
    memberships,
    changed_sources,
    manifest,
    old_masks,
    accumulator,
    block,
    window,
    written=None,
    keep_clean=True,
):
    """Rebuilt seven-band state for one global block (pure; no writes).

    An unchanged block returns its previous state, or None when
    ``keep_clean`` is false (the target already holds it).
    """
    key = f"{block[0]},{block[1]}"
    active = [
        r
        for r in records
        if (memberships is None or key in memberships[r["source_id"]])
        and overlap(r, window)
    ]
    dirty = old is None
    for r in active:
        if r["source_id"] in changed_sources:
            source, _ = overlap(r, window)
            if not np.array_equal(
                flags(pool, manifest, r, source),
                flags(pool, old_masks, r, source),
            ):
                dirty = True
                break
    occupied, reads = [], 0
    if not dirty:
        before = old.read(window=window) if keep_clean else None
        return before, False, False, occupied, reads
    before = old.read(window=window) if old is not None else None
    data = np.zeros((7, int(window.height), int(window.width)), dtype="float64")
    for r in active:
        source, target = overlap(r, window)
        if memberships is None and not _holds_data(
            (written or {}).get(r["source_id"]), source
        ):
            continue  # Never-written blocks read as zeros; don't even open it.
        incoming = pool.store.bands(r, source) if pool.store is not None else None
        if incoming is None:
            src = pool.ds(r["path"])
            if memberships is None and not np.any(src.read(2, window=source) > 0):
                continue
            incoming = src.read(window=source)
        elif memberships is None and not np.any(incoming[1] > 0):
            continue
        if memberships is None:
            occupied.append(r["source_id"])
        reads += 1
        incoming[:, flags(pool, manifest, r, source) == 1] = 0.0
        accumulator.reduce_state(data[(slice(None), *target)], incoming)
    changed = before is None or not np.array_equal(data, before, equal_nan=True)
    return data, True, changed, occupied, reads


def _bounded_map(executor, fn, items, ahead):
    """executor.map in order, with at most ``ahead`` results pending."""
    pending = deque()
    for item in items:
        pending.append(executor.submit(fn, item))
        if len(pending) >= ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def rebuild(
    accumulator,
    records,
    manifest,
    previous=None,
    workers=1,
    store=None,
    incremental=False,
    offsets=None,
):
    """Write each global block once; return unchanged status and sparse source index.

    With ``workers`` > 1, blocks are read and reduced in threads (each with its
    own dataset handles) and written here in block order; the result does not
    depend on the worker count. ``store`` is a decoded source folder
    (store.py); stored sources are read from it instead of their GeoTIFFs.

    With ``incremental``, the accumulator's state already holds ``previous``
    (a copy of its state), so only rebuilt blocks are written. ``offsets`` is
    a dict kept across rebuilds on the same grid: each source's offset is
    computed once per source file (path and fingerprint) instead of opening
    every source on every rebuild.
    """
    started = time.monotonic()
    if store is not None:
        # Threads help only while GeoTIFF decoding (which releases the GIL)
        # dominates; reading the store, the per-block numpy work contends for
        # the GIL and four threads are slower than one.
        workers = 1
    dst = accumulator.dataset
    # sparse = getattr(accumulator, "sparse_state", False) and not accumulator.resume
    sparse = getattr(accumulator, "sparse_state", False) and not incremental
    inventory = dict(
        grid=dict(shape=[dst.height, dst.width]), sources=records, store=store
    )
    pool = SourcePool(inventory)
    occupied = {r["source_id"]: [] for r in records}
    index = previous["source_blocks"] if previous else None
    memberships = {sid: set(blocks) for sid, blocks in index.items()} if index else None
    old_masks = previous["masks"] if previous else None
    changed_sources = {
        r["source_id"]
        for r in records
        if previous
        and (manifest or {})
        .get("masks", {})
        .get(r["source_id"], {})
        .get("mask_bits_sha256")
        != (old_masks or {})
        .get("masks", {})
        .get(r["source_id"], {})
        .get("mask_bits_sha256")
    }
    rebuilt, changed, source_reads = 0, 0, 0
    local = threading.local()
    opened = []
    lock = threading.Lock()

    def thread_handles():
        if not hasattr(local, "pool"):
            local.pool = SourcePool(inventory)
            local.old = rasterio.open(previous["state"]) if previous else None
            with lock:
                opened.append((local.pool, local.old))
        return local.pool, local.old

    def compute(item):
        block, window = item
        p, o = thread_handles()
        return _block_state(
            p,
            o,
            records,
            memberships,
            changed_sources,
            manifest,
            old_masks,
            accumulator,
            block,
            window,
            written,
            not incremental,
        )

    executor = None
    try:
        with ExitStack() as cleanup:
            old = (
                cleanup.enter_context(rasterio.open(previous["state"]))
                if previous
                else None
            )
            grid_key = (str(dst.crs), tuple(dst.transform)[:6], dst.shape)
            for r in records:
                fp = r.get("fingerprint")
                key = (
                    (r["path"], tuple(sorted(fp.items())), grid_key)
                    if offsets is not None and fp
                    else None
                )
                if key is not None and key in offsets:
                    r["offset"] = list(offsets[key])
                else:
                    r["offset"] = list(grid_offset(pool.ds(r["path"]), dst))
                    if key is not None:
                        offsets[key] = tuple(r["offset"])
                if manifest and r.get("role") != "reference":
                    src = _recorded_grid(r) or pool.ds(r["path"])
                    mask = pool.ds(manifest["masks"][r["source_id"]]["mask"])
                    if grid_offset(mask, src) != (0, 0) or (
                        mask.height,
                        mask.width,
                    ) != (src.height, src.width):
                        raise ValueError(
                            "QC mask does not match the original seven-band grid"
                        )
            windows = list(dst.block_windows(1))
            # Only the first build scans sources for data; later builds use the
            # block index it returns.
            written = (
                {r["source_id"]: written_blocks(r["path"]) for r in records}
                if memberships is None
                else {}
            )
            if workers > 1 and len(windows) > 1:
                executor = ThreadPoolExecutor(max_workers=workers)
                results = _bounded_map(executor, compute, windows, 4 * workers)
            else:
                results = (
                    _block_state(
                        pool,
                        old,
                        records,
                        memberships,
                        changed_sources,
                        manifest,
                        old_masks,
                        accumulator,
                        block,
                        window,
                        written,
                        not incremental,
                    )
                    for block, window in windows
                )
            last_report = time.monotonic()
            for number, ((block, window), state) in enumerate(zip(windows, results), 1):
                data, dirty, block_changed, block_occupied, reads = state
                key = f"{block[0]},{block[1]}"
                if dirty:
                    rebuilt += 1
                    changed += int(block_changed)
                    source_reads += reads
                    for sid in block_occupied:
                        occupied[sid].append(key)
                # An incremental target already holds unchanged blocks, and a
                # sparse state reads unwritten blocks as zero; skip those writes.
                if data is not None and not (sparse and not np.any(data)):
                    if isinstance(accumulator, WorkingState):
                        accumulator.write(data, window)
                    else:
                        dst.write(data, window=window)
                        # dst.write(data, window=window)
                        # accumulator.write(data, window)
                if time.monotonic() - last_report >= 10 or number == len(windows):
                    logger.info(
                        "QC stack blocks: %d/%d; rebuilt=%d; changed=%d; source reads=%d",
                        number,
                        len(windows),
                        rebuilt,
                        changed,
                        source_reads,
                    )
                    last_report = time.monotonic()
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)
        for p, o in opened:
            p.close()
            if o is not None:
                o.close()
        pool.close()
    stats = dict(
        total_blocks=len(windows),
        rebuilt_blocks=rebuilt,
        changed_blocks=changed,
        source_block_reads=source_reads,
        stacking_seconds=time.monotonic() - started,
    )
    logger.info("QC stack complete: %s", stats)
    return dict(source_blocks=index if index is not None else occupied, timings=stats)
