"""Source-mask loop, independent of Fetchez and native interpolation owners.

The caller supplies ``build(manifest_path, output_dir) -> DEM path``. Only
aggressively filtered parents feed another pass; restoration runs once at end.
"""

from pathlib import Path
import shutil
import time
import numpy as np
import rasterio
from . import source_windows as removal, recovery, survey_coverage
from . import store as source_store
from .io import read, write, sha, digest, fingerprint, grid, log
from .sources import SourcePool, zero


def changes(before, after):
    if Path(before).resolve() == Path(after).resolve():
        return dict(maximum_absolute_change_m=0.0, coverage_changed_cells=0)
    largest = 0.0
    coverage = 0
    with rasterio.open(before) as a, rasterio.open(after) as b:
        if grid(a) != grid(b):
            raise ValueError("QC interpolation changed the native grid")
        for _, w in a.block_windows(1):
            x = a.read(1, window=w, masked=True).astype("float64").filled(np.nan)
            y = b.read(1, window=w, masked=True).astype("float64").filled(np.nan)
            good = np.isfinite(x) & np.isfinite(y)
            coverage += int(np.count_nonzero(np.isfinite(x) != np.isfinite(y)))
            if good.any():
                largest = max(largest, float(np.max(abs(x[good] - y[good]))))
    return dict(maximum_absolute_change_m=largest, coverage_changed_cells=coverage)


def process(inventory, settings, cache, build, workers=1, keep_surfaces=True):
    """Run the passes; with ``keep_surfaces=False``, a successful run deletes the
    working surfaces (baseline and per-pass DEMs) once nothing reads them. The
    masks, manifests and result record stay, so a rerun is still a cache hit."""
    if settings.method == "connectivity":
        from .connectivity_processing import process as connectivity_process

        return connectivity_process(inventory, settings, cache, build, workers=workers)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    pool = SourcePool(inventory)
    # Decoded sources for this run only (see store.py); a leftover from an
    # interrupted run is rebuilt, never trusted.
    store_dir = cache / "source_store"
    shutil.rmtree(store_dir, ignore_errors=True)
    try:
        return _process(
            inventory, settings, cache, build, pool, workers, store_dir, keep_surfaces
        )
    finally:
        pool.close()
        shutil.rmtree(store_dir, ignore_errors=True)


def _surface_folder(cache, dem):
    """The cache folder holding working DEM ``dem``, or None if it is elsewhere."""
    folder = Path(dem).resolve().parent
    root = Path(cache).resolve()
    if folder.parent == root / "dems" or folder == root / "baseline":
        return folder
    return None


def _drop_surface(cache, dem, memo, keep=()):
    """Delete working DEM ``dem``'s cache folder unless it holds one in ``keep``."""
    folder = _surface_folder(cache, dem)
    if folder is None or any(
        Path(k).resolve().parent == folder for k in keep if k is not None
    ):
        return 0
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    shutil.rmtree(folder, ignore_errors=True)
    for key in [k for k, v in memo.items() if Path(v).resolve().parent == folder]:
        del memo[key]
    return size


def _process(
    inventory,
    settings,
    cache,
    build,
    pool,
    workers=1,
    store_dir=None,
    keep_surfaces=True,
):
    started = time.perf_counter()
    memo = {}
    verified = {}
    freed = 0

    def ensure_store():
        """Decode the sources once, before the first step that reads them."""
        if store_dir is None:
            return None
        if pool.store is None:
            source_store.build(pool.all_records, store_dir, workers)
            pool.attach_store(store_dir)
        return str(store_dir)

    if hasattr(build, "store"):
        # Working-DEM builds that are not cached read the same store.
        build.store = ensure_store

    def validate(path):
        d = read(path)
        if set(d["masks"]) != {r["source_id"] for r in inventory["sources"]}:
            raise RuntimeError("QC source inventory changed")
        for item in d["masks"].values():
            p = item["mask"]
            fp = fingerprint(p)
            if verified.get(p) != fp:
                if sha(p) != item["mask_sha256"]:
                    raise RuntimeError("Cached QC mask changed")
                verified[p] = fp
        return d

    def dem(path, manifest):
        key = manifest["signature"]
        if key not in memo:
            memo[key] = str(build(path, cache / "dems" / key))
        return memo[key]

    zero_path = cache / "zero/MANIFEST.json"
    if zero_path.exists():
        parent = validate(zero_path)
    else:
        zero_path, parent = zero(pool, zero_path.parent)
    baseline = dem(zero_path, parent)
    baseline_seconds = time.perf_counter() - started
    parent_dem = baseline
    stable = 0
    history = []
    pass_seconds = []
    for number in range(1, settings.max_passes + 1):
        pass_started = time.perf_counter()
        log(f"Stack QC: evaluating removal pass {number}/{settings.max_passes}")
        folder = (
            cache
            / "parents"
            / f"level{settings.aggressiveness}_consensus{int(settings.consensus)}"
            / parent["signature"]
        )
        path = folder / "MASKS/MANIFEST.json"
        if path.exists():
            current = validate(path)
        else:
            ensure_store()
            path, current = removal.reject(
                pool,
                parent,
                parent_dem,
                folder,
                settings.aggressiveness,
                settings.consensus,
                settings=settings,
                workers=workers,
            )
        # A context DEM is useful only if another QC pass can consume it.
        # The final mask goes directly to the normal global build interpolation.
        terminal = number == settings.max_passes
        current_dem = None if terminal else dem(path, current)
        delta = None if terminal else changes(parent_dem, current_dem)
        observed = sum(q["observed"] for q in current["source_counts"].values())
        fraction = current["newly_rejected_source_cells"] / max(observed, 1)
        nearly_stable = (
            (
                fraction <= settings.stable_changed_fraction
                and not delta["coverage_changed_cells"]
                and delta["maximum_absolute_change_m"] <= settings.stable_dem_change_m
            )
            if delta is not None
            else None
        )
        stable = stable + 1 if nearly_stable else 0
        pass_seconds.append(time.perf_counter() - pass_started)
        history.append(
            dict(
                pass_number=number,
                manifest=str(path),
                dem=current_dem,
                context_interpolated=not terminal,
                new_rejection_fraction=fraction,
                changes=delta,
                stable=nearly_stable,
            )
        )
        log(
            f"Stack QC pass {number}/{settings.max_passes}: {current['newly_rejected_source_cells']:,} new rejected source cells"
        )
        parent = current
        if current_dem is not None:
            # Each surface is built from the one before it, so only the newest
            # and the baseline (restoration reads it) are still needed.
            if not keep_surfaces and parent_dem != current_dem:
                freed += _drop_surface(
                    cache, parent_dem, memo, keep=(baseline, current_dem)
                )
            parent_dem = current_dem
        if settings.stop_when_stable and stable >= settings.stable_consecutive_passes:
            break
    restoration_started = time.perf_counter()
    needs_recovery = (
        settings.terrain_restoration > 0 and parent["rejected_source_cells"] > 0
    )
    if not needs_recovery and settings.survey_exclusion == "off":
        final_path, final = path, dict(parent, restored_source_cells=0)
    else:
        log(
            "Stack QC: assessing original survey evidence for terrain recovery/coverage"
        )
        if not (cache / "survey_quality.json").exists():
            ensure_store()
        quality = survey_coverage.original_quality(
            pool, cache / "survey_quality.json", workers=workers
        )
        restored = (
            cache
            / "restoration"
            / parent["signature"]
            / f"level{settings.terrain_restoration}_{settings.survey_exclusion}"
        )
        done = restored / "COMPLETE.json"
        if done.exists():
            final_path = Path(read(done)["manifest"])
            final = validate(final_path)
        else:
            ensure_store()
            branches = recovery.restore(
                pool,
                parent,
                baseline,
                restored,
                [settings.terrain_restoration],
                quality,
                settings.survey_exclusion,
                scales=(
                    settings.restoration_length_scale,
                    settings.restoration_fit_scale,
                ),
                workers=workers,
            )
            final_path, final = branches[settings.terrain_restoration]
            write(done, dict(manifest=str(final_path)))
    restoration_seconds = time.perf_counter() - restoration_started
    result = dict(
        manifest=str(final_path),
        signature=final["signature"],
        passes_completed=len(history),
        settings=settings.to_dict(),
        history=history,
        rejected_source_cells=final["rejected_source_cells"],
        restored_source_cells=final["restored_source_cells"],
        coverage_excluded_source_cells=final.get("coverage_excluded_source_cells", 0),
        timing_seconds=dict(
            initial_context=baseline_seconds,
            pass_seconds=pass_seconds,
            restoration=restoration_seconds,
            total=time.perf_counter() - started,
        ),
    )
    write(cache / ("result_" + digest(settings.to_dict()) + ".json"), result)
    if not keep_surfaces:
        # The result is recorded; nothing else in this run reads the surfaces.
        for dem in {parent_dem, baseline}:
            freed += _drop_surface(cache, dem, memo)
        if (cache / "dems").is_dir() and not any((cache / "dems").iterdir()):
            (cache / "dems").rmdir()
        log(f"Stack QC: removed working surfaces, {freed / 2**30:.2f} GiB freed")
    return result
