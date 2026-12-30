"""In-process working DEMs for Stack QC.

Each filter pass compares source cells with an interpolated working DEM built
from selected targets and fixed references: an ordinary MultiStack followed by
the configured working-DEM hooks (by default ``ms_binary_cudem``), run as a
fetchez child pipeline of the build. Everything runs in the calling process, so
the fetchez registries, caches, patches and logging that the main build uses
also apply to the working DEMs (barrier lookup, dist2coast reuse, errors in the
main log), and cancelling the build cancels them.
"""

import contextlib
import logging
import os
import shutil
import time
from pathlib import Path

import rasterio

from globato.elevation.fusion import FusionGrid

from .io import read, write, sha, fingerprint
from .stacking import WorkingState, rebuild

logger = logging.getLogger(__name__)


class WorkingSurface:
    """Build or reuse the working DEM for one rejection-mask state.

    ``stack`` is a MultiStackHook used only for ``create_accumulator``.
    ``hooks`` lists the working-DEM hooks as recipe ``global_hooks`` entries
    (``{"name": ..., "args": {...}}``); they are compiled afresh for each build,
    so no runtime state is carried from one build to the next. ``cache_root``
    is where raster hooks resolve shared dependencies (``auto_barriers``,
    dist2coast), the same place the main build uses. ``context`` is the
    build's FetchContext, the parent of each working-DEM pipeline.
    """

    def __init__(
        self,
        stack,
        hooks,
        sources,
        region,
        cache_root,
        workers=1,
        context=None,
    ):
        self.stack = stack
        self.hooks = [dict(h) for h in hooks]
        self.context = context
        self.sources = sources
        self.region = region
        self.cache_root = str(cache_root)
        self.workers = workers
        self.baseline = None
        self.previous = None
        self.profile_events = []
        # Optional callable returning a decoded source folder (store.py),
        # called only when a stack is actually rebuilt.
        self.store = None
        # Source offsets on the working grid, computed once per source file.
        self._offsets = {}

    def __call__(self, manifest, output):
        started = time.perf_counter()
        event = dict(manifest=str(manifest) if manifest else None, output=str(output))
        self.profile_events.append(event)
        try:
            return self._surface(manifest, output, event)
        finally:
            event["seconds"] = time.perf_counter() - started

    def _surface(self, manifest, output, event):
        if manifest and read(manifest)["rejected_source_cells"] == 0 and self.baseline:
            event["cache"] = "zero_rejection_baseline"
            return self.baseline
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        done = output / "COMPLETE.json"
        if done.exists():
            d = read(done)
            if sha(d["dem"]) != d["sha256"]:
                raise RuntimeError(f"Cached working DEM changed: {d['dem']}")
            if fingerprint(d["state"]) != d["state_fingerprint"]:
                raise RuntimeError(f"Cached working FusionState changed: {d['state']}")
            event["cache"] = "validated_working_surface"
            self.previous = d
            if manifest is None:
                self.baseline = d["dem"]
            return d["dem"]
        # An interrupted build cannot be resumed with a different mask; keep
        # its files for inspection and start clean.
        work = output / "work"
        if work.exists():
            work.rename(output / ("interrupted_" + str(time.time_ns())))
        work.mkdir()
        d = self._build(manifest, work.resolve())
        event.update(
            cache="unchanged_stack" if d["timings"]["changed_blocks"] == 0 else "miss",
            stacking=dict(d["timings"]),
            interpolation_seconds=d["interpolation_seconds"],
        )
        for field, filename in (("dem", "dem.tif"), ("state", "fusion.tif")):
            source = Path(d[field]).resolve()
            if source.is_relative_to(work.resolve()):
                target = output / filename
                shutil.move(source, target)
                d[field] = str(target.resolve())
        d["state_fingerprint"] = fingerprint(d["state"])
        shutil.rmtree(work)
        write(done, d)
        self.previous = d
        logger.info(
            "Stack QC working DEM ready: %s; interpolation %.1f s",
            d["timings"],
            d["interpolation_seconds"],
        )
        if manifest is None:
            self.baseline = d["dem"]
        return d["dem"]

    def _build(self, manifest, work):
        masks = read(manifest) if manifest else None
        previous = self.previous
        if previous and fingerprint(previous["state"]) != previous["state_fingerprint"]:
            raise RuntimeError("Cached working FusionState changed")
        for rec in self.sources:
            if fingerprint(rec["path"]) != rec["fingerprint"]:
                raise RuntimeError(f"QC source grid changed during QC: {rec['path']}")
            if (
                masks
                and rec.get("role") != "reference"
                and (
                    sha(masks["masks"][rec["source_id"]]["mask"])
                    != masks["masks"][rec["source_id"]]["mask_sha256"]
                )
            ):
                raise RuntimeError("QC rejection mask changed during QC")

        state = str(work / "fusion.tif")

        grid = FusionGrid.from_region(
            self.region,
            self.stack.res,
            self.stack.res,
            crs=self.stack.crs,
        )

        accumulator = WorkingState(
            grid,
            state=state,
            output=str(work / "stack.tif"),
            strategy=self.stack.strategy,
            weight_threshold=self.stack.weight_threshold,
            previous_state=previous["state"] if previous else None,
            sparse_state=True,
            compress_state=False,
        )
        # state = str(work / "fusion.tif")
        # if previous:
        #     # Start from the previous state; the rebuild writes only the blocks
        #     # that change. Working states are uncompressed so those blocks are
        #     # rewritten in place (a compressed block is appended instead, and
        #     # the copies would grow every pass).
        #     shutil.copyfile(previous["state"], state)
        # accumulator = self.stack.create_accumulator(
        #     self.region,
        #     output=str(work / "stack.tif"),
        #     state=state,
        #     resume=bool(previous),
        #     sparse_state=True,
        #     compress_state=False,
        # )
        try:
            details = rebuild(
                accumulator,
                self.sources,
                masks,
                previous,
                workers=self.workers,
                store=self.store() if self.store else None,
                incremental=bool(previous),
                offsets=self._offsets,
            )
            details.update(state=state, masks=masks)
            if previous and details["timings"]["changed_blocks"] == 0:
                accumulator.close()
                Path(state).unlink()
                details.update(
                    state=previous["state"],
                    dem=previous["dem"],
                    sha256=previous["sha256"],
                    interpolation_seconds=0.0,
                )
                logger.info(
                    "Stack QC: stack unchanged; reusing the previous working DEM"
                )
                return details
            started = time.monotonic()
            stack_path = accumulator.finalize(statistics=False)
            details["timings"]["finalizing_seconds"] = time.monotonic() - started
        finally:
            accumulator.close()

        details.update(self._interpolate(stack_path, work))
        return details

    def _interpolate(self, stack_path, work):
        """Run the working-DEM hooks on the working stack, inside ``work``."""
        from fetchez.core import FetchContext
        from fetchez.modules.scratch import Scratch
        from fetchez.recipe import Recipe, RecipeContext

        # Raster hooks resolve shared dependencies (barriers, dist2coast) below
        # the entry owner's outdir: own the input with the shared cache root.
        owner = Scratch(src_region=self.region, outdir=self.cache_root, use_cache=False)
        entry = dict(
            url=f"file://{stack_path}",
            dst_fn=stack_path,
            data_type="raster",
            status=0,
            artifacts={"multi_stack": stack_path},
        )
        started = time.monotonic()
        # Raster hooks write scratch files under ./tmp, fixed when they are made.
        with contextlib.chdir(work):
            plan = Recipe.from_dict(
                dict(project=dict(name="stack_qc_context"), global_hooks=self.hooks)
            ).compile(
                RecipeContext(
                    region=self.region,
                    region_srs=self.region.srs,
                    name="stack_qc_context",
                    outdir=work,
                    tile_dir=work,
                )
            )
            for i, hook in enumerate(plan.global_hooks):
                for field in ("output", "output_path"):
                    if hasattr(hook, field):
                        setattr(
                            hook,
                            field,
                            str(work / f"{i:02}_{hook.name.replace('-', '_')}.tif"),
                        )
                if hasattr(hook, "keep_steps"):
                    hook.keep_steps = False
            child = FetchContext(plan=plan, parent=self.context, scratch=owner)
            entries = plan.execute(context=child, inputs=[(owner, entry)])
        if len(entries) != 1:
            raise RuntimeError("Stack QC working DEM chain must produce one DEM")
        dem = Path(entries[0][1]["dst_fn"]).resolve()
        if not dem.is_file():
            raise RuntimeError(f"Stack QC working DEM was not written: {dem}")
        with rasterio.open(dem) as ds:
            if ds.count != 1:
                raise RuntimeError("Stack QC working DEM is not a single-band DEM")
        seconds = time.monotonic() - started
        logger.info("Stack QC working DEM interpolated in %.1f s", seconds)
        return dict(dem=str(dem), sha256=sha(dem), interpolation_seconds=seconds)


def cache_root_for(module):
    """The shared cache root raster hooks use for barriers and dist2coast."""
    outdir = getattr(module, "outdir", None)
    if outdir:
        return os.path.abspath(outdir)
    return os.path.dirname(os.path.abspath(module._outdir))
