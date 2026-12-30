"""Connect Fetchez acquisition to the prepared River source workflow."""

from dataclasses import replace
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import rasterio
from pyproj import CRS
from pyproj.exceptions import CRSError
from rasterio.warp import reproject

from fetchez.hooks import FetchHook
from fetchez.recipe import Recipe
from fetchez.spatial import Region
from fetchez.artifacts import ArtifactReceipt, artifact_owner

from globato.bathy.science.river.science.source_preparation.authoritative_support import (
    eligible_river_water,
    is_finalized_multistack,
)
from globato.bathy.science.river.science.source_preparation.canonical_domain import (
    _expand_aoi,
)
from globato.bathy.science.shared.coastal_domain import read_water_domain
from globato.bathy.science.shared.raster.vertical_reference import (
    assert_compatible_vertical_references,
    read_raster_vertical_reference,
    write_raster_vertical_reference,
)
from globato.bathy.science.shared.source_products import _mask_on_grid
from globato.bathy.science.shared.files import sha256_file, write_json
from globato.bathy.science.shared.identity import canonical_fingerprint
from globato.bathy.science.shared.prepared import run_prepared
from globato.bathy.science.shared.spatial import (
    aoi_contains,
    format_aoi_wesn,
    require_aoi_wesn,
    require_projected_metre_crs,
)
from globato.elevation.fusion import (
    FusionCollection,
    FusionGrid,
    FusionStore,
    accumulate,
    finalize,
    finalize_block,
    lineage_path,
    read_lineage,
)
from globato.elevation.fusion.lineage import input_reference
from globato.elevation.fusion.recovery import require_completed_state

NHD_SERVICE = "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer"


def _completed_stack(entries):
    """Allow repeated stack references, but never skip a broken declaration."""
    candidates = set()
    for _, entry in entries:
        artifacts = entry.get("artifacts") or {}
        declared = "multi_stack" in artifacts
        filename = artifacts.get("multi_stack", entry.get("dst_fn"))
        if not filename:
            if declared:
                raise ValueError("Missing declared MultiStack")
            continue
        path = Path(filename).resolve()
        if path in candidates:
            continue
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff", ".vrt"}:
            with rasterio.open(path) as dataset:
                if is_finalized_multistack(dataset):
                    candidates.add(path)
                    continue
        if declared:
            raise ValueError(f"Invalid finalized MultiStack: {path}")
    if len(candidates) != 1:
        raise ValueError(
            "river_source requires exactly one finalized measured MultiStack"
        )
    return candidates.pop()


def _measured_vertical_reference(measured, expected_epsg=None):
    """Use the stack's actual metre-height reference, never a datum override."""
    with rasterio.open(measured) as stack:
        if stack.crs is None:
            raise ValueError("Measured stack requires a horizontal CRS")
        crs = CRS.from_wkt(stack.crs.to_wkt())
    if not (crs.is_geographic or crs.is_projected) or (
        not crs.is_compound and len(crs.axis_info) != 2
    ):
        raise ValueError("Measured stack requires a 2D or compound horizontal CRS")
    reference = read_raster_vertical_reference(measured, allow_compound_crs=True)
    epsg = int(reference.vertical_datum_epsg)
    # Explicit raster tags can also describe a horizontal-only stack. Check
    # that their EPSG code really identifies a metre-height vertical CRS.
    try:
        datum = CRS.from_epsg(epsg)
    except CRSError as exc:
        raise ValueError(f"Unrecognized measured vertical EPSG:{epsg}") from exc
    axes = datum.axis_info
    if (
        not datum.is_vertical
        or len(axes) != 1
        or axes[0].direction != "up"
        or axes[0].unit_conversion_factor != 1.0
    ):
        raise ValueError(f"Expected a metre-height vertical CRS, got EPSG:{epsg}")
    if expected_epsg is not None and expected_epsg != epsg:
        raise ValueError(
            f"River vertical_epsg={expected_epsg} conflicts with measured EPSG:{epsg}"
        )
    return reference


def _measured_state(entries, measured):
    """Require the original accumulation, including counts and weighted sums."""
    states = set()
    for _, entry in entries:
        artifacts = entry.get("artifacts") or {}
        if "fusion-state" in artifacts:
            if not artifacts["fusion-state"]:
                raise ValueError("Missing declared measured fusion-state")
            states.add(Path(artifacts["fusion-state"]).resolve())
    if len(states) != 1:
        raise ValueError("Weighted River requires one measured fusion-state artifact")
    path = states.pop()
    require_completed_state(path)
    require_completed_state(measured)
    with (
        rasterio.open(measured) as stack,
        FusionStore.open(path, grid=FusionGrid.from_dataset(measured)) as state,
    ):
        # A replay can point at a different survey on an identical grid.
        for window in state.windows():
            expected = finalize_block(state.read(window), ndv=stack.nodata)
            if not np.array_equal(stack.read(window=window), expected, equal_nan=True):
                raise ValueError("Measured FusionState does not match MultiStack")
    return str(path)


def _align_river(report, stack, path, exclude_measured):
    """Recheck publication limits on the receiving grid after nearest sampling."""
    source = report["accepted_source"]
    masks = report["output_receipts"]
    with rasterio.open(source["elevation"]) as src:
        horizontal = CRS.from_wkt(stack.crs.to_wkt()).to_2d()
        values = np.full(stack.shape, src.nodata, dtype="float32")
        reproject(
            src.read(1),
            values,
            src_transform=src.transform,
            src_crs=CRS.from_wkt(src.crs.to_wkt()).to_2d(),
            src_nodata=src.nodata,
            dst_transform=stack.transform,
            dst_crs=horizontal,
            dst_nodata=src.nodata,
        )
        valid = np.isfinite(values) & (values != src.nodata)
        valid &= read_water_domain(source["support"], stack)
        valid &= read_water_domain(masks["connected_water_mask"]["path"], stack)
        valid &= _mask_on_grid(masks["river_domain_mask"]["path"], stack, exclude=False)
        valid &= ~read_water_domain(masks["estuary_clip_mask"]["path"], stack)
        valid &= eligible_river_water(
            report["inputs"]["osm_topology"]["path"], stack, horizontal
        )
        if exclude_measured:
            valid &= ~np.ma.filled(stack.read(2, masked=True) > 0, False)
        count = int(valid.sum())
        if not count:
            return 0
        values[~valid] = src.nodata
        profile = src.profile.copy()
        profile.pop("blockysize", None)
        profile.pop("blockxsize", None)
        profile.update(
            driver="GTiff",
            width=stack.width,
            height=stack.height,
            transform=stack.transform,
            crs=stack.crs,
        )
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(values, 1)
            dst.update_tags(**src.tags())
    return count


def _aligned_points(path, grid, *, cancelled=lambda: False):
    """One modeled observation per valid receiving-grid cell, in bounded blocks."""
    with rasterio.open(path) as src:
        if grid.compatibility_errors(FusionGrid.from_dataset(src)):
            raise ValueError("Aligned River raster differs from receiving grid")
        for _, window in src.block_windows(1):
            if cancelled():
                raise RuntimeError("River admission cancelled")
            values = src.read(1, window=window, masked=True)
            rows, cols = np.nonzero(
                ~np.ma.getmaskarray(values) & np.isfinite(values.data)
            )
            if not rows.size:
                continue
            x, y = grid.transform * (
                cols.astype("float64") + window.col_off + 0.5,
                rows.astype("float64") + window.row_off + 0.5,
            )
            yield np.rec.fromarrays((x, y, values.data[rows, cols]), names="x,y,z")


def _local_input(path):
    if path is None:
        return None
    path = Path(path).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Expected an absolute path to an existing input: {path}")
    return str(path.resolve())


class RiverSourceHook(FetchHook):
    name = "river_source"
    meta_aliases = ["river-source"]
    meta_desc = (
        "Build a modeled River source from measured elevation "
        "and hydrography. Optionally publish a weighted combined "
        "stack without replacing the measured products."
    )
    meta_stage = "collection"
    meta_category = "raster-op"

    def __init__(
        self,
        working_crs=None,
        resolution_m=10.0,
        osm_resolution=None,
        osm_margin_cells=72,
        *,
        vertical_epsg=None,
        source_aoi=None,
        solve_domain=None,
        seed_aoi=None,
        nhd_aoi=None,
        nhd_snap_m=30.0,
        nhd_flowlines=None,
        nhd_areas=None,
        osm_topology=None,
        coast_mask_group=None,
        output="river",
        river=None,
        exclude_measured_from_source=False,
        weight=None,
        strategy=None,
        weight_threshold=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.weight = None if weight is None else float(weight)
        if isinstance(weight, bool) or (
            self.weight is not None
            and (not math.isfinite(self.weight) or self.weight < 0)
        ):
            raise ValueError("River weight must be finite and nonnegative")
        self.strategy = strategy
        self.weight_threshold = weight_threshold
        self.working_crs = (
            None if working_crs is None else require_projected_metre_crs(working_crs)
        )
        if (
            self.working_crs is not None
            and len(CRS.from_user_input(self.working_crs).axis_info) != 2
        ):
            raise ValueError("River working_crs must be a horizontal 2D projected CRS")
        self.resolution_m = float(resolution_m)
        # Preserve the established geographic increment at the 10 m default.
        self.osm_resolution = (
            self.resolution_m / 10.0 * 0.00008983111749910169
            if osm_resolution is None
            else float(osm_resolution)
        )
        if not all(
            math.isfinite(v) and v > 0 for v in (self.resolution_m, self.osm_resolution)
        ):
            raise ValueError(
                "River and OSM grid increments must be positive and finite"
            )
        if type(osm_margin_cells) is not int or osm_margin_cells < 0:
            raise ValueError("osm_margin_cells must be a nonnegative integer")
        self.osm_margin_cells = osm_margin_cells
        if type(exclude_measured_from_source) is not bool:
            raise ValueError("exclude_measured_from_source must be a boolean")
        if vertical_epsg is not None and not str(vertical_epsg).isdigit():
            raise ValueError("vertical_epsg must be an integer EPSG code")
        self.vertical_epsg = None if vertical_epsg is None else int(vertical_epsg)
        self.source_aoi = source_aoi
        self.solve_domain = solve_domain
        self.seed_aoi = seed_aoi
        self.nhd_aoi = nhd_aoi
        self.nhd_snap_m = float(nhd_snap_m)
        self.nhd_flowlines = _local_input(nhd_flowlines)
        self.nhd_areas = _local_input(nhd_areas)
        if bool(self.nhd_flowlines) != bool(self.nhd_areas):
            raise ValueError(
                "Provide both local NHD layers or use acquisition for both"
            )
        if coast_mask_group is not None and osm_topology is not None:
            raise ValueError("Choose coast_mask_group or osm_topology")
        self.coast_mask_group = coast_mask_group
        self.osm_topology = _local_input(osm_topology)
        self.output = Path(output).expanduser()
        if river is not None and not isinstance(river, dict):
            raise ValueError("river must be a mapping of River settings")
        self.river = river or {}
        self.exclude_measured_from_source = exclude_measured_from_source

    def _acquire(self, aoi, modules, work, cache):
        region = Region.from_list(list(require_aoi_wesn(aoi)))
        region.srs = "EPSG:4326"
        work.mkdir(parents=True, exist_ok=True)
        recipe = Recipe.from_dict({"modules": modules})
        context = replace(
            self.context.plan.recipe_context,
            region_srs="EPSG:4326",
            region=region,
            name="river-inputs",
            outdir=work,
            tile_dir=work,
            shared_cache=cache,
        )
        entries = self.context.execute(recipe.compile(context)).entries
        paths = {}
        for module, entry in entries:
            role = module.instance_id
            if role in paths:
                raise RuntimeError(
                    f"River acquisition returned multiple files for {role}"
                )
            name = entry.get("dst_fn")
            if not name or not Path(name).is_file():
                raise RuntimeError(f"River acquisition produced no file for {role}")
            paths[role] = str(Path(name).resolve())
        expected = {item["id"] for item in modules}
        if paths.keys() != expected:
            raise RuntimeError(
                f"Missing River acquisition inputs: {sorted(expected - paths.keys())}"
            )
        return paths

    def _water_topology(self, entries, measured, source_aoi, inputs, cache):
        """Resolve one classified topology for the existing River preparation."""
        if self.osm_topology:
            return self.osm_topology

        w, e, s, n = require_aoi_wesn(source_aoi)
        pad = self.osm_resolution * self.osm_margin_cells
        west, east, south, north = w - pad, e + pad, s - pad, n + pad

        if self.coast_mask_group is not None:
            from shapely.geometry import box
            from globato.coast_refine.global_refinement import resolve_group_publication

            indexes = {
                (entry.get("artifacts") or {}).get("coast_mask_groups_index")
                for _, entry in entries
            }
            if len(indexes) != 1 or None in indexes:
                raise ValueError("River requires one completed Coast Mask group index")
            _, _, _, artifact = resolve_group_publication(
                entries[0][1], self.coast_mask_group
            )
            topology = artifact.barrier_for(measured)
            if not artifact._coverage_covers(box(west, south, east, north)):
                raise ValueError("Coast Mask must cover the buffered River source AOI")
            return str(topology)

        from globato.utils import resolve_barrier

        aoi = "/".join(map(str, (west, east, south, north)))
        raw = self._acquire(
            aoi,
            [
                {
                    "id": "osm",
                    "module": "osm_landmask",
                    "args": {
                        "output_mode": "topology",
                        "allow_fallback": False,
                    },
                }
            ],
            inputs / "osm",
            cache,
        )["osm"]
        # Keep the tested NAD83 grid. Expose only a completed conversion.
        target = inputs / f"nad83-{sha256_file(raw)}.geojson"
        if not target.exists():
            with TemporaryDirectory(dir=inputs) as work:
                converted = resolve_barrier(
                    raw,
                    region=Region.from_list(list(require_aoi_wesn(aoi))),
                    outdir=work,
                    output_mode="topology",
                    output_type="vector",
                    target_crs="EPSG:4269",
                )
                if not converted:
                    raise RuntimeError("Could not prepare OSM topology in NAD83")
                if converted == raw:
                    return raw
                Path(converted).replace(target)
        return str(target)

    def _combine(self, entries, measured, report, output):
        state = _measured_state(entries, measured)
        work = Path(mkdtemp(prefix="admission-", dir=output))
        try:
            products = self._stack_river(measured, state, report, work)
        except BaseException:
            # Remove only this failed attempt. Prior admissions remain usable.
            shutil.rmtree(work, ignore_errors=True)
            raise
        if not products:
            work.rmdir()
            return entries

        for name, path in products.items():
            metadata = {}
            if name in {"river_side_stack", "river_stack", "river_fusion_state"}:
                record = read_lineage(path)
                metadata = {
                    "artifact_id": record["artifact_id"],
                    "fusion_id": record["fusion_id"],
                    "lineage": str(lineage_path(path)),
                    "role": "modeled"
                    if name == "river_side_stack"
                    else "measured_and_modeled",
                }
            self.context.artifacts.publish(
                name, path, owner=artifact_owner(self), metadata=metadata
            )
        # # Keep the original source entries and measured artifacts available.
        # combined = []
        # for module, entry in entries:
        #     targets = dict(entry.get("artifacts") or {})
        #     # stack_combine publishes two aliases for the same stack. Keep
        #     # either focus_sink target paired with the combined state.
        #     if (
        #         targets.get("stack_combine")
        #         and Path(targets["stack_combine"]).resolve() == measured
        #     ):
        #         targets["stack_combine"] = products["river_stack"]
        #     targets["multi_stack"] = products["river_stack"]
        #     targets["fusion-state"] = products["river_fusion_state"]
        #     combined.append((module, dict(entry, artifacts=targets)))
        # return combined

        # River products are published independently in the artifact catalog.
        # Recipes explicitly select them without replacing measured artifacts.
        return entries

    def _stack_river(self, measured, state, report, work):
        """Build the model side-stack and combine it with the original state."""
        aligned = work / "river_aligned.tif"
        with rasterio.open(measured) as stack:
            if (
                stack.transform.a <= 0
                or stack.transform.a != -stack.transform.e
                or stack.transform.b
                or stack.transform.d
            ):
                raise ValueError("Weighted River requires a north-up square-cell stack")
            count = _align_river(
                report, stack, aligned, self.exclude_measured_from_source
            )
            if not count:
                return None
            grid = FusionGrid.from_dataset(stack)
            ndv = stack.nodata
            policy = dict(
                strategy=self.strategy or stack.tags()["GLOBATO_STACK_STRATEGY"],
                weight_threshold=self.weight_threshold
                if self.weight_threshold is not None
                else "/".join(
                    map(str, json.loads(stack.tags()["GLOBATO_WEIGHT_TIERS"]))
                ),
            )

        def cancelled():
            return bool(getattr(self.context, "cancelled", False))

        def check_cancelled():
            if cancelled():
                raise RuntimeError("River admission cancelled")

        # Already aligned in the measured CRS: no reader, reprojection, or
        # nested Fetchez pipeline is needed for this modeled contribution.
        side_dir = work / "river_side_stack"
        side_dir.mkdir()
        side = side_dir / "river.fusion.tif"
        source_ref = input_reference(aligned)
        source_ref.update(kind="modeled", sha256=sha256_file(aligned))
        evidence = input_reference(measured, role="reference_evidence")
        record_path = Path(report["accepted_source"]["record"]).resolve()
        accumulate(
            _aligned_points(aligned, grid, cancelled=cancelled),
            side,
            grid,
            source_weight=self.weight,
            source_uncertainty=0.0,
            lineage_inputs=[source_ref, evidence],
            lineage_settings={
                "kind": "river_model",
                "source_record_sha256": sha256_file(record_path),
                "exclude_measured_from_source": self.exclude_measured_from_source,
            },
        )
        check_cancelled()
        # Verify one observation per supported receiving cell (not merely
        # the number of points supplied to the accumulator).
        with FusionStore.open(side, grid=grid) as src:
            observations = occupied = 0
            for window in src.windows():
                counts = src.read(window)["count"]
                observations += float(counts.sum())
                occupied += int(np.count_nonzero(counts))
            if observations != count or occupied != count:
                raise RuntimeError(
                    "River side-stack lost or duplicated supported cells"
                )
        # Descriptive legacy tag, installed before the completion receipt.
        with rasterio.open(side, "r+") as src:
            src.update_tags(GLOBATO_POINT_COUNT=str(count))
        record = read_lineage(side)
        completion = ArtifactReceipt.create(
            side_dir,
            cache_key=record["fusion_id"],
            primary=side.name,
            companions={lineage_path(side).name: "lineage"},
            artifact_id=record["artifact_id"],
            metadata={"role": "river_model", "supported_cells": count},
        )
        completion.verify(side_dir)
        completion.write(side_dir)
        side_receipt = dict(
            path=str(side.resolve()),
            sha256=completion.primary.sha256,
            receipt=str(side_dir / "receipt.json"),
            receipt_id=completion.receipt_id,
            point_count=count,
        )

        # Preserve measured-first ordering, including equal-priority ties.
        # The measured sufficient statistics are never reconstructed from
        # finalized bands or edited in place.
        collection = FusionCollection([state, side], grid=grid)
        combined_state = work / "combined.fusion.tif"
        combined = work / "combined.tif"
        check_cancelled()
        collection.reduce(combined_state, **policy)
        check_cancelled()
        finalize(combined_state, combined, ndv=ndv, preserve_tags=True)
        check_cancelled()
        products = {
            "measured_stack": str(measured),
            "measured_fusion_state": state,
            "river_aligned": str(aligned),
            "river_side_stack": str(side),
            "river_stack": str(combined),
            "river_fusion_state": str(combined_state),
        }
        receipt = work / "admission.json"
        write_raster_vertical_reference(
            products["river_stack"],
            read_raster_vertical_reference(measured, allow_compound_crs=True),
            role="measured_and_modeled_stack",
            extra_tags={"RIVER_ADMISSION": receipt.name},
        )
        write_json(
            receipt,
            dict(
                products,
                supported_cells=count,
                side_stack_receipt=side_receipt,
                exclude_measured_from_source=self.exclude_measured_from_source,
                weight=self.weight,
                **policy,
                river_source_record=report["accepted_source"]["record"],
            ),
        )
        products["river_admission"] = str(receipt)
        return products

    def run(self, entries):
        if self.weight == 0:
            return entries
        context = self.context
        if (
            context is None
            or context.plan is None
            or context.plan.recipe_context is None
        ):
            raise RuntimeError("river_source requires a compiled Fetchez recipe")
        plan = context.plan
        region = plan.region
        if region is None:
            raise ValueError("river_source requires a recipe region")
        measured = _completed_stack(entries)
        reference = _measured_vertical_reference(measured, self.vertical_epsg)
        aoi = format_aoi_wesn(tuple(region.warp("EPSG:4326").to_list()[:4]))
        source_aoi = self.source_aoi or aoi
        if not aoi_contains(source_aoi, aoi):
            raise ValueError("source_aoi must contain the River export region")
        working_crs = self.working_crs
        if working_crs is None:
            from globato.bathy.science.river.science.source_preparation.river_network import (
                _projected_crs_for,
            )

            working_crs = require_projected_metre_crs(_projected_crs_for(source_aoi))
        nhd_aoi = self.nhd_aoi or _expand_aoi(source_aoi, 2.0)
        if not aoi_contains(nhd_aoi, source_aoi):
            raise ValueError("nhd_aoi must contain source_aoi")
        output = (
            Path(plan.tile_dir or plan.recipe_context.outdir or Path.cwd())
            / self.output
        ).resolve()
        inputs = output.with_name(output.name + "-inputs")
        cache = Path(plan.shared_cache or inputs / "cache").resolve()
        inputs.mkdir(parents=True, exist_ok=True)
        if self.nhd_flowlines:
            nhd = {"nhd_flowlines": self.nhd_flowlines, "nhd_areas": self.nhd_areas}
        else:
            nhd = self._acquire(
                nhd_aoi,
                [
                    {
                        "id": role,
                        "module": "arcgis_features",
                        "args": {"url": f"{NHD_SERVICE}/{layer}/query"},
                    }
                    for role, layer in (("nhd_flowlines", 3), ("nhd_areas", 8))
                ],
                inputs / "nhd",
                cache,
            )
        request = dict(
            schema="BathyPreparedInputs/v1",
            provider="river",
            aoi=aoi,
            source_aoi=source_aoi,
            solve_domain=self.solve_domain,
            seed_aoi=self.seed_aoi,
            working_crs=working_crs,
            resolution_m=self.resolution_m,
            vertical_epsg=int(reference.vertical_datum_epsg),
            measured_values=str(measured),
            nhd_aoi=nhd_aoi,
            nhd_snap_m=self.nhd_snap_m,
            **nhd,
            osm_topology=self._water_topology(
                entries, measured, source_aoi, inputs, cache
            ),
            osm_resolution=self.osm_resolution,
            osm_margin_cells=self.osm_margin_cells,
            river=self.river,
            exclude_measured_from_source=self.exclude_measured_from_source,
        )
        recipe_request = inputs / f"{canonical_fingerprint(request)[:20]}.json"
        write_json(recipe_request, request)
        report = run_prepared(
            inputs_file=recipe_request,
            out_dir=output,
            cache_root=cache,
            resume=True,
        )
        owner = artifact_owner(self)
        context.artifacts.publish("river_request", recipe_request, owner=owner)
        context.artifacts.publish(
            "river_run", output / "prepared_run.json", owner=owner
        )
        source = report["accepted_source"]
        if source:
            assert_compatible_vertical_references(
                {
                    "measured": reference,
                    "river": read_raster_vertical_reference(
                        source["elevation"], allow_compound_crs=True
                    ),
                }
            )
            for name, key in (
                ("river_source", "elevation"),
                ("river_support", "support"),
                ("river_source_record", "record"),
            ):
                context.artifacts.publish(name, source[key], owner=owner)
            if self.weight is not None:
                return self._combine(entries, measured, report, output)
        return entries
