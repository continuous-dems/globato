"""Connect Fetchez acquisition to the prepared River source workflow."""

from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio

from fetchez.hooks import FetchHook
from fetchez.recipe import Recipe
from fetchez.spatial import Region
from fetchez.utils.artifacts import artifact_owner

from globato.bathy.science.river.science.source_preparation.authoritative_support import (
    is_finalized_multistack,
)
from globato.bathy.science.river.science.source_preparation.canonical_domain import (
    _expand_aoi,
)
from globato.bathy.science.shared.files import sha256_file, write_json
from globato.bathy.science.shared.identity import canonical_fingerprint
from globato.bathy.science.shared.prepared import run_prepared
from globato.bathy.science.shared.spatial import (
    aoi_contains,
    format_aoi_wesn,
    require_aoi_wesn,
    require_projected_metre_crs,
)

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
    meta_desc = "Build a River source from the measured stack and local or acquired hydrography."
    meta_stage = "collection"
    meta_category = "raster-op"

    def __init__(
        self,
        working_crs,
        resolution_m,
        osm_resolution,
        osm_margin_cells,
        *,
        vertical_epsg=5703,
        source_aoi=None,
        solve_domain=None,
        seed_aoi=None,
        nhd_aoi=None,
        nhd_snap_m=30.0,
        nhd_flowlines=None,
        nhd_areas=None,
        osm_topology=None,
        output="river",
        river=None,
        exclude_measured_from_source=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.working_crs = require_projected_metre_crs(working_crs)
        self.resolution_m = float(resolution_m)
        self.osm_resolution = float(osm_resolution)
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
        self.vertical_epsg = int(vertical_epsg)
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

    def _osm_topology(self, source_aoi, inputs, cache):
        if self.osm_topology:
            return self.osm_topology

        from globato.utils import resolve_barrier

        w, e, s, n = require_aoi_wesn(source_aoi)
        pad = self.osm_resolution * self.osm_margin_cells
        aoi = "/".join(map(str, (w - pad, e + pad, s - pad, n + pad)))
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

    def run(self, entries):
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
        aoi = format_aoi_wesn(tuple(region.warp("EPSG:4326").to_list()[:4]))
        source_aoi = self.source_aoi or aoi
        if not aoi_contains(source_aoi, aoi):
            raise ValueError("source_aoi must contain the River export region")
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
            working_crs=self.working_crs,
            resolution_m=self.resolution_m,
            vertical_epsg=self.vertical_epsg,
            measured_values=str(measured),
            nhd_aoi=nhd_aoi,
            nhd_snap_m=self.nhd_snap_m,
            **nhd,
            osm_topology=self._osm_topology(source_aoi, inputs, cache),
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
            for name, key in (
                ("river_source", "elevation"),
                ("river_support", "support"),
                ("river_source_record", "record"),
            ):
                context.artifacts.publish(name, source[key], owner=owner)
        return entries
