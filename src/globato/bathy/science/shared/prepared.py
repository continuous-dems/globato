"""Run River bed-elevation science from explicit local prepared inputs."""

from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
from typing import Any

import rasterio

from filelock import FileLock, Timeout
from fetchez.utils import atomic_output
from globato.viz.raster_viz.catalog import ProductCatalog
from globato.bathy.science.river.science.source_preparation.authoritative_support import (
    is_finalized_multistack,
)
from globato.bathy.science.shared.files import (
    file_input_record,
    file_input_record_matches,
    write_json,
)
from globato.bathy.science.shared import identity
from globato.bathy.science.shared.raster.vertical_reference import (
    read_raster_vertical_reference,
)
from globato.bathy.science.shared.spatial import aoi_contains

PREPARED_EXECUTION_VERSION = "1"
NHD_NETWORK_PREPARATION_VERSION = "2"

# Earlier prepared requests copied these settings from the acquisition workflow.
_LEGACY_ACQUISITION_KEYS = {
    "dem",
    "dem_res_m",
    "dem_source",
    "estuary_connect_dist_m",
    "estuary_transition_m",
    "guidance_bank_margin_m",
    "network_halo_km",
    "snap_m",
}

log = logging.getLogger(__name__)


def _file(value, root: Path) -> Path:
    if not value:
        raise ValueError("prepared_input_path_required")
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"prepared_input_missing:{path}")
    return path


def _river_network(config: dict, *, root: Path, output: Path) -> Path:
    """Resolve the supplied network or prepare it once inside the run directory."""
    if config.get("network"):
        return _file(config["network"], root)

    import geopandas as gpd

    from globato.bathy.science.river.science.source_preparation.river_network import (
        nhd_network_layers,
    )

    layers = nhd_network_layers(
        raw_flowlines=gpd.read_file(_file(config["nhd_flowlines"], root)),
        raw_areas=gpd.read_file(_file(config["nhd_areas"], root)),
        network_aoi=config["nhd_aoi"],
        snap_m=float(config.get("nhd_snap_m", 30.0)),
    )
    destination = output / "network.gpkg"
    with atomic_output(destination) as path:
        # Let the GeoPackage driver create the database, not open an empty file.
        path.unlink()
        for name, frame in layers:
            frame.to_file(path, layer=name, driver="GPKG")
    return destination


def _river(config: dict, *, root: Path, output: Path, cache: Path):
    from globato.bathy.science.river.configuration import RiverConfig
    from globato.bathy.science.river.science.request import RiverRunRequest
    from globato.bathy.science.river.science.source_preparation.source_bundle import (
        prepare_canonical_source_domain,
    )
    from globato.bathy.science.river.run import execute_river_application
    from globato.bathy.science.river.science.source_preparation.river_network import (
        RiverProviderNotApplicableError,
    )

    request = RiverRunRequest(
        export_aoi=str(config["aoi"]),
        run_id="prepared-river",
        cache_root=cache,
        derived_cache_root=output / "scratch",
        canonical_seed_aoi=config.get("seed_aoi"),
        working_srs=str(config["working_crs"]),
        working_vcrs_epsg=int(config.get("vertical_epsg", 5703)),
        output_root=output,
        river=RiverConfig(
            **{
                key: value
                for key, value in config.get("river", {}).items()
                if key not in _LEGACY_ACQUISITION_KEYS
            }
        ),
        measured_values=_file(config["measured_values"], root),
        measured_mask=_file(config["protected_mask"], root)
        if config.get("protected_mask")
        else None,
        river_guidance_mask=_file(config["river_domain_mask"], root),
        estuary_transition_mask=_file(config["estuary_transition_mask"], root)
        if config.get("estuary_transition_mask")
        else None,
        source_permission_mask=_file(config["permission_mask"], root),
        exclude_measured_from_source=config.get("exclude_measured_from_source", True),
        source_connected_water_mask=_file(config["connected_water_mask"], root)
        if config.get("connected_water_mask")
        else None,
    )
    try:
        domain = prepare_canonical_source_domain(
            request,
            source_domain_aoi=str(config["source_aoi"]),
            export_aoi=str(config["aoi"]),
            explicit_raster_solve_aoi=config.get("solve_domain"),
            projected_crs=request.working_srs,
            target_resolution_m=float(config["resolution_m"]),
            network_gpkg=_river_network(config, root=root, output=output),
            logger=log,
        )
    except RiverProviderNotApplicableError as exc:
        return None, {
            "status": "not_applicable",
            "reason": exc.reason_code,
            "detail": str(exc),
        }
    result = execute_river_application(
        request=replace(request, canonical_source_domain=domain), log=log
    )
    return result


def run_prepared(
    *, inputs_file: Path, out_dir: Path, cache_root: Path, resume: bool = False
) -> dict[str, Any]:
    inputs_file = Path(inputs_file).expanduser().resolve()
    config = json.loads(inputs_file.read_text())
    if (
        config.get("schema") != "BathyPreparedInputs/v1"
        or config.get("provider") != "river"
    ):
        raise ValueError("unsupported_prepared_inputs_schema_or_provider")
    path_keys = {
        "measured_values",
        "protected_mask",
        "permission_mask",
        "river_domain_mask",
        "network",
        "nhd_flowlines",
        "nhd_areas",
        "estuary_transition_mask",
        "connected_water_mask",
    }
    allowed = path_keys | {
        "schema",
        "provider",
        "aoi",
        "source_aoi",
        "solve_domain",
        "seed_aoi",
        "working_crs",
        "vertical_epsg",
        "river",
        "resolution_m",
        "nhd_aoi",
        "nhd_snap_m",
        "exclude_measured_from_source",
    }
    if unknown := config.keys() - allowed:
        raise ValueError("Unknown prepared River fields: " + ", ".join(sorted(unknown)))
    nhd_keys = {"nhd_flowlines", "nhd_areas", "nhd_aoi"}
    if config.get("network"):
        if (nhd_keys | {"nhd_snap_m"}) & config.keys():
            raise ValueError("Choose either a prepared network or local NHD inputs")
    else:
        if not all(config.get(key) for key in nhd_keys):
            raise ValueError(
                "Provide network or all of nhd_flowlines, nhd_areas, and nhd_aoi"
            )
        if not aoi_contains(config["nhd_aoi"], config["source_aoi"]):
            raise ValueError("nhd_aoi must contain source_aoi")
    if not config.get("river_domain_mask") or not config.get("permission_mask"):
        raise ValueError("Provide river_domain_mask and permission_mask")
    root = inputs_file.parent
    output = Path(out_dir).expanduser().resolve()
    cache = Path(cache_root).expanduser().resolve()
    inputs = {
        key: file_input_record(_file(config[key], root))
        for key in sorted(path_keys)
        if config.get(key)
    }
    for key in ("nhd_flowlines", "nhd_areas"):
        if key in inputs and Path(inputs[key]["path"]).suffix.lower() != ".geojson":
            raise ValueError(f"{key} must be a local GeoJSON file")
    measured_path = inputs["measured_values"]["path"]
    with rasterio.open(measured_path) as measured:
        if measured.tags().get("GLOBATO_DATATYPE") == "FUSION_STATE":
            raise ValueError(
                "Supply a finalized MultiStack or a prepared elevation raster"
            )
        native_stack = is_finalized_multistack(measured)
        band_count = 3 if native_stack else 1
        if (
            not native_stack
            and measured.count >= 2
            and measured.descriptions[1] == "model_weight"
        ):
            band_count = 2
        if (
            measured.scales[:band_count] != (1.0,) * band_count
            or measured.offsets[:band_count] != (0.0,) * band_count
        ):
            raise ValueError("River measurement bands must be unscaled")
    if not native_stack and "protected_mask" not in inputs:
        raise ValueError("A prepared elevation raster requires protected_mask")
    reference = read_raster_vertical_reference(
        measured_path, allow_compound_crs=native_stack
    )
    if int(reference.vertical_datum_epsg) != int(config.get("vertical_epsg", 5703)):
        raise ValueError("Prepared measured elevations use a different vertical datum")
    for item in [*inputs.values(), file_input_record(inputs_file)]:
        path = Path(item["path"])
        if path == output or output in path.parents:
            raise ValueError("prepared_input_overlaps_output")
    if cache == output or output in cache.parents:
        raise ValueError("prepared_cache_overlaps_output")
    algorithm_versions = {
        "canonical_domain": identity.RIVER_CANONICAL_DOMAIN.token,
        "scientific_products": identity.RIVER_SCIENTIFIC_PRODUCTS.token,
    }
    if config.get("nhd_flowlines"):
        algorithm_versions["nhd_network_preparation"] = NHD_NETWORK_PREPARATION_VERSION
    run_identity = identity.canonical_fingerprint(
        {
            "schema": "BathyPreparedRun/v1",
            "execution_version": PREPARED_EXECUTION_VERSION,
            "algorithm_versions": algorithm_versions,
            "configuration": config,
            "inputs": inputs,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".bathy_run.lock"
    lock = FileLock(lock_path, timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise RuntimeError(f"River output directory is in use: {output}") from exc
    try:
        prior = output / "prepared_run.json"
        if resume and prior.is_file():
            saved = json.loads(prior.read_text())
            if saved.get("identity") != run_identity or saved.get("status") not in {
                "ready",
                "not_applicable",
            }:
                raise ValueError(
                    "prepared_resume_inputs_changed_or_previous_run_incomplete; use a new output directory with the same cache"
                )
            receipts = saved.get("output_receipts", {})
            if not isinstance(receipts, dict) or (
                saved["status"] == "ready"
                and not {"elevation", "support", "record"}.issubset(receipts)
            ):
                raise ValueError(
                    "Completed River run is missing output receipts; use a new output directory"
                )
            if (
                config.get("nhd_flowlines")
                and (saved["status"] == "ready" or (output / "network.gpkg").exists())
                and "network" not in receipts
            ):
                raise ValueError("Completed local River run is missing network receipt")
            for name, item in receipts.items():
                if not file_input_record_matches(item, allow_added_statistics=True):
                    raise ValueError(f"prepared_resume_output_changed:{name}")
            log.info("[BATHY][PREPARED] Reused completed output: %s", output)
            return saved
        if any(path != lock_path for path in output.iterdir()):
            raise ValueError("prepared_execution_requires_empty_output_or_--resume")
        report: dict[str, Any] = {
            "schema": "BathyPreparedRun/v1",
            "provider": config["provider"],
            "identity": run_identity,
            "algorithm_versions": algorithm_versions,
            "inputs": inputs,
            "status": "running",
            "acquisition_performed": False,
            "composition_performed": False,
            "independent_field_validation": False,
        }
        write_json(prior, report)
        try:
            product, details = _river(config, root=root, output=output, cache=cache)
            if any(file_input_record(item["path"]) != item for item in inputs.values()):
                raise ValueError("prepared_input_changed_during_execution")
            with ProductCatalog(
                output / "products.json", title="Accepted bathymetry sources"
            ) as catalog:
                if product:
                    catalog.add_raster(
                        "river",
                        product.elevation,
                        label="RIVER accepted bed",
                        stage="accepted",
                        metadata={
                            "value_units": "m",
                            "role": "modeled_bed_elevation",
                            "identity": product.identity,
                        },
                    )
            report.update(
                status="ready" if product else "not_applicable",
                details=details,
                accepted_source=product.to_dict() if product else None,
                output_receipts={
                    name: file_input_record(path)
                    for name, path in (
                        ("elevation", product.elevation),
                        ("support", product.support),
                        ("record", product.record),
                    )
                }
                if product
                else {},
            )
            network_output = output / "network.gpkg"
            if "nhd_flowlines" in inputs and network_output.is_file():
                report["output_receipts"]["network"] = file_input_record(network_output)
            write_json(prior, report)
            return report
        except Exception as exc:
            report.update(status="failed", reason=f"{type(exc).__name__}:{exc}")
            write_json(prior, report)
            raise
    finally:
        lock.release()
