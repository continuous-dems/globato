"""Materialize application-prepared authoritative measurements on the river grid."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject

from globato.bathy.science.shared.coastal_domain import read_water_domain
from globato.bathy.science.shared.files import ensure_dir
from globato.bathy.science.shared.raster.nodata import validity_preserving_source

from globato.elevation.fusion.schema import (
    FUSION_BANDS,
    FUSION_STATE_DATATYPE,
    MULTISTACK_BANDS,
    MULTISTACK_BAND_MAP,
)

WORKFLOW_NODATA = -9999.0


def is_finalized_multistack(dataset) -> bool:
    return dataset.descriptions == MULTISTACK_BANDS


def _align_measurement_band(src, band, template, src_crs):
    """Align one band with nearest-neighbor to preserve cell values."""
    source = src.read(band, masked=True).astype("float32").filled(np.nan)
    result = np.full(template.shape, np.nan, dtype=np.float32)
    reproject(
        source=source,
        destination=result,
        src_transform=src.transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=template.transform,
        dst_crs=template.crs,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    return result


def eligible_river_water(topology, grid, src_crs):
    """Require explicit wet cells outside mapped land and ocean.

    The caller intersects this with the morphology-based River domain, which
    excludes broad estuaries and admits only supported confined tidal channels."""
    from globato.coast_refine.water_domain import (
        LAND_CLASSES,
        WATER_CLASSES,
        topology_class_grids,
    )

    land, water, excluded = topology_class_grids(
        topology,
        grid.shape,
        grid.transform,
        src_crs,
        LAND_CLASSES,
        WATER_CLASSES,
        {"ocean"},
        reproject=True,
    )
    return water & ~(land | excluded)


def _valid_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr != float(WORKFLOW_NODATA))


def _mask_allowed(arr: np.ndarray, nodata: float | int | None = None) -> np.ndarray:
    """Return True where a measured-support mask explicitly allows support."""
    allowed = np.isfinite(arr) & (arr > 0)
    if nodata is not None:
        try:
            nd = float(nodata)
            if np.isfinite(nd):
                allowed &= arr != nd
        except (TypeError, ValueError):
            allowed &= arr != nodata
    return allowed


def _align_measured_support_mask(
    *,
    mask_path: Path,
    template_ds: rasterio.io.DatasetReader,
    logger: logging.Logger,
) -> np.ndarray:
    """Align a measured-support mask to the river solve grid.

    Finite, nonzero cells are measured support; zero/nodata cells are not.
    """
    mask_path = Path(mask_path).expanduser().resolve()
    if not mask_path.exists():
        raise FileNotFoundError(f"authoritative_measured_mask_missing: {mask_path}")
    dst = np.zeros((template_ds.height, template_ds.width), dtype=np.float32)
    with rasterio.open(mask_path) as mask_ds:
        if mask_ds.crs is None:
            raise ValueError(
                f"authoritative_measured_mask_invalid: input mask has no CRS: {mask_path}"
            )
        same_grid = (
            mask_ds.crs == template_ds.crs
            and mask_ds.transform == template_ds.transform
            and mask_ds.width == template_ds.width
            and mask_ds.height == template_ds.height
        )
        if same_grid:
            raw = mask_ds.read(1).astype(np.float32)
            raw[mask_ds.read_masks(1) == 0] = 0
        else:
            raw = dst
            with validity_preserving_source(mask_ds) as warp_source:
                reproject(
                    source=rasterio.band(warp_source, 1),
                    destination=raw,
                    src_transform=mask_ds.transform,
                    src_crs=mask_ds.crs,
                    src_nodata=warp_source.nodata,
                    dst_transform=template_ds.transform,
                    dst_crs=template_ds.crs,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
        allowed = _mask_allowed(raw, mask_ds.nodata)
    logger.info(
        "[AUTHORITATIVE][MEASURED_MASK] aligned measured support mask: support_cells=%d mask=%s",
        int(np.count_nonzero(allowed)),
        mask_path,
    )
    return allowed


def materialize_prepared_authoritative_measurements(
    *,
    measured_values: Path,
    template_path: Path,
    authoritative_out_path: Path,
    support_mask_out_path: Path,
    measured_mask: Path | str | None = None,
    bed_output: Path,
    bed_domain_mask: Path,
    connected_water_mask: Path | None = None,
    bed_osm_topology: Path | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """Align measurements for bank support and eligible bed observations."""
    logger = logger or logging.getLogger(__name__)
    measured_values = Path(measured_values).expanduser().resolve()
    measured_mask_path = (
        Path(measured_mask).expanduser().resolve()
        if measured_mask is not None and measured_mask != ""
        else None
    )
    if not measured_values.exists():
        raise FileNotFoundError(
            f"river_authoritative_measured_raster_missing: {measured_values}"
        )

    authoritative_out_path = Path(authoritative_out_path)
    support_mask_out_path = Path(support_mask_out_path)
    ensure_dir(authoritative_out_path.parent)
    ensure_dir(support_mask_out_path.parent)

    with (
        rasterio.open(template_path) as template_ds,
        rasterio.open(measured_values) as src_ds,
    ):
        if src_ds.crs is None:
            raise ValueError(
                f"river_authoritative_measured_raster_invalid: input grid has no CRS: {measured_values}"
            )
        if template_ds.crs is None:
            raise ValueError(
                f"river_authoritative_measured_raster_invalid: template grid has no CRS: {template_path}"
            )

        profile = template_ds.profile.copy()
        profile.update(
            dtype="float32",
            count=1,
            nodata=float(WORKFLOW_NODATA),
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )
        for key in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
            profile.pop(key, None)

        # Safeguard the incoming multi-stack to make sure it's not
        # still in it's fusion state.
        if (
            src_ds.descriptions == FUSION_BANDS
            or src_ds.tags().get("GLOBATO_DATATYPE") == FUSION_STATE_DATATYPE
        ):
            raise ValueError(
                "River authoritative measurements require finalized "
                "elevation values, not an accumulated FusionState"
            )

        native_stack = is_finalized_multistack(src_ds)
        _elevation_band = MULTISTACK_BAND_MAP["z"] if native_stack else 1
        # The vertical datum was verified at the input boundary. Align XY only.
        src_crs = (
            CRS.from_wkt(src_ds.crs.to_wkt()).to_2d() if native_stack else src_ds.crs
        )
        dst = np.full(
            (template_ds.height, template_ds.width),
            float(WORKFLOW_NODATA),
            dtype=np.float32,
        )
        with validity_preserving_source(src_ds) as warp_source:
            reproject(
                source=rasterio.band(warp_source, 1),
                destination=dst,
                src_transform=src_ds.transform,
                src_crs=src_crs,
                src_nodata=warp_source.nodata,
                dst_transform=template_ds.transform,
                dst_crs=template_ds.crs,
                dst_nodata=float(WORKFLOW_NODATA),
                resampling=Resampling.nearest,
            )

        raw_valid = _valid_mask(dst)
        if native_stack:
            count = _align_measurement_band(
                src_ds, MULTISTACK_BAND_MAP["count"], template_ds, src_crs
            )
            raw_valid &= np.isfinite(count) & (count > 0)
        if not np.any(raw_valid):
            raise ValueError(
                f"river_authoritative_measured_raster_empty_after_alignment: {measured_values}"
            )

        if measured_mask_path is not None:
            valid = raw_valid & _align_measured_support_mask(
                mask_path=measured_mask_path,
                template_ds=template_ds,
                logger=logger,
            )
        else:
            valid = raw_valid

        valid_count = int(np.count_nonzero(valid))
        if valid_count <= 0:
            if measured_mask_path is not None:
                raise ValueError(
                    "river_authoritative_measured_raster_empty_after_measured_mask: "
                    f"{measured_values} mask={measured_mask_path}"
                )
            raise ValueError(
                f"river_authoritative_measured_raster_empty_after_alignment: {measured_values}"
            )

        weight_band = None
        if native_stack:
            weight_band = MULTISTACK_BAND_MAP["weight"]
        elif src_ds.count >= 2 and src_ds.descriptions[1] == "model_weight":
            weight_band = 2

        weights = None
        if weight_band is not None:
            weights = _align_measurement_band(src_ds, weight_band, template_ds, src_crs)
            if np.any(valid & (~np.isfinite(weights) | (weights <= 0))):
                raise ValueError(
                    "river measured controls require positive model weights"
                )

        dst = np.where(valid, dst, float(WORKFLOW_NODATA)).astype(np.float32)
        authoritative_profile = profile.copy()
        authoritative_profile.update(count=2 if weights is not None else 1)
        with rasterio.open(authoritative_out_path, "w", **authoritative_profile) as ds:
            ds.write(dst, 1)
            if weights is not None:
                ds.write(np.where(valid, weights, WORKFLOW_NODATA), 2)
                ds.set_band_description(2, "model_weight")
            ds.update_tags(
                VALUE_SEMANTICS="absolute_elevation",
                VERTICAL_SEMANTICS="absolute_elevation",
                ELEVATION_ROLE="authoritative_measured_bed_elevation",
                AUTHORITATIVE="true",
            )

        # This separate view only supplies bed observations. Keep the existing
        # all-measurement view for bank WSE and preservation of measured cells.
        bed = np.ma.filled(src_ds.read(1, masked=True).astype("float32"), np.nan)
        donor_ok = _valid_mask(bed) & read_water_domain(bed_domain_mask, src_ds)
        if bed_osm_topology is not None:
            donor_ok &= eligible_river_water(bed_osm_topology, src_ds, src_crs)
        if connected_water_mask is not None:
            donor_ok &= read_water_domain(connected_water_mask, src_ds)
        if measured_mask_path is not None:
            donor_ok &= _align_measured_support_mask(
                mask_path=measured_mask_path, template_ds=src_ds, logger=logger
            )
        if native_stack:
            native_count = src_ds.read(MULTISTACK_BAND_MAP["count"], masked=True)
            donor_ok &= np.ma.filled(native_count > 0, False)
        if weight_band is not None:
            bed_weight = np.ma.filled(
                src_ds.read(weight_band, masked=True).astype("float32"), np.nan
            )
            donor_ok &= np.isfinite(bed_weight) & (bed_weight > 0)
            donors = np.stack((bed, bed_weight))
        else:
            donors = bed[None]
        donors[:, ~donor_ok] = np.nan

        bed_values = np.full(
            (len(donors), *template_ds.shape), np.nan, dtype=np.float32
        )
        reproject(
            donors,
            bed_values,
            src_transform=src_ds.transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=template_ds.transform,
            dst_crs=template_ds.crs,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        solve_ok = valid & read_water_domain(bed_domain_mask, template_ds)
        if connected_water_mask is not None:
            solve_ok &= read_water_domain(connected_water_mask, template_ds)
        solve_ok &= np.isfinite(bed_values).all(axis=0)
        bed_values[:, ~solve_ok] = WORKFLOW_NODATA
        bed_profile = profile.copy()
        bed_profile.update(count=len(bed_values))
        with rasterio.open(bed_output, "w", **bed_profile) as ds:
            ds.write(bed_values)
            if weight_band is not None:
                ds.set_band_description(2, "model_weight")

        mask_profile = profile.copy()
        mask_profile.update(dtype="uint8", nodata=0, count=1)
        with rasterio.open(support_mask_out_path, "w", **mask_profile) as ds:
            ds.write(valid.astype(np.uint8), 1)

    logger.info(
        "[AUTHORITATIVE][MEASURED] materialized: valid_cells=%d input=%s",
        valid_count,
        measured_values,
    )
