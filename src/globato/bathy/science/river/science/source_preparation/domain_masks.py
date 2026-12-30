"""Prepare local River eligibility from classified OSM water and NHD channels."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

from fetchez.utils import atomic_output
import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_POLYGON_LAYER,
)
from globato.bathy.science.river.science.estuary import automatic_estuary_masks
from globato.bathy.science.river.science.surface_corridor import (
    corridor_components_touched_by,
)
from globato.bathy.science.shared.coastal_domain import read_water_domain
from globato.bathy.science.shared.spatial import (
    align_bounds_outward,
    require_aoi_wesn,
    require_projected_metre_crs,
)
from globato.coast_refine.water_domain import (
    LAND_CLASSES,
    WATER_CLASSES,
    topology_class_grids,
)

if TYPE_CHECKING:
    from globato.bathy.science.river.science.source_preparation.source_bundle import (
        CanonicalSourceDomain,
    )

log = logging.getLogger(__name__)

DOMAIN_MASK_FILES = {
    "connected_water_mask": "osm_connected_water.tif",
    "marine_water_mask": "marine_water.tif",
    "river_domain_mask": "river_domain.tif",
    "estuary_clip_mask": "estuary_clip_mask.tif",
    "estuary_transition_mask": "estuary_transition_mask.tif",
}


def _write_binary_mask(
    path: Path | str,
    mask: np.ndarray,
    profile: dict[str, Any],
    *,
    nodata: int | None = 0,
) -> Path:
    """Write a single-band uint8 mask with a consistent GeoTIFF profile."""

    output = Path(path)
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff", dtype="uint8", count=1, nodata=nodata, compress="deflate"
    )
    if (
        int(out_profile.get("width", 0)) >= 16
        and int(out_profile.get("height", 0)) >= 16
    ):
        out_profile.update(tiled=True, blockxsize=256, blockysize=256)
    else:
        out_profile.update(tiled=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(output) as temporary:
        with rasterio.open(temporary, "w", **out_profile) as dst:
            dst.write(np.asarray(mask, dtype="uint8"), 1)
    return output


def _write_osm_water(
    topology, aoi, resolution, margin_cells, *, polygons, connected, marine
):
    """Keep explicit water components associated with the selected river.

    A coastal connection requires the same four-connected wet component to
    touch both NHD channel and OSM ocean. An unrelated ocean polygon does not
    disqualify an inland channel. Neither land nor unknown cells bridge gaps.
    """
    west, east, south, north = require_aoi_wesn(aoi)
    margin = margin_cells * resolution
    transform = from_origin(west - margin, north + margin, resolution, resolution)
    width = math.floor((east - west) / resolution + 2 * margin_cells + 0.5)
    height = math.floor((north - south) / resolution + 2 * margin_cells + 0.5)
    if width <= 0 or height <= 0:
        raise ValueError("OSM grid is empty; use a finer increment")
    # Preserve the native geographic grid, including the historical NAD83
    # barrier and the WGS84 topology emitted by osm_landmask.
    source_crs = pyogrio.read_info(topology)["crs"]
    if source_crs is None:
        raise ValueError("OSM topology requires a geographic CRS")
    crs = rasterio.crs.CRS.from_user_input(source_crs)
    if crs.to_epsg() not in (4269, 4326):
        raise ValueError("OSM topology requires EPSG:4269 or EPSG:4326")
    land, water, ocean = topology_class_grids(
        topology,
        (height, width),
        transform,
        crs,
        LAND_CLASSES,
        WATER_CLASSES,
        {"ocean"},
    )
    overlap = int(np.count_nonzero(land & water))
    unknown = int(np.count_nonzero(~(land | water)))
    water &= ~land
    channel = rasterize(
        polygons.to_crs(crs).geometry,
        out_shape=(height, width),
        transform=transform,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)
    channel_water, _ = corridor_components_touched_by(water, channel)
    ocean_connected_water, _ = corridor_components_touched_by(water, ocean & water)
    coastal_water = channel_water & ocean_connected_water
    is_coastal = bool(np.any(coastal_water))
    connected_water = coastal_water if is_coastal else channel_water
    ocean_seed = ocean & connected_water
    log.info(
        "[RIVER][OSM_DOMAIN] mode=%s overlap_excluded=%d unknown_excluded=%d "
        "connected_water=%d ocean_seed=%d",
        "coastal" if is_coastal else "inland",
        overlap,
        unknown,
        int(connected_water.sum()),
        int(ocean_seed.sum()),
    )
    if not np.any(connected_water):
        raise ValueError("No explicitly wet water component touches the NHD channel")
    profile = dict(width=width, height=height, crs=crs, transform=transform)
    _write_binary_mask(marine, ocean_seed, profile, nodata=None)
    _write_binary_mask(connected, connected_water, profile, nodata=None)


def build_river_domain_masks(
    domain: CanonicalSourceDomain,
    *,
    source_aoi: str,
    topology: Path,
    osm_resolution: float,
    osm_margin_cells: int,
    output: Path,
    refine: bool,
) -> tuple[CanonicalSourceDomain, dict[str, Path]]:
    """Generate River eligibility and estuary masks without changing the solver."""
    paths = {key: output / name for key, name in DOMAIN_MASK_FILES.items()}
    network = domain.canonical.canonical_network_gpkg
    polygons = gpd.read_file(network, layer=RIVER_CANONICAL_POLYGON_LAYER)
    polygons = polygons.loc[polygons.geometry.notna() & ~polygons.geometry.is_empty]
    if polygons.empty or polygons.crs is None:
        raise ValueError(
            "The canonical River network has no georeferenced channel polygons"
        )
    _write_osm_water(
        topology,
        source_aoi,
        osm_resolution,
        osm_margin_cells,
        polygons=polygons,
        connected=paths["connected_water_mask"],
        marine=paths["marine_water_mask"],
    )

    if refine:
        from .channel_geometry import refine_domain

        domain = refine_domain(domain, paths["connected_water_mask"], output)
        if network != domain.canonical.canonical_network_gpkg:
            network = domain.canonical.canonical_network_gpkg
            polygons = gpd.read_file(network, layer=RIVER_CANONICAL_POLYGON_LAYER)

    resolution = domain.target_resolution_m
    crs = require_projected_metre_crs(domain.projected_crs)
    west, east, south, north = require_aoi_wesn(source_aoi)
    # Retain densified geographic bounds: projecting only four corners can
    # truncate the channel when a projected edge curves between corners.
    bounds = Transformer.from_crs(4326, crs, always_xy=True).transform_bounds(
        west, south, east, north
    )
    left, bottom, right, top = align_bounds_outward(bounds, resolution)
    width = int(round((right - left) / resolution))
    height = int(round((top - bottom) / resolution))
    transform = from_origin(left, top, resolution, resolution)
    if str(polygons.crs) != str(crs):
        polygons = polygons.to_crs(crs)
    channel = rasterize(
        polygons.geometry,
        out_shape=(height, width),
        transform=transform,
        all_touched=True,
        dtype="uint8",
    )
    if not np.any(channel):
        raise ValueError("The canonical River domain has no cells on the working grid")
    profile = dict(width=width, height=height, crs=crs, transform=transform)
    # Use the same binary water-mask reader as River publication. It aligns
    # explicit 0/1 values without an intermediate projected raster on disk.
    with rasterio.io.MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            dtype="uint8",
            count=1,
            width=width,
            height=height,
            crs=crs,
            transform=transform,
        ) as dataset:
            connected = read_water_domain(paths["connected_water_mask"], dataset)
            marine = read_water_domain(paths["marine_water_mask"], dataset)

    # Evaluate width on the complete NHD channel, before applying OSM water.
    channel = channel.astype(bool)
    # Mapped estuary is coastal evidence, not an unconditional cutoff.
    # Ocean remains excluded independently of channel morphology.
    explicit_estuary, explicit_ocean = topology_class_grids(
        topology,
        (height, width),
        transform,
        crs,
        {"estuary"},
        {"ocean"},
        reproject=True,
    )
    mapped_estuary = explicit_estuary & connected & channel
    estuary, transition = automatic_estuary_masks(
        channel,
        network,
        transform=transform,
        target_crs=crs,
        outlet_seed=marine,
        mapped_estuary=mapped_estuary,
    )
    if not np.any(estuary | mapped_estuary):
        with rasterio.open(paths["marine_water_mask"]) as ocean_ds:
            if np.any(ocean_ds.read(1)):
                raise ValueError(
                    "River coastal domain has no confirmed inland boundary; supply prepared inland masks"
                )
    marine |= explicit_ocean
    transition &= ~(estuary | marine)
    eligible = channel & connected & ~(estuary | marine)
    if not np.any(eligible):
        raise ValueError(
            "No explicitly wet cells remain in the River domain "
            f"(channel={int(channel.sum())}, aligned_water={int(connected.sum())}, "
            f"aligned_ocean={int(marine.sum())}, estuary={int(estuary.sum())})"
        )
    _write_binary_mask(paths["river_domain_mask"], eligible, profile, nodata=None)
    _write_binary_mask(paths["estuary_clip_mask"], estuary, profile)
    _write_binary_mask(paths["estuary_transition_mask"], transition, profile)
    return domain, paths
