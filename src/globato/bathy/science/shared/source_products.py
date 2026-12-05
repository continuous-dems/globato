"""Publish self-contained absolute elevation sources and exact valid support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from globato.bathy.science.shared.coastal_domain import read_water_domain
from globato.bathy.science.shared.files import write_json
from globato.utils import sha256_file
from globato.bathy.science.shared.identity import (
    canonical_fingerprint,
    stable_raster_data_identity,
)
from globato.bathy.science.shared.raster.vertical_reference import (
    read_raster_vertical_reference,
)

SOURCE_PRODUCT_SCHEMA = "BathyElevationSource/v1"


@dataclass(frozen=True, kw_only=True)
class ElevationSource:
    provider: str
    elevation: Path
    support: Path
    record: Path
    pixel_count: int
    identity: str

    def __post_init__(self):
        if self.provider not in {"sdb", "river"} or self.pixel_count <= 0:
            raise ValueError("accepted_source_requires_provider_and_positive_support")
        for name in ("elevation", "support", "record"):
            path = Path(getattr(self, name)).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"accepted_source_missing:{name}:{path}")
            object.__setattr__(self, name, path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "elevation": str(self.elevation),
            "support": str(self.support),
            "record": str(self.record),
            "pixel_count": self.pixel_count,
            "identity": self.identity,
        }


def _mask_on_grid(path: Path, reference, *, exclude: bool) -> np.ndarray:
    """Include only permitted cells; exclude any overlapping protected source cell."""
    with rasterio.open(path) as src:
        if src.count != 1 or src.crs is None:
            raise ValueError(f"source_mask_requires_one_band_and_crs:{path}")
        values = src.read(1)
        valid = (src.read_masks(1) > 0) & np.isfinite(values)
        if np.any(valid & ~np.isin(values, [0, 1])):
            raise ValueError(f"source_mask_must_be_binary:{path}")
        # Zero is a real false value during aggregation, including masked cells.
        values = (valid & (values == 1)).astype("uint8")
        dest = np.full(reference.shape, 255, dtype="uint8")
        reproject(
            values,
            dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            src_nodata=None,
            dst_nodata=255,
            resampling=Resampling.max if exclude else Resampling.min,
        )
    return dest == 1


def publish_elevation_source(
    *,
    provider: str,
    elevation: Path,
    support: Path,
    protected: Path | None,
    permission: Path,
    destination: Path,
    evidence: Mapping[str, Any],
    connected_water: Path | None = None,
) -> ElevationSource | None:
    """Normalize a scientifically accepted raster; do not infer its acceptance.

    Provider owners must establish applicability before calling this function.
    Native cells are retained unchanged; this writer never interpolates elevation.
    """
    if provider not in {"sdb", "river"}:
        raise ValueError("unsupported_elevation_source_provider")
    paths = {
        "elevation": Path(elevation),
        "support": Path(support),
        "permission": Path(permission),
    }
    if protected is not None:
        paths["protected"] = Path(protected)
    if connected_water is not None:
        paths["connected_water"] = Path(connected_water)
    reference = read_raster_vertical_reference(elevation)
    identities = {key: stable_raster_data_identity(path) for key, path in paths.items()}
    identity = canonical_fingerprint(
        {
            "schema": SOURCE_PRODUCT_SCHEMA,
            "provider": provider,
            "inputs": identities,
            "reference": reference.to_dict(),
            "evidence": dict(evidence),
            "mask_policy": "include_min_exclude_max_v1",
        }
    )
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"{provider}_source_{identity[:16]}.tif"
    mask_path = root / f"{provider}_support_{identity[:16]}.tif"
    record = root / f"{provider}_source.json"
    if any(path.exists() for path in (output, mask_path, record)):
        raise FileExistsError(f"source_publication_requires_fresh_destination:{root}")
    with rasterio.open(elevation) as src:
        if src.count != 1 or src.crs is None:
            raise ValueError("elevation_source_requires_one_band_and_crs")
        valid = _mask_on_grid(support, src, exclude=False)
        valid &= _mask_on_grid(permission, src, exclude=False)
        if connected_water is not None:
            # Align directly to the export grid so a second grid shift cannot
            # bring channel pixels across the original connected-water boundary.
            valid &= read_water_domain(connected_water, src)
        if protected is not None:
            valid &= ~_mask_on_grid(protected, src, exclude=True)
        if src.scales != (1.0,) or src.offsets != (0.0,):
            raise ValueError("source_elevation_requires_unscaled_physical_values")
        source_dtype = src.dtypes[0]
        output_dtype = (
            source_dtype if source_dtype in {"float32", "float64"} else "float64"
        )
        values = src.read(1).astype(output_dtype)
        valid &= (src.read_masks(1) > 0) & np.isfinite(values)
        if src.nodata is not None:
            valid &= values != src.nodata
        count = int(valid.sum())
        if count == 0:
            return None
        profile = src.profile.copy()
        for key in ("blockxsize", "blockysize"):
            profile.pop(key, None)
        profile.update(
            driver="GTiff",
            dtype=output_dtype,
            count=1,
            nodata=-9999.0,
            compress="deflate",
            tiled=False,
        )
        values[~valid] = -9999.0
        tags = src.tags()
    temporary = output.with_suffix(".partial.tif")
    mask_tmp = mask_path.with_suffix(".partial.tif")
    try:
        with rasterio.open(temporary, "w", **profile) as dst:
            dst.write(values, 1)
            dst.update_tags(0, **tags)
            dst.update_tags(
                ROLE="modeled_bed_elevation",
                AUTHORITATIVE="false",
                SOURCE_PRODUCT_IDENTITY=identity,
            )
        profile.update(dtype="uint8", nodata=0)
        with rasterio.open(mask_tmp, "w", **profile) as dst:
            dst.write(valid.astype("uint8"), 1)
            dst.update_tags(
                ROLE="accepted_modeled_source_support", SOURCE_PRODUCT_IDENTITY=identity
            )
        # Include sidecar validity in identity and reject sources changing mid-write.
        if any(
            stable_raster_data_identity(path) != identities[key]
            for key, path in paths.items()
        ):
            raise RuntimeError("source_input_changed_during_publication")
        temporary.replace(output)
        mask_tmp.replace(mask_path)
        write_json(
            record,
            {
                "schema": SOURCE_PRODUCT_SCHEMA,
                "status": "ready",
                "provider": provider,
                "role": "modeled_bed_elevation",
                "authoritative": False,
                "identity": identity,
                "elevation": output.name,
                "support": mask_path.name,
                "pixel_count": count,
                "elevation_sha256": sha256_file(output),
                "support_sha256": sha256_file(mask_path),
                "vertical_reference": reference.to_dict(),
                "grid": {
                    "crs": profile["crs"].to_string(),
                    "transform": list(profile["transform"])[:6],
                    "width": profile["width"],
                    "height": profile["height"],
                },
                "inputs": identities,
                "evidence": dict(evidence),
                "quality_note": "Modeled source; confidence is advisory, not a calibrated probability.",
                "mask_policy": "native elevation; inclusion=min, protection/overlap exclusion=max",
            },
        )
    except Exception:
        for path in (temporary, mask_tmp, output, mask_path, record):
            path.unlink(missing_ok=True)
        raise
    return ElevationSource(
        provider=provider,
        elevation=output,
        support=mask_path,
        record=record,
        pixel_count=count,
        identity=identity,
    )
