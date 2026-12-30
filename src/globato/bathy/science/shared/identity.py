"""Stable scientific, artifact, and release identities.

Identity is centralized here so package layout, source mtimes, documentation,
and output locations cannot accidentally become scientific cache inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from fetchez.utils.identity import canonical_json

from globato.utils import sha256_file


@dataclass(frozen=True, order=True)
class ScientificAlgorithmIdentity:
    name: str
    version: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("algorithm_identity_requires_name_and_version")

    @property
    def token(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"name": self.name, "version": self.version},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "token": self.token,
            "fingerprint": self.fingerprint,
        }


RIVER_CANONICAL_DOMAIN = ScientificAlgorithmIdentity("river.canonical_domain", "17")
RIVER_SCIENTIFIC_PRODUCTS = ScientificAlgorithmIdentity(
    "river.scientific_products", "64-cross-channel-taper-3"
)


def stable_file_content_identity(path: str | Path) -> Dict[str, Any]:
    """Return a path-independent raw-file identity."""
    p = Path(path)
    try:
        st = p.stat()
        return {"kind": "file", "size": int(st.st_size), "sha256": sha256_file(p)}
    except OSError:
        return {"kind": "file", "missing": True}


def _iter_fixed_row_windows(width: int, height: int, *, rows_per_chunk: int = 512):
    """Yield deterministic row-major windows independent of raster tiling."""
    try:
        from rasterio.windows import Window
    except Exception:  # pragma: no cover - rasterio is already imported by callers
        return
    for row_off in range(0, int(height), int(rows_per_chunk)):
        nrows = min(int(rows_per_chunk), int(height) - int(row_off))
        yield Window(0, int(row_off), int(width), int(nrows))


def _explicit_validity_identity(dataset) -> str | None:
    """Hash explicit band/dataset masks without reinterpreting mask classes.

    Numeric mask identities intentionally ignore nodata metadata. An explicit
    GDAL validity mask is different: it can exclude finite, nonzero source cells
    without changing their stored values, and must invalidate cached science.
    """
    from rasterio.enums import MaskFlags
    import numpy as np

    digest = hashlib.sha256()
    present = False
    for index, flags in enumerate(dataset.mask_flag_enums, 1):
        if not set(flags).intersection({MaskFlags.per_dataset, MaskFlags.alpha}):
            continue
        present = True
        digest.update(f"band:{index}".encode("utf-8"))
        for window in _iter_fixed_row_windows(dataset.width, dataset.height):
            valid = dataset.read_masks(index, window=window) > 0
            digest.update(np.ascontiguousarray(valid).tobytes(order="C"))
    return digest.hexdigest() if present else None


def stable_raster_data_identity(
    path: str | Path, *, include_grid: bool = True
) -> Dict[str, Any]:
    """Return a path-independent raster grid + band-data identity.

    Use this for science/source rasters where data type and nodata are part of
    the exact source contract.  For binary or class masks, prefer
    :func:`stable_raster_mask_identity` so cache identity is not invalidated by
    harmless GeoTIFF metadata differences between equivalent materializations.
    """
    try:
        import rasterio
        import numpy as np

        with rasterio.open(path) as ds:
            h = hashlib.sha256()
            for bidx in range(1, ds.count + 1):
                h.update(f"band:{bidx}".encode("utf-8"))
                for window in _iter_fixed_row_windows(ds.width, ds.height):
                    arr = ds.read(bidx, window=window, masked=False)
                    arr = np.ascontiguousarray(arr)
                    h.update(str(arr.dtype).encode("utf-8"))
                    h.update(arr.tobytes(order="C"))
            explicit_validity = _explicit_validity_identity(ds)
            tr = ds.transform
            raw_nodata = ds.nodata

            # A NaN sentinel must compare equal in independently read receipts.
            nodata: float | str | None = (
                "NaN" if raw_nodata is not None and np.isnan(raw_nodata) else raw_nodata
            )
            grid = {
                "crs": ds.crs.to_string() if ds.crs else None,
                "transform": [
                    float(tr.a),
                    float(tr.b),
                    float(tr.c),
                    float(tr.d),
                    float(tr.e),
                    float(tr.f),
                ],
                "width": int(ds.width),
                "height": int(ds.height),
                "count": int(ds.count),
                "dtypes": [str(dt) for dt in ds.dtypes],
                "nodata": nodata,
            }
        out: Dict[str, Any] = {"kind": "raster_data", "data_sha256": h.hexdigest()}
        if explicit_validity is not None:
            out["valid_mask_sha256"] = explicit_validity
        if include_grid:
            out["grid"] = grid
        return out
    except Exception:
        out = stable_file_content_identity(path)
        out["kind"] = "raster_data_fallback_file"
        return out


def stable_raster_mask_identity(
    path: str | Path, *, include_grid: bool = True
) -> Dict[str, Any]:
    """Return a path-independent identity for mask/class rasters.

    The same mask can be copied or rewritten into run folders with different
    GeoTIFF container bytes, dtypes, compression, tiling, or nodata metadata.
    Those differences must not invalidate reusable mask-derived caches.  This
    identity hashes the numeric pixel values on the raster grid and deliberately
    ignores path, mtime, dtype, nodata, compression, and block layout.
    """
    try:
        import rasterio
        import numpy as np

        with rasterio.open(path) as ds:
            h = hashlib.sha256()
            for bidx in range(1, ds.count + 1):
                h.update(f"band:{bidx}".encode("utf-8"))
                for window in _iter_fixed_row_windows(ds.width, ds.height):
                    arr = ds.read(bidx, window=window, masked=False)
                    norm = np.asarray(arr, dtype="float32")
                    norm = np.where(np.isnan(norm), np.float32(-3.4028235e38), norm)
                    norm = np.ascontiguousarray(norm)
                    h.update(norm.tobytes(order="C"))
            explicit_validity = _explicit_validity_identity(ds)
            tr = ds.transform
            grid = {
                "crs": ds.crs.to_string() if ds.crs else None,
                "transform": [
                    float(tr.a),
                    float(tr.b),
                    float(tr.c),
                    float(tr.d),
                    float(tr.e),
                    float(tr.f),
                ],
                "width": int(ds.width),
                "height": int(ds.height),
                "count": int(ds.count),
            }
        out: Dict[str, Any] = {"kind": "raster_mask", "data_sha256": h.hexdigest()}
        if explicit_validity is not None:
            out["valid_mask_sha256"] = explicit_validity
        if include_grid:
            out["grid"] = grid
        return out
    except Exception:
        out = stable_file_content_identity(path)
        out["kind"] = "raster_mask_fallback_file"
        return out


SCIENCE_TAG_KEYS = (
    "VALUE_TYPE",
    "UNITS",
    "SIGN_CONVENTION",
    "VERTICAL_REFERENCE_CONTRACT",
    "VALUE_SEMANTICS",
    "VERTICAL_SEMANTICS",
    "ELEVATION_ROLE",
    "VERTICAL_REFERENCE",
    "VERTICAL_DATUM",
    "VERTICAL_DATUM_EPSG",
    "SUPPORT_RULE",
    "SUPPORT_VALUE_SOURCE",
    "AUTHORITATIVE_SOURCE_ROLE",
    "AUTHORITATIVE_MEASURED_SUPPORT",
    "MEASURED_SUPPORT_RULE",
)


def stable_raster_science_tags_identity(
    path: str | Path, *, tag_keys: tuple[str, ...] = SCIENCE_TAG_KEYS
) -> Dict[str, Any]:
    """Return selected raster tags that affect scientific interpretation.

    This deliberately ignores ordinary GeoTIFF/container metadata while keeping
    value semantics, vertical semantics, and authoritative-support role tags in
    cache identity for products where the same pixels can mean different things.
    """
    try:
        import rasterio

        wanted = {str(k).upper() for k in tag_keys}
        with rasterio.open(path) as ds:
            dataset_tags = {
                str(k).upper(): str(v)
                for k, v in ds.tags().items()
                if str(k).upper() in wanted
            }
            band_tags: dict[str, dict[str, str]] = {}
            for bidx in range(1, ds.count + 1):
                tags = {
                    str(k).upper(): str(v)
                    for k, v in ds.tags(bidx).items()
                    if str(k).upper() in wanted
                }
                if tags:
                    band_tags[str(bidx)] = tags
        return {
            "kind": "raster_science_tags",
            "dataset_tags": dataset_tags,
            "band_tags": band_tags,
        }
    except Exception:
        return {"kind": "raster_science_tags", "unknown": True}


def stable_raster_mask_science_identity(
    path: str | Path, *, include_grid: bool = True
) -> Dict[str, Any]:
    """Return a path-independent mask identity plus science-relevant tags."""
    return {
        "kind": "raster_mask_science",
        "mask": stable_raster_mask_identity(path, include_grid=include_grid),
        "science_tags": stable_raster_science_tags_identity(path),
    }


def stable_raster_data_science_identity(
    path: str | Path, *, include_grid: bool = True
) -> Dict[str, Any]:
    """Return a path-independent raster-data identity plus science-relevant tags."""
    return {
        "kind": "raster_data_science",
        "data": stable_raster_data_identity(path, include_grid=include_grid),
        "science_tags": stable_raster_science_tags_identity(path),
    }


def canonical_fingerprint(payload: Any) -> str:
    """Return a stable SHA-256 fingerprint for a JSON-compatible payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
