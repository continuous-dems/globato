"""Small fail-closed raster vertical-reference contract.

The composer does not transform datums.  It only verifies that provider-owned
rasters already share one explicit elevation reference before combining values.
This keeps transformation ownership outside composition and makes future
Transformez/Globato integration straightforward.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import rasterio
from pyproj import CRS

RASTER_VERTICAL_REFERENCE_CONTRACT = "RasterVerticalReference/v1"

_REQUIRED_TAGS = (
    "VALUE_TYPE",
    "UNITS",
    "SIGN_CONVENTION",
    "VERTICAL_SEMANTICS",
    "VERTICAL_DATUM",
    "VERTICAL_DATUM_EPSG",
    "VERTICAL_REFERENCE_CONTRACT",
)


class VerticalReferenceError(RuntimeError):
    """Raised when a raster cannot prove an explicit compatible datum."""


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_units(value: Any) -> str:
    text = _normalize_text(value).lower()
    if text in {"m", "meter", "meters", "metre", "metres"}:
        return "meters"
    return text


def _normalize_epsg(value: Any) -> str:
    text = _normalize_text(value).lower().replace("epsg:", "")
    return text


def datum_name_for_epsg(epsg: int | str) -> str:
    code = _normalize_epsg(epsg)
    return {"5703": "NAVD88", "5714": "MSL"}.get(code, f"EPSG:{code}")


@dataclass(frozen=True)
class RasterVerticalReference:
    value_type: str
    units: str
    sign_convention: str
    vertical_semantics: str
    vertical_datum: str
    vertical_datum_epsg: str
    contract_version: str = RASTER_VERTICAL_REFERENCE_CONTRACT

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def to_tags(self, *, role: str | None = None) -> dict[str, str]:
        tags = {
            "VALUE_TYPE": self.value_type,
            "UNITS": self.units,
            "SIGN_CONVENTION": self.sign_convention,
            "VERTICAL_SEMANTICS": self.vertical_semantics,
            "VERTICAL_DATUM": self.vertical_datum,
            "VERTICAL_DATUM_EPSG": self.vertical_datum_epsg,
            "VERTICAL_REFERENCE_CONTRACT": self.contract_version,
        }
        if role:
            tags["ROLE"] = str(role)
        return tags


def elevation_vertical_reference(
    *, datum: str, datum_epsg: int | str
) -> RasterVerticalReference:
    return RasterVerticalReference(
        value_type="elevation",
        units="meters",
        sign_convention="relative_to_datum",
        vertical_semantics="absolute_elevation",
        vertical_datum=_normalize_text(datum),
        vertical_datum_epsg=_normalize_epsg(datum_epsg),
    )


def read_raster_vertical_reference(
    path: Path | str, *, allow_compound_crs: bool = False
) -> RasterVerticalReference:
    """Read explicit elevation tags or, for a recognized stack, a height CRS."""
    raster_path = Path(path)
    if not raster_path.is_file():
        raise VerticalReferenceError(f"vertical_reference_raster_missing:{raster_path}")
    with rasterio.open(raster_path) as dataset:
        tags = dict(dataset.tags() or {})
        vertical = None
        if allow_compound_crs and dataset.crs is not None:
            crs = CRS.from_wkt(dataset.crs.to_wkt())
            vertical = next(
                (part for part in crs.sub_crs_list if part.is_vertical), None
            )
    if vertical is not None:
        epsg = vertical.to_epsg()
        axis = vertical.axis_info[0]
        if epsg is None or axis.direction != "up" or axis.unit_conversion_factor != 1.0:
            raise VerticalReferenceError(
                f"Expected a recognized metre-height CRS: {raster_path}"
            )
        if not set(tags).intersection(_REQUIRED_TAGS):
            return elevation_vertical_reference(datum=vertical.name, datum_epsg=epsg)
        if tags.get("VERTICAL_DATUM_EPSG") != str(epsg):
            raise VerticalReferenceError(
                f"Vertical datum tags conflict with the CRS: {raster_path}"
            )
    missing = [key for key in _REQUIRED_TAGS if not _normalize_text(tags.get(key))]
    if missing:
        raise VerticalReferenceError(
            "vertical_reference_tags_missing:"
            f"path={raster_path}:tags={','.join(missing)}"
        )
    reference = RasterVerticalReference(
        value_type=_normalize_text(tags["VALUE_TYPE"]).lower(),
        units=_normalize_units(tags["UNITS"]),
        sign_convention=_normalize_text(tags["SIGN_CONVENTION"]).lower(),
        vertical_semantics=_normalize_text(tags["VERTICAL_SEMANTICS"]).lower(),
        vertical_datum=_normalize_text(tags["VERTICAL_DATUM"]),
        vertical_datum_epsg=_normalize_epsg(tags["VERTICAL_DATUM_EPSG"]),
    )
    errors: list[str] = []
    if reference.value_type != "elevation":
        errors.append(f"VALUE_TYPE={reference.value_type}")
    if reference.units != "meters":
        errors.append(f"UNITS={reference.units}")
    if reference.sign_convention != "relative_to_datum":
        errors.append(f"SIGN_CONVENTION={reference.sign_convention}")
    if reference.vertical_semantics != "absolute_elevation":
        errors.append(f"VERTICAL_SEMANTICS={reference.vertical_semantics}")
    if not reference.vertical_datum_epsg.isdigit():
        errors.append(f"VERTICAL_DATUM_EPSG={reference.vertical_datum_epsg}")
    contract_tag = _normalize_text(tags.get("VERTICAL_REFERENCE_CONTRACT"))
    if contract_tag != RASTER_VERTICAL_REFERENCE_CONTRACT:
        errors.append(f"VERTICAL_REFERENCE_CONTRACT={contract_tag}")
    if errors:
        raise VerticalReferenceError(
            "vertical_reference_contract_invalid:"
            f"path={raster_path}:" + ",".join(errors)
        )
    return reference


def assert_compatible_vertical_references(
    references: Mapping[str, RasterVerticalReference],
) -> RasterVerticalReference:
    if not references:
        raise VerticalReferenceError("vertical_reference_contract_empty")
    first_name, first = next(iter(references.items()))
    mismatches: list[str] = []
    for name, current in references.items():
        for field in (
            "value_type",
            "units",
            "sign_convention",
            "vertical_semantics",
            "vertical_datum_epsg",
        ):
            if getattr(current, field) != getattr(first, field):
                mismatches.append(
                    f"{field}:{first_name}={getattr(first, field)}:{name}={getattr(current, field)}"
                )
    if mismatches:
        raise VerticalReferenceError(
            "vertical_reference_mismatch:" + ";".join(mismatches)
        )
    return first


def ensure_raster_elevation_vertical_reference(
    path: Path | str,
    *,
    datum_epsg: int | str,
    role: str,
    extra_tags: Mapping[str, Any] | None = None,
) -> RasterVerticalReference:
    """Attach or validate the current vertical contract on a workflow raster.

    Newly created rasters may not retain metadata through external raster
    operations, so publication writes the explicit workflow vertical CRS.
    A complete but incompatible contract is never overwritten and fails closed.
    """
    raster_path = Path(path)
    expected = elevation_vertical_reference(
        datum=datum_name_for_epsg(datum_epsg),
        datum_epsg=datum_epsg,
    )
    if not raster_path.is_file():
        raise VerticalReferenceError(f"vertical_reference_raster_missing:{raster_path}")
    with rasterio.open(raster_path) as dataset:
        tags = dict(dataset.tags() or {})
    complete = all(_normalize_text(tags.get(key)) for key in _REQUIRED_TAGS)
    if complete:
        existing = read_raster_vertical_reference(raster_path)
        assert_compatible_vertical_references(
            {"expected": expected, "existing": existing}
        )
        return existing
    # An incomplete contract is not permission to overwrite contradictory
    # semantics. External tools may drop some tags while retaining the datum
    # or units; completing those tags must never relabel feet/depth/MSL as
    # metre-based absolute NAVD88 elevation without a transformation.
    normalizers = {
        "VALUE_TYPE": lambda value: _normalize_text(value).lower(),
        "UNITS": _normalize_units,
        "SIGN_CONVENTION": lambda value: _normalize_text(value).lower(),
        "VERTICAL_SEMANTICS": lambda value: _normalize_text(value).lower(),
        "VERTICAL_DATUM_EPSG": _normalize_epsg,
        "VERTICAL_REFERENCE_CONTRACT": _normalize_text,
    }
    expected_tags = expected.to_tags()
    conflicts = [
        key
        for key, normalize in normalizers.items()
        if _normalize_text(tags.get(key))
        and normalize(tags[key]) != normalize(expected_tags[key])
    ]
    declared_name = _normalize_text(tags.get("VERTICAL_DATUM")).casefold()
    if declared_name and declared_name not in {
        expected.vertical_datum.casefold(),
        f"epsg:{expected.vertical_datum_epsg}",
    }:
        conflicts.append("VERTICAL_DATUM")
    if conflicts:
        raise VerticalReferenceError(
            "vertical_reference_partial_contract_mismatch:"
            f"path={raster_path}:tags={','.join(conflicts)}"
        )
    upgrade_tags = dict(extra_tags or {})
    upgrade_tags.update(
        {
            "VERTICAL_REFERENCE_PUBLICATION": "workflow_vertical_contract_written_from_working_vcrs",
        }
    )
    write_raster_vertical_reference(
        raster_path,
        expected,
        role=role,
        extra_tags=upgrade_tags,
    )
    return read_raster_vertical_reference(raster_path)


def write_raster_vertical_reference(
    path: Path | str,
    reference: RasterVerticalReference,
    *,
    role: str | None = None,
    extra_tags: Mapping[str, Any] | None = None,
) -> None:
    tags = reference.to_tags(role=role)
    for key, value in dict(extra_tags or {}).items():
        if value is not None:
            tags[str(key)] = str(value)
    with rasterio.open(Path(path), "r+") as dataset:
        dataset.update_tags(0, **tags)
