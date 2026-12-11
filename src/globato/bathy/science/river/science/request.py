"""Immutable river provider request built from application-prepared inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from globato.bathy.science.river.configuration import RiverConfig


@dataclass(frozen=True)
class RiverRunRequest:
    """All immutable inputs consumed by the river provider.

    Values cross the application/provider boundary directly.  There are no
    nested option/input containers: a river scientist can see every prepared
    input in this one record.
    """

    export_aoi: str
    run_id: str
    cache_root: Path
    derived_cache_root: Path
    canonical_seed_aoi: str | None
    working_srs: str
    working_vcrs_epsg: int
    output_root: Path
    river: RiverConfig
    measured_values: Path
    measured_mask: Path | None
    river_guidance_mask: Path | None
    estuary_transition_mask: Path | None
    source_permission_mask: Path
    canonical_source_domain: Any | None = None
    exclude_measured_from_source: bool = True
    source_connected_water_mask: Path | None = None
    bed_osm_topology: Path | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "cache_root",
            "derived_cache_root",
            "output_root",
            "measured_values",
            "measured_mask",
            "river_guidance_mask",
            "estuary_transition_mask",
            "source_permission_mask",
            "source_connected_water_mask",
            "bed_osm_topology",
        ):
            value = getattr(self, field_name)
            if value is None:
                continue
            path = Path(value).expanduser().resolve()
            object.__setattr__(self, field_name, path)

        required = ["measured_values", "source_permission_mask"]
        for field_name in required:
            if getattr(self, field_name) is None:
                raise ValueError(f"river_prepared_input_required:{field_name}")
            path = Path(getattr(self, field_name))
            if not path.is_file():
                raise FileNotFoundError(
                    f"river_prepared_input_missing:{field_name}:{path}"
                )
