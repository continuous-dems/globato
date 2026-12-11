"""Settings used by the prepared River model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RiverConfig:
    active_raster_halo_km: float = 1.0
    anchor_density_radius_m: float = 200.0
    scaffold_transition_m: float = 800.0
