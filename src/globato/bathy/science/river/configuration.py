"""Settings used by the prepared River model."""

from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class RiverConfig:
    active_raster_halo_km: float = 1.0
    anchor_density_radius_m: float = 200.0
    scaffold_transition_m: float = 800.0
    depth: float = 1.0
    depth_mode: Literal["auto", "fixed", "measured"] = "auto"

    def __post_init__(self) -> None:
        if self.depth_mode not in ("auto", "fixed", "measured"):
            raise ValueError("depth_mode must be auto, fixed, or measured")
        depth = self.depth
        if (
            isinstance(depth, bool)
            or not isinstance(depth, (int, float))
            or not math.isfinite(depth)
            or not 0.10 <= depth <= 50.0
        ):
            raise ValueError("depth must be between 0.10 and 50 m")
