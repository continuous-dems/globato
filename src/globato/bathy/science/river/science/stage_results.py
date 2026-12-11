"""Shared river table columns and scientifically meaningful preparation results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Required scientific table columns. Producers, cache validators, and direct
# consumers reuse these names so each table shape has one obvious owner.
CANONICAL_NETWORK_REQUIRED_COLUMNS = (
    "component_id",
    "edge_id",
    "reach_id",
    "levelpath_id",
    "nhdarea_supported",
    "upstream_node_id",
    "downstream_node_id",
    "network_direction_method",
    "network_direction_valid",
    "network_direction_trusted",
    "station_downstream_from_m",
    "station_downstream_to_m",
    "distance_to_outlet_from_m",
    "distance_to_outlet_to_m",
    "branch_order",
    "source_levelpath_id",
    "profile_group_id",
    "parent_profile_group_id",
)

CENTERLINE_REQUIRED_COLUMNS = (
    "point_id",
    "component_id",
    "profile_group_id",
    "levelpath_id",
    "reach_id",
    "edge_id",
    "station_m",
    "station_downstream_m",
    "distance_to_outlet_m",
    "network_direction_valid",
    "geometry",
)

WSE_PROXY_REQUIRED_COLUMNS = (
    "point_id",
    "component_id",
    "profile_group_id",
    "levelpath_id",
    "reach_id",
    "edge_id",
    "station_m",
    "station_downstream_m",
    "wse_proxy_z_m",
    "wse_profile_z_m",
    "wse_support_count",
    "wse_support_distance_m",
    "wse_profile_method",
    "wse_direction",
    "wse_confidence",
    "geometry",
)

MODELED_OFFSET_REQUIRED_COLUMNS = (
    "point_id",
    "station_m",
    "wse_proxy_z_m",
    "offset_modeled_m",
    "offset_source",
    "offset_raw_bed_z_m",
    "geometry",
)

BACKBONE_REQUIRED_COLUMNS = (
    "point_id",
    "component_id",
    "profile_group_id",
    "edge_id",
    "station_m",
    "station_downstream_m",
    "distance_to_outlet_m",
    "wse_proxy_z_m",
    "offset_modeled_m",
    "offset_raw_bed_z_m",
    "bed_backbone_z_m",
    "bed_backbone_raw_z_m",
    "backbone_formula_guard_status",
    "river_support_confidence",
    "river_surface_uncertainty_m",
    "geometry",
)

SURFACE_BACKBONE_REQUIRED_COLUMNS = (
    "component_id",
    "profile_group_id",
    "edge_id",
    "station_downstream_m",
    "distance_to_outlet_m",
    "bed_backbone_z_m",
    "wse_proxy_z_m",
    "river_support_confidence",
    "river_surface_uncertainty_m",
)


@dataclass(frozen=True)
class SolveDomainStageResult:
    canonical_network_path: Path
    canonical_solve_aoi: str
    canonical_system_id: str


@dataclass(frozen=True)
class GridStageResult:
    solve_grid_template_path: Path
    export_grid_template_path: Path


@dataclass(frozen=True)
class AuthoritativeStageResult:
    solve_authoritative_base_measured_only_path: Path
    solve_authoritative_support_mask_path: Path


__all__ = [
    "BACKBONE_REQUIRED_COLUMNS",
    "CANONICAL_NETWORK_REQUIRED_COLUMNS",
    "CENTERLINE_REQUIRED_COLUMNS",
    "MODELED_OFFSET_REQUIRED_COLUMNS",
    "SURFACE_BACKBONE_REQUIRED_COLUMNS",
    "WSE_PROXY_REQUIRED_COLUMNS",
    "AuthoritativeStageResult",
    "GridStageResult",
    "SolveDomainStageResult",
]
