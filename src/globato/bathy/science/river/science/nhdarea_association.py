"""Canonical flowline-to-NHDArea association used by river science.

Modeled canonical flowlines are eligible for 2-D ownership only when they genuinely traverse the
interior of a Stream/River NHDArea polygon. A canonical network may also contain topology-only
connectors; callers that require 2-D channel ownership filter those before association. The
canonical ``edge_id`` is the stable modeled-edge identity; source
``reach_id`` remains provenance only. The midpoint polygon association is used only as the preferred local
polygon identity and tie-breaker at shared boundaries.  Numerical stages that need truly local
2-D geometry, such as WSE bank sampling, may use the polygon under an individual
station while retaining this edge-midpoint association to avoid branch switching.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree


ZONE_COLUMN = "nhdarea_zone_id"


@dataclass(frozen=True)
class NHDAreaAssociation:
    flows: gpd.GeoDataFrame
    polygon_parts: gpd.GeoDataFrame
    matched_flow_count: int
    unmatched_flow_count: int


def _valid_geometry_rows(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gdf.loc[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()


def associate_flows_to_nhdarea(
    flows: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
) -> NHDAreaAssociation:
    """Associate each canonical flow with one preferred local NHDArea part.

    A flow can own only a Stream/River NHDArea part whose interior it genuinely
    traverses as a line segment. Midpoint location ranks those valid candidates;
    point/junction and shared-boundary touches never qualify.
    """

    flow_work = _valid_geometry_rows(flows)
    polygon_work = _valid_geometry_rows(polygons)
    if flow_work.empty or polygon_work.empty:
        flow_work[ZONE_COLUMN] = np.zeros(len(flow_work), dtype=np.int32)
        return NHDAreaAssociation(
            flows=flow_work,
            polygon_parts=polygon_work.iloc[0:0].copy(),
            matched_flow_count=0,
            unmatched_flow_count=int(len(flow_work)),
        )
    if flow_work.crs is None or polygon_work.crs is None:
        raise RuntimeError("river_nhdarea_association_missing_crs")
    if flow_work.crs != polygon_work.crs:
        polygon_work = polygon_work.to_crs(flow_work.crs)

    parts = polygon_work.explode(index_parts=False, ignore_index=True)
    parts = _valid_geometry_rows(parts).reset_index(drop=True)
    if parts.empty:
        flow_work[ZONE_COLUMN] = np.zeros(len(flow_work), dtype=np.int32)
        return NHDAreaAssociation(
            flows=flow_work,
            polygon_parts=parts,
            matched_flow_count=0,
            unmatched_flow_count=int(len(flow_work)),
        )
    parts[ZONE_COLUMN] = np.arange(1, len(parts) + 1, dtype=np.int32)
    part_geometries = tuple(parts.geometry)
    part_areas = np.asarray([float(geometry.area) for geometry in part_geometries])
    tree = STRtree(part_geometries)

    zone_ids = np.zeros(len(flow_work), dtype=np.int32)
    for position, geometry in enumerate(flow_work.geometry):
        # 2-D ownership has one rule: the edge must genuinely traverse polygon
        # interior as a line segment.  Midpoint location only ranks those valid
        # candidates; a point or shared-boundary touch can never create ownership.
        edge_candidates = np.asarray(
            tree.query(geometry, predicate="intersects"), dtype=np.int64
        )
        traversed: list[tuple[int, float, float, int]] = []
        midpoint = geometry.interpolate(0.5, normalized=True)
        for candidate in edge_candidates:
            index = int(candidate)
            polygon = part_geometries[index]
            if not geometry.relate_pattern(polygon, "1********"):
                continue
            # ``relate_pattern(..., "1********")`` is the ownership test.
            # Overlay length is used only to rank multiple valid traversed
            # polygons; it must not become a second, numerically different
            # admission rule.
            overlap_length = float(geometry.intersection(polygon).length)
            midpoint_inside = int(not polygon.covers(midpoint))
            traversed.append(
                (midpoint_inside, -overlap_length, float(part_areas[index]), index)
            )
        if traversed:
            _, _, _, selected_index = min(traversed)
            zone_ids[position] = int(parts.iloc[selected_index][ZONE_COLUMN])

    flow_work[ZONE_COLUMN] = zone_ids
    matched = int(np.count_nonzero(zone_ids > 0))
    return NHDAreaAssociation(
        flows=flow_work,
        polygon_parts=parts,
        matched_flow_count=matched,
        unmatched_flow_count=int(len(flow_work) - matched),
    )


def traversed_nhdarea_parts(association: NHDAreaAssociation) -> gpd.GeoDataFrame:
    """Return polygon parts truly traversed by the associated canonical flows.

    Each flow retains its midpoint-associated polygon. A second polygon part is
    retained only when the flow interior traverses that polygon interior as a
    line segment. Point touches and boundary-only contacts therefore do not pull
    neighboring channel polygons into the modeled 2-D domain.
    """

    flows = association.flows
    parts = association.polygon_parts
    if flows.empty or parts.empty:
        return parts.iloc[0:0].copy()

    selected_zone_ids = set(
        flows.loc[flows[ZONE_COLUMN] > 0, ZONE_COLUMN].astype(int).tolist()
    )
    part_geometries = tuple(parts.geometry)
    part_zone_ids = parts[ZONE_COLUMN].to_numpy(dtype=np.int32)
    tree = STRtree(part_geometries)

    for geometry in flows.geometry:
        if geometry is None or geometry.is_empty:
            continue
        candidates = np.asarray(
            tree.query(geometry, predicate="intersects"), dtype=np.int64
        )
        for candidate in candidates:
            zone_id = int(part_zone_ids[int(candidate)])
            if zone_id in selected_zone_ids:
                continue
            # DE-9IM interior/interior dimension 1 means a real line segment is
            # inside the polygon. An endpoint or shared-boundary touch is not.
            if geometry.relate_pattern(part_geometries[int(candidate)], "1********"):
                selected_zone_ids.add(zone_id)

    return parts.loc[parts[ZONE_COLUMN].astype(int).isin(selected_zone_ids)].copy()


def centerline_zone_ids(
    centerline: gpd.GeoDataFrame,
    associated_flows: gpd.GeoDataFrame,
) -> np.ndarray:
    """Return each station's preferred edge-midpoint NHDArea zone."""

    if ZONE_COLUMN not in associated_flows.columns:
        raise ValueError("river_nhdarea_association_missing_zone_id")
    if "edge_id" not in associated_flows.columns:
        raise ValueError("river_nhdarea_association_missing_edge_id")

    flow_keys = associated_flows["edge_id"].astype(str)
    if bool(flow_keys.duplicated().any()):
        duplicates = sorted(flow_keys.loc[flow_keys.duplicated(keep=False)].unique())
        raise RuntimeError(
            "river_nhdarea_association_duplicate_edge_id:" + ",".join(duplicates[:5])
        )
    mapping = pd.Series(
        associated_flows[ZONE_COLUMN].to_numpy(dtype=np.int32),
        index=flow_keys,
    )
    if "edge_id" not in centerline.columns:
        raise ValueError("river_nhdarea_association_centerline_missing_edge_id")
    centerline_keys = centerline["edge_id"].astype(str)
    return centerline_keys.map(mapping).fillna(0).to_numpy(dtype=np.int32)


__all__ = [
    "NHDAreaAssociation",
    "ZONE_COLUMN",
    "associate_flows_to_nhdarea",
    "centerline_zone_ids",
    "traversed_nhdarea_parts",
]
