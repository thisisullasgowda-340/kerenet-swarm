from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx


@dataclass(frozen=True)
class WatershedNode:
    node_id: str
    name: str
    lat: float
    lng: float
    elevation_m: float
    role: str
    flood_threshold_stage: int | None = None


@dataclass(frozen=True)
class WatershedEdge:
    source: str
    target: str
    road_name: str
    travel_time_min: float
    flood_threshold_stage: int | None = None
    hazard_note: str = ""


STAGE_DESCRIPTIONS: dict[int, dict[str, Any]] = {
    0: {
        "stage": 0,
        "label": "Stage 0 (Baseline)",
        "elapsed_min": 0,
        "summary": "All S-VYASA and Jigani watershed roads passable; sensors nominal.",
    },
    1: {
        "stage": 1,
        "label": "Stage 1 (T+0m): Ragihalli Breach",
        "elapsed_min": 0,
        "summary": "Ragihalli catchment bund breach initiates flood surge downslope toward Ragihalli bends.",
    },
    2: {
        "stage": 2,
        "label": "Stage 2 (T+18m): S-VYASA Cutoff",
        "elapsed_min": 18,
        "summary": "Ragihalli bends and Kallubalu Vivekananda Turn flood, cutting off direct S-VYASA approach.",
    },
    3: {
        "stage": 3,
        "label": "Stage 3 (T+34m): APC Circle Gridlock",
        "elapsed_min": 34,
        "summary": "Jigani APC Circle and Jigani Industrial Phase 2 hit ~2 ft floodwater and oil washout gridlock.",
    },
    4: {
        "stage": 4,
        "label": "Stage 4 (T+52m): Anekal Hwy Severed",
        "elapsed_min": 52,
        "summary": "Jigani Tank - Anekal Culvert floods, severing the southern Anekal highway corridor.",
    },
}


WATERSHED_NODES: tuple[WatershedNode, ...] = (
    WatershedNode("bannerghatta_upper", "Bannerghatta Upper", 12.8008, 77.5755, 975.0, "depot"),
    WatershedNode("ragihalli_catchment", "Ragihalli Catchment", 12.7389, 77.5744, 965.0, "catchment"),
    WatershedNode("ragihalli_bends", "Ragihalli Bends", 12.7485, 77.5960, 935.0, "transit", flood_threshold_stage=2),
    WatershedNode("koppa_ridge_bypass", "Koppa Ridge Bypass", 12.7920, 77.6280, 928.0, "bypass"),
    WatershedNode("kallubalu_vivekananda_turn", "Kallubalu Vivekananda Turn", 12.7560, 77.6190, 920.0, "shelter", flood_threshold_stage=2),
    WatershedNode("svyasa_campus", "S-VYASA Prashanti Kutiram Campus", 12.7567, 77.6248, 918.0, "shelter_depot"),
    WatershedNode("jigani_bus_stand", "Jigani Bus Stand", 12.7798, 77.6355, 906.0, "shelter"),
    WatershedNode("jigani_apc_circle", "Jigani APC Circle", 12.7835, 77.6426, 905.0, "bottleneck", flood_threshold_stage=3),
    WatershedNode("jigani_industrial_phase2", "Jigani Industrial Phase 2", 12.7861, 77.6386, 904.0, "bottleneck", flood_threshold_stage=3),
    WatershedNode("jigani_tank_anekal_culvert", "Jigani Tank - Anekal Culvert", 12.7750, 77.6450, 896.0, "transit", flood_threshold_stage=4),
)


WATERSHED_EDGES: tuple[WatershedEdge, ...] = (
    WatershedEdge("ragihalli_catchment", "ragihalli_bends", "Ragihalli Forest Rd", 7.0, flood_threshold_stage=1, hazard_note="Catchment surge"),
    WatershedEdge("ragihalli_bends", "kallubalu_vivekananda_turn", "Kallubalu Approach Rd", 9.0, flood_threshold_stage=2, hazard_note="Flooded at T+18m"),
    WatershedEdge("kallubalu_vivekananda_turn", "svyasa_campus", "Vivekananda Turn Link", 4.0, flood_threshold_stage=2, hazard_note="S-VYASA gate cutoff at T+18m"),
    WatershedEdge("svyasa_campus", "kallubalu_vivekananda_turn", "Vivekananda Turn Link", 4.0, flood_threshold_stage=2, hazard_note="S-VYASA gate cutoff at T+18m"),
    WatershedEdge("bannerghatta_upper", "koppa_ridge_bypass", "Koppa Ridge High Rd", 14.0, flood_threshold_stage=None, hazard_note="High-ground corridor"),
    WatershedEdge("koppa_ridge_bypass", "jigani_bus_stand", "Koppa-Jigani Descent", 8.0, flood_threshold_stage=None, hazard_note="Safe bypass descent"),
    WatershedEdge("jigani_bus_stand", "koppa_ridge_bypass", "Jigani-Koppa Climb", 8.0, flood_threshold_stage=None, hazard_note="Safe high-ground climb"),
    WatershedEdge("koppa_ridge_bypass", "svyasa_campus", "Koppa-SVYASA Ridge Link", 15.0, flood_threshold_stage=None, hazard_note="Safe high-ground bypass to S-VYASA"),
    WatershedEdge("svyasa_campus", "koppa_ridge_bypass", "SVYASA-Koppa Ridge Link", 15.0, flood_threshold_stage=None, hazard_note="Safe high-ground escape"),
    WatershedEdge("jigani_bus_stand", "svyasa_campus", "Jigani-SVYASA Link", 11.0, flood_threshold_stage=2, hazard_note="Low-lying link"),
    WatershedEdge("jigani_bus_stand", "jigani_apc_circle", "Jigani Main Rd", 5.0, flood_threshold_stage=3, hazard_note="APC Circle gridlock at T+34m"),
    WatershedEdge("jigani_apc_circle", "jigani_industrial_phase2", "APC-Phase 2 Connector", 4.0, flood_threshold_stage=3, hazard_note="2ft water + oil washout"),
    WatershedEdge("jigani_industrial_phase2", "jigani_bus_stand", "Phase 2 Return Rd", 6.0, flood_threshold_stage=3, hazard_note="Industrial washout"),
    WatershedEdge("jigani_apc_circle", "jigani_tank_anekal_culvert", "Anekal Culvert Rd", 7.0, flood_threshold_stage=4, hazard_note="Anekal highway severed at T+52m"),
)


def clamp_stage(stage: int) -> int:
    return max(0, min(4, int(stage)))


def is_node_flooded(node: WatershedNode, stage: int) -> bool:
    s = clamp_stage(stage)
    return node.flood_threshold_stage is not None and s >= node.flood_threshold_stage


def is_edge_flooded(edge: WatershedEdge, stage: int) -> bool:
    s = clamp_stage(stage)
    if edge.flood_threshold_stage is not None and s >= edge.flood_threshold_stage:
        return True
    node_map = {n.node_id: n for n in WATERSHED_NODES}
    src = node_map.get(edge.source)
    dst = node_map.get(edge.target)
    if (src and is_node_flooded(src, s)) or (dst and is_node_flooded(dst, s)):
        return True
    return False


def build_watershed_graph(stage: int = 0, include_flooded: bool = True) -> nx.DiGraph:
    s = clamp_stage(stage)
    graph = nx.DiGraph()
    for node in WATERSHED_NODES:
        flooded = is_node_flooded(node, s)
        if not include_flooded and flooded:
            continue
        graph.add_node(
            node.node_id,
            name=node.name,
            lat=node.lat,
            lng=node.lng,
            elevation_m=node.elevation_m,
            role=node.role,
            flooded=flooded,
        )
    for edge in WATERSHED_EDGES:
        flooded = is_edge_flooded(edge, s)
        if not include_flooded and flooded:
            continue
        if edge.source in graph and edge.target in graph:
            graph.add_edge(
                edge.source,
                edge.target,
                road_name=edge.road_name,
                travel_time_min=edge.travel_time_min,
                flood_threshold_stage=edge.flood_threshold_stage,
                flooded=flooded,
                hazard_note=edge.hazard_note,
            )
    return graph


def get_elevation_profile(stage: int = 0) -> list[dict[str, Any]]:
    s = clamp_stage(stage)
    ordered_ids = [
        "bannerghatta_upper",
        "ragihalli_catchment",
        "ragihalli_bends",
        "koppa_ridge_bypass",
        "kallubalu_vivekananda_turn",
        "svyasa_campus",
        "jigani_bus_stand",
        "jigani_apc_circle",
        "jigani_industrial_phase2",
        "jigani_tank_anekal_culvert",
    ]
    by_id = {n.node_id: n for n in WATERSHED_NODES}
    return [
        {
            "node_id": nid,
            "name": by_id[nid].name,
            "lat": by_id[nid].lat,
            "lng": by_id[nid].lng,
            "elevation_m": by_id[nid].elevation_m,
            "flooded": is_node_flooded(by_id[nid], s),
        }
        for nid in ordered_ids
        if nid in by_id
    ]


def get_golden_hour_status(stage: int = 0) -> dict[str, Any]:
    s = clamp_stage(stage)
    active_alert = s >= 2
    return {
        "active": active_alert,
        "stage": s,
        "elevation_drop_m": 69.0,
        "high_to_low": "Ragihalli Catchment (965m) -> Jigani Tank Culvert (896m)",
        "safe_bypass_node": "koppa_ridge_bypass",
        "safe_bypass_elevation_m": 928.0,
        "summary": (
            f"Stage {s} alert: 69m gravitational drop (965m -> 896m). Avoid Jigani APC Circle / Kallubalu after T+18m; use Koppa Ridge Bypass (928m)."
            if active_alert
            else "Monitoring 69m watershed elevation drop (965m -> 896m); Koppa Ridge Bypass (928m) staged as high-ground reserve."
        ),
    }
