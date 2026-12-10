"""Watershed topography, 4-stage flood cascade, and Golden Hour trap analysis.

Models the cascading tank-breach and road-inundation dynamics around S-VYASA
Prashanti Kutiram, Ragihalli, Kallubalu, Koppa Ridge, and Jigani in Bengaluru.
"""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field, field_validator


class WatershedNode(BaseModel):
    """Geo-referenced node in the KereNet watershed road and flood network."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    node_id: str = Field(..., min_length=1, description="Unique node identifier.")
    label: str = Field(..., min_length=1, description="Human-readable location name.")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees.")
    lng: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees.")
    elevation_m: float = Field(..., ge=0.0, description="Elevation above mean sea level (meters).")
    role: str = Field(
        default="transit",
        description="Operational role: depot, shelter, bypass, bottleneck, or transit.",
    )


class RoadEdgeSpec(BaseModel):
    """Directed road segment connecting two watershed nodes."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    travel_time_min: float = Field(..., gt=0.0, description="Baseline travel time in minutes.")
    capacity: float = Field(
        ..., gt=0.0, description="Max relief/medical throughput capacity (units per cycle)."
    )
    flood_threshold_stage: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Cascade stage (1-4) at which this road becomes impassable; None if unflooded.",
    )
    hazard_note: str = Field(default="", description="Flood or traffic hazard descriptor.")


class CascadeStageInfo(BaseModel):
    """Metadata describing a flood cascade stage."""

    model_config = ConfigDict(frozen=True)

    stage: int = Field(..., ge=0, le=4)
    t_plus_minutes: int = Field(..., ge=0)
    title: str
    description: str
    newly_flooded_nodes: list[str] = Field(default_factory=list)
    newly_flooded_edges: list[tuple[str, str]] = Field(default_factory=list)


class GoldenHourTrapReport(BaseModel):
    """Diagnostic output for the Golden Hour ambulance entrapment risk."""

    model_config = ConfigDict(frozen=True)

    stage: int = Field(..., ge=0, le=4)
    t_plus_minutes: int = Field(..., ge=0)
    trap_active: bool
    severity: str
    summary: str
    trapped_corridors: list[str]
    recommended_bypass_route: list[str]
    mitigation_protocol: str


STAGE_DEFINITIONS: dict[int, CascadeStageInfo] = {
    0: CascadeStageInfo(
        stage=0,
        t_plus_minutes=0,
        title="Baseline / Pre-Breach Alert",
        description="Catchment sensors elevated; all corridors open with standard traffic.",
        newly_flooded_nodes=[],
        newly_flooded_edges=[],
    ),
    1: CascadeStageInfo(
        stage=1,
        t_plus_minutes=0,
        title="Stage 1 (T+0m): Ragihalli Bund Breach Surge",
        description=(
            "Ragihalli bund breach starts surge from upper catchment; initial runoff enters "
            "low-lying approaches toward Ragihalli bends."
        ),
        newly_flooded_nodes=["ragihalli_catchment"],
        newly_flooded_edges=[("ragihalli_catchment", "ragihalli_bends")],
    ),
    2: CascadeStageInfo(
        stage=2,
        t_plus_minutes=18,
        title="Stage 2 (T+18m): Ragihalli Bends & Kallubalu Inundation",
        description=(
            "Floods ragihalli_bends & kallubalu_vivekananda_turn, isolating S-VYASA main gate "
            "along the direct southern/western approach."
        ),
        newly_flooded_nodes=["ragihalli_bends", "kallubalu_vivekananda_turn"],
        newly_flooded_edges=[
            ("ragihalli_bends", "kallubalu_vivekananda_turn"),
            ("kallubalu_vivekananda_turn", "svyasa_campus"),
        ],
    ),
    3: CascadeStageInfo(
        stage=3,
        t_plus_minutes=34,
        title="Stage 3 (T+34m): Jigani APC Circle & Industrial Phase 2 Gridlock",
        description=(
            "Floods jigani_apc_circle & jigani_industrial_phase2 with ~2ft water + oil washout "
            "gridlock, stalling heavy and emergency vehicles."
        ),
        newly_flooded_nodes=["jigani_apc_circle", "jigani_industrial_phase2"],
        newly_flooded_edges=[
            ("jigani_bus_stand", "jigani_apc_circle"),
            ("jigani_apc_circle", "jigani_industrial_phase2"),
            ("jigani_industrial_phase2", "jigani_apc_circle"),
        ],
    ),
    4: CascadeStageInfo(
        stage=4,
        t_plus_minutes=52,
        title="Stage 4 (T+52m): Jigani Tank - Anekal Culvert Severance",
        description=(
            "Floods jigani_tank_anekal_culvert, severing the southern Anekal highway corridor."
        ),
        newly_flooded_nodes=["jigani_tank_anekal_culvert"],
        newly_flooded_edges=[
            ("jigani_apc_circle", "jigani_tank_anekal_culvert"),
            ("jigani_bus_stand", "jigani_tank_anekal_culvert"),
        ],
    ),
}


WATERSHED_NODES: tuple[WatershedNode, ...] = (
    WatershedNode(
        node_id="ragihalli_catchment",
        label="Ragihalli Catchment",
        lat=12.7389,
        lng=77.5744,
        elevation_m=965.0,
        role="catchment",
    ),
    WatershedNode(
        node_id="bannerghatta_upper",
        label="Bannerghatta Upper",
        lat=12.8008,
        lng=77.5755,
        elevation_m=975.0,
        role="depot",
    ),
    WatershedNode(
        node_id="ragihalli_bends",
        label="Ragihalli Bends",
        lat=12.7485,
        lng=77.5960,
        elevation_m=935.0,
        role="transit",
    ),
    WatershedNode(
        node_id="kallubalu_vivekananda_turn",
        label="Kallubalu Vivekananda Turn",
        lat=12.7560,
        lng=77.6190,
        elevation_m=920.0,
        role="shelter",
    ),
    WatershedNode(
        node_id="svyasa_campus",
        label="S-VYASA Prashanti Kutiram Campus",
        lat=12.7567,
        lng=77.6248,
        elevation_m=918.0,
        role="shelter_depot",
    ),
    WatershedNode(
        node_id="koppa_ridge_bypass",
        label="Koppa Ridge Bypass",
        lat=12.7920,
        lng=77.6280,
        elevation_m=928.0,
        role="bypass",
    ),
    WatershedNode(
        node_id="jigani_bus_stand",
        label="Jigani Bus Stand",
        lat=12.7798,
        lng=77.6355,
        elevation_m=906.0,
        role="shelter",
    ),
    WatershedNode(
        node_id="jigani_apc_circle",
        label="Jigani APC Circle",
        lat=12.7835,
        lng=77.6426,
        elevation_m=905.0,
        role="bottleneck",
    ),
    WatershedNode(
        node_id="jigani_industrial_phase2",
        label="Jigani Industrial Phase 2",
        lat=12.7861,
        lng=77.6386,
        elevation_m=904.0,
        role="bottleneck",
    ),
    WatershedNode(
        node_id="jigani_tank_anekal_culvert",
        label="Jigani Tank - Anekal Culvert",
        lat=12.7750,
        lng=77.6450,
        elevation_m=896.0,
        role="transit",
    ),
)


ROAD_EDGES: tuple[RoadEdgeSpec, ...] = (
    RoadEdgeSpec(
        source="ragihalli_catchment",
        target="ragihalli_bends",
        travel_time_min=7.0,
        capacity=120.0,
        flood_threshold_stage=1,
        hazard_note="Initial bund breach surge channel",
    ),
    RoadEdgeSpec(
        source="ragihalli_bends",
        target="kallubalu_vivekananda_turn",
        travel_time_min=9.0,
        capacity=110.0,
        flood_threshold_stage=2,
        hazard_note="Flooded at Stage 2 (T+18m) along bend alignment",
    ),
    RoadEdgeSpec(
        source="kallubalu_vivekananda_turn",
        target="svyasa_campus",
        travel_time_min=4.0,
        capacity=100.0,
        flood_threshold_stage=2,
        hazard_note="Isolates S-VYASA main gate at Stage 2 (T+18m)",
    ),
    RoadEdgeSpec(
        source="bannerghatta_upper",
        target="koppa_ridge_bypass",
        travel_time_min=14.0,
        capacity=140.0,
        flood_threshold_stage=None,
        hazard_note="Elevated ridge corridor (928m) above main tank surge",
    ),
    RoadEdgeSpec(
        source="koppa_ridge_bypass",
        target="jigani_bus_stand",
        travel_time_min=8.0,
        capacity=130.0,
        flood_threshold_stage=None,
        hazard_note="High-ground emergency bypass feeder into Jigani",
    ),
    RoadEdgeSpec(
        source="jigani_bus_stand",
        target="koppa_ridge_bypass",
        travel_time_min=8.0,
        capacity=130.0,
        flood_threshold_stage=None,
        hazard_note="High-ground emergency bypass climb from Jigani Bus Stand to Koppa Ridge (928m)",
    ),
    RoadEdgeSpec(
        source="koppa_ridge_bypass",
        target="svyasa_campus",
        travel_time_min=15.0,
        capacity=115.0,
        flood_threshold_stage=None,
        hazard_note="High-ground northern/ridge access route toward S-VYASA",
    ),
    RoadEdgeSpec(
        source="jigani_bus_stand",
        target="svyasa_campus",
        travel_time_min=11.0,
        capacity=125.0,
        flood_threshold_stage=2,
        hazard_note="Southern/Kallubalu approach impacted when Stage 2 isolates main gate",
    ),
    RoadEdgeSpec(
        source="jigani_bus_stand",
        target="jigani_apc_circle",
        travel_time_min=5.0,
        capacity=150.0,
        flood_threshold_stage=3,
        hazard_note="Leads into APC Circle 2ft flood + oil washout gridlock at Stage 3",
    ),
    RoadEdgeSpec(
        source="jigani_apc_circle",
        target="jigani_industrial_phase2",
        travel_time_min=4.0,
        capacity=140.0,
        flood_threshold_stage=3,
        hazard_note="Stage 3 (T+34m): ~2ft water + oil washout gridlock",
    ),
    RoadEdgeSpec(
        source="jigani_industrial_phase2",
        target="jigani_apc_circle",
        travel_time_min=4.0,
        capacity=140.0,
        flood_threshold_stage=3,
        hazard_note="Stage 3 (T+34m): ~2ft water + oil washout gridlock",
    ),
    RoadEdgeSpec(
        source="jigani_apc_circle",
        target="jigani_bus_stand",
        travel_time_min=5.0,
        capacity=150.0,
        flood_threshold_stage=3,
        hazard_note="Return link congested/flooded at Stage 3",
    ),
    RoadEdgeSpec(
        source="jigani_apc_circle",
        target="jigani_tank_anekal_culvert",
        travel_time_min=7.0,
        capacity=120.0,
        flood_threshold_stage=4,
        hazard_note="Stage 4 (T+52m): severs southern Anekal highway",
    ),
    RoadEdgeSpec(
        source="jigani_bus_stand",
        target="jigani_tank_anekal_culvert",
        travel_time_min=9.0,
        capacity=110.0,
        flood_threshold_stage=4,
        hazard_note="Stage 4 (T+52m): severs southern Anekal highway",
    ),
    RoadEdgeSpec(
        source="jigani_industrial_phase2",
        target="jigani_bus_stand",
        travel_time_min=6.0,
        capacity=120.0,
        flood_threshold_stage=3,
        hazard_note="Industrial corridor bottleneck at Stage 3",
    ),
)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in kilometers between two lat/lng coordinates."""
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def validate_stage(stage: int) -> int:
    """Validate flood cascade stage integer in [0, 4]."""
    if isinstance(stage, bool) or not isinstance(stage, int) or not (0 <= stage <= 4):
        raise ValueError(f"Invalid flood stage {stage!r}; expected an integer between 0 and 4.")
    return stage


def build_watershed_graph(stage: int = 0) -> nx.DiGraph:
    """Build the directed watershed road graph annotated for a given flood stage.

    Args:
        stage: Active flood cascade stage (0 for pre-breach, 1..4 for active stages).

    Returns:
        A `networkx.DiGraph` containing all nodes and edges with flood status flags.
    """
    active_stage = validate_stage(stage)
    graph = nx.DiGraph()

    flooded_nodes_by_stage: dict[int, set[str]] = {
        0: set(),
        1: {"ragihalli_catchment"},
        2: {"ragihalli_catchment", "ragihalli_bends", "kallubalu_vivekananda_turn"},
        3: {
            "ragihalli_catchment",
            "ragihalli_bends",
            "kallubalu_vivekananda_turn",
            "jigani_apc_circle",
            "jigani_industrial_phase2",
        },
        4: {
            "ragihalli_catchment",
            "ragihalli_bends",
            "kallubalu_vivekananda_turn",
            "jigani_apc_circle",
            "jigani_industrial_phase2",
            "jigani_tank_anekal_culvert",
        },
    }
    flooded_nodes = flooded_nodes_by_stage[active_stage]

    for node in WATERSHED_NODES:
        graph.add_node(
            node.node_id,
            label=node.label,
            lat=node.lat,
            lng=node.lng,
            elevation_m=node.elevation_m,
            role=node.role,
            flooded=node.node_id in flooded_nodes,
        )

    for edge in ROAD_EDGES:
        is_flooded = (
            edge.flood_threshold_stage is not None
            and active_stage >= edge.flood_threshold_stage
        )
        effective_time = (
            edge.travel_time_min * 4.5 if is_flooded else edge.travel_time_min
        )
        graph.add_edge(
            edge.source,
            edge.target,
            travel_time_min=edge.travel_time_min,
            effective_travel_time_min=round(effective_time, 2),
            capacity=edge.capacity,
            flood_threshold_stage=edge.flood_threshold_stage,
            flooded=is_flooded,
            hazard_note=edge.hazard_note,
        )

    return graph


def get_active_road_graph(stage: int) -> nx.DiGraph:
    """Return a subgraph containing only currently passable (non-flooded) roads and nodes."""
    full_graph = build_watershed_graph(stage)
    passable = nx.DiGraph()

    for node_id, attrs in full_graph.nodes(data=True):
        if not attrs.get("flooded", False):
            passable.add_node(node_id, **attrs)

    for u, v, attrs in full_graph.edges(data=True):
        if not attrs.get("flooded", False) and u in passable and v in passable:
            passable.add_edge(u, v, **attrs)

    return passable


def get_elevation_profile(stage: int = 0) -> list[dict[str, Any]]:
    """Return node elevation profile ordered from highest to lowest elevation."""
    graph = build_watershed_graph(stage)
    profile: list[dict[str, Any]] = []
    for node_id, attrs in sorted(
        graph.nodes(data=True),
        key=lambda item: float(item[1]["elevation_m"]),
        reverse=True,
    ):
        profile.append(
            {
                "node_id": node_id,
                "label": attrs["label"],
                "elevation_m": attrs["elevation_m"],
                "role": attrs["role"],
                "flooded": attrs["flooded"],
            }
        )
    return profile


def detect_golden_hour_trap(stage: int) -> GoldenHourTrapReport:
    """Assess whether ambulances dispatched after T+18m face the Golden Hour trap.

    After Stage 2 (T+18m), low-lying Ragihalli/Kallubalu approaches to S-VYASA flood,
    and by Stage 3 (T+34m) Jigani APC Circle & Industrial Phase 2 suffer ~2ft water
    plus oil washout gridlock. Ambulances dispatched from Bannerghatta/Jigani toward
    S-VYASA or southern corridors get trapped if routed through Jigani APC Circle or
    Kallubalu instead of staying on the elevated koppa_ridge_bypass (928m).
    """
    active_stage = validate_stage(stage)
    stage_info = STAGE_DEFINITIONS[active_stage]

    if active_stage < 2:
        return GoldenHourTrapReport(
            stage=active_stage,
            t_plus_minutes=stage_info.t_plus_minutes,
            trap_active=False,
            severity="LOW",
            summary=(
                "Pre-Stage-2 window: direct approaches remain passable, though early surge "
                "from Ragihalli bund breach (T+0m) warrants pre-positioning via Koppa Ridge."
            ),
            trapped_corridors=[],
            recommended_bypass_route=[
                "bannerghatta_upper",
                "koppa_ridge_bypass",
                "svyasa_campus",
            ],
            mitigation_protocol=(
                "Stage rapid-response ambulances at bannerghatta_upper and koppa_ridge_bypass "
                "before T+18m isolation occurs."
            ),
        )

    if active_stage == 2:
        return GoldenHourTrapReport(
            stage=active_stage,
            t_plus_minutes=stage_info.t_plus_minutes,
            trap_active=True,
            severity="HIGH",
            summary=(
                "At T+18m (Stage 2), ragihalli_bends and kallubalu_vivekananda_turn flood, "
                "isolating S-VYASA main gate. Ambulances trying to push through Kallubalu or "
                "descend into Jigani bottleneck corridors risk losing critical Golden Hour time "
                "unless rerouted via koppa_ridge_bypass (928m)."
            ),
            trapped_corridors=[
                "ragihalli_bends -> kallubalu_vivekananda_turn -> svyasa_campus",
                "jigani_bus_stand -> svyasa_campus (southern/Kallubalu approach)",
            ],
            recommended_bypass_route=[
                "bannerghatta_upper",
                "koppa_ridge_bypass",
                "svyasa_campus",
            ],
            mitigation_protocol=(
                "Lock out kallubalu_vivekananda_turn and ragihalli_bends; divert all inbound "
                "ambulances onto koppa_ridge_bypass."
            ),
        )

    severity = "CRITICAL" if active_stage >= 3 else "HIGH"
    trapped = [
        "jigani_bus_stand -> jigani_apc_circle -> jigani_industrial_phase2 (2ft water + oil washout)",
        "ragihalli_bends -> kallubalu_vivekananda_turn -> svyasa_campus (S-VYASA main gate isolated)",
    ]
    if active_stage == 4:
        trapped.append(
            "jigani_apc_circle -> jigani_tank_anekal_culvert (southern Anekal highway severed)"
        )

    return GoldenHourTrapReport(
        stage=active_stage,
        t_plus_minutes=stage_info.t_plus_minutes,
        trap_active=True,
        severity=severity,
        summary=(
            f"Golden Hour Trap ACTIVE at T+{stage_info.t_plus_minutes}m (Stage {active_stage}): "
            "ambulances dispatched from Jigani or Bannerghatta after T+18m that route via "
            "Jigani APC Circle or Industrial Phase 2 hit ~2ft floodwater and oil washout "
            "gridlock (Stage 3), while S-VYASA main gate is cut off via Kallubalu (Stage 2) "
            "and the Anekal culvert is severed at Stage 4. Only koppa_ridge_bypass (928m) "
            "preserves high-ground access."
        ),
        trapped_corridors=trapped,
        recommended_bypass_route=[
            "bannerghatta_upper",
            "koppa_ridge_bypass",
            "svyasa_campus",
        ],
        mitigation_protocol=(
            "Immediately reroute vehicles away from jigani_apc_circle, "
            "jigani_industrial_phase2, and kallubalu_vivekananda_turn; use "
            "koppa_ridge_bypass as the primary high-ground lifeline."
        ),
    )


class StageQueryModel(BaseModel):
    """Pydantic v2 validator for stage inputs."""

    model_config = ConfigDict(frozen=True)

    stage: int = Field(default=0, ge=0, le=4)

    @field_validator("stage")
    @classmethod
    def check_stage(cls, value: int) -> int:
        return validate_stage(value)
