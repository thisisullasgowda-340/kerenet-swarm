"""Pytest test suite for KereNet Swarm watershed, solver, rerouting, and commander API."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from app.main import app, _validate_against_flood_physics
from app.solver import (
    ActiveVehicle,
    DepotSupply,
    ShelterDemand,
    compare_allocations,
    reroute_active_vehicles,
)
from app.watershed import (
    build_watershed_graph,
    get_active_road_graph,
    get_elevation_profile,
)

client = TestClient(app)


def test_elevation_profile_decreases_from_ragihalli_to_jigani_tank() -> None:
    """Elevation profile strictly decreases along the gravitational cascade path."""
    profile = get_elevation_profile(stage=0)
    by_id = {item["node_id"]: float(item["elevation_m"]) for item in profile}

    assert by_id["ragihalli_catchment"] == 965.0
    assert by_id["ragihalli_bends"] == 935.0
    assert by_id["kallubalu_vivekananda_turn"] == 920.0
    assert by_id["jigani_apc_circle"] == 905.0
    assert by_id["jigani_tank_anekal_culvert"] == 896.0

    cascade_order = [
        "ragihalli_catchment",
        "ragihalli_bends",
        "kallubalu_vivekananda_turn",
        "jigani_apc_circle",
        "jigani_tank_anekal_culvert",
    ]
    elevations = [by_id[node_id] for node_id in cascade_order]
    assert all(elevations[i] > elevations[i + 1] for i in range(len(elevations) - 1))


def test_stage_2_and_stage_3_flood_edges_and_nodes_disabled() -> None:
    """Stage 2 disables kallubalu_vivekananda_turn edge; Stage 3 disables jigani_apc_circle."""
    stage2_graph = build_watershed_graph(stage=2)
    stage2_active = get_active_road_graph(stage=2)

    assert stage2_graph.edges["kallubalu_vivekananda_turn", "svyasa_campus"]["flooded"] is True
    assert not stage2_active.has_edge("kallubalu_vivekananda_turn", "svyasa_campus")
    assert "kallubalu_vivekananda_turn" not in stage2_active

    stage3_graph = build_watershed_graph(stage=3)
    stage3_active = get_active_road_graph(stage=3)

    assert stage3_graph.nodes["jigani_apc_circle"]["flooded"] is True
    assert "jigani_apc_circle" not in stage3_active
    assert not stage3_active.has_edge("jigani_bus_stand", "jigani_apc_circle")
    assert not stage3_active.has_edge("jigani_apc_circle", "jigani_industrial_phase2")


def test_leximin_beats_greedy_min_fulfillment_and_never_negative() -> None:
    """Two-Pass Leximin achieves higher min fulfillment under scarcity without negative inventory."""
    scarce_depots = [
        DepotSupply(
            depot_id="dep_bg",
            name="Bannerghatta Upper Depot",
            node_id="bannerghatta_upper",
            supply=120.0,
        )
    ]
    shelters = [
        ShelterDemand(
            shelter_id="sh_jigani",
            name="Jigani Town Shelter",
            node_id="jigani_bus_stand",
            demand=100.0,
        ),
        ShelterDemand(
            shelter_id="sh_svyasa",
            name="S-VYASA Hostel Shelter",
            node_id="svyasa_campus",
            demand=100.0,
        ),
    ]

    report = compare_allocations(stage=3, depots=scarce_depots, shelters=shelters)

    assert report.leximin_min_fulfillment_pct > report.greedy_min_fulfillment_pct
    for item in report.leximin_allocations:
        assert item.allocated >= 0.0
        assert item.fulfillment_ratio >= 0.0
        assert item.fulfillment_pct >= 0.0
    for item in report.greedy_allocations:
        assert item.allocated >= 0.0


def test_mid_transit_reroute_diverts_via_koppa_ridge_bypass_with_positive_latency() -> None:
    """Mid-transit rerouting avoids flooded APC Circle via koppa_ridge_bypass with latency > 0 ms."""
    ambulance = ActiveVehicle(
        vehicle_id="AMB-TRAUMA-01",
        vehicle_type="ambulance",
        current_edge=("jigani_bus_stand", "jigani_apc_circle"),
        next_node="jigani_apc_circle",
        destination_node="svyasa_campus",
        remaining_cargo=20.0,
    )

    batch = reroute_active_vehicles(stage=3, vehicles=[ambulance])
    assert batch.total_replan_latency_ms > 0.0
    assert len(batch.vehicles) == 1

    veh_res = batch.vehicles[0]
    assert veh_res.replan_latency_ms > 0.0
    assert veh_res.rerouted is True
    assert "jigani_apc_circle" not in veh_res.rerouted_path
    assert "koppa_ridge_bypass" in veh_res.rerouted_path
    assert veh_res.rerouted_path[-1] == "svyasa_campus"


def test_commander_validator_rejects_flooded_edge_override() -> None:
    """Flood-physics validator rejects overrides attempting to traverse flooded edges."""
    unsafe_override = {
        "action": "force_route",
        "stage": 3,
        "requested_edges": [["jigani_bus_stand", "jigani_apc_circle"]],
        "target_node": "svyasa_campus",
        "allow_flooded_override": True,
    }
    accepted, violations, explanation = _validate_against_flood_physics(
        stage=3, parsed_override=unsafe_override
    )
    assert accepted is False
    assert len(violations) >= 1
    assert "REJECTED" in explanation

    api_resp = client.post(
        "/api/commander",
        json={
            "command": "Route heavy truck directly through Jigani APC Circle",
            "stage": 3,
            "vehicle_id": "AMB-01",
        },
    )
    assert api_resp.status_code == 200
    body = api_resp.json()
    assert body["accepted"] is False
    assert len(body["physics_violations"]) >= 1
