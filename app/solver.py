from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import linprog

from app.watershed import (
    WATERSHED_NODES,
    build_watershed_graph,
    clamp_stage,
    is_edge_flooded,
)


@dataclass(frozen=True)
class DepotSupply:
    node_id: str
    name: str
    supply: float


@dataclass(frozen=True)
class ShelterDemand:
    node_id: str
    name: str
    demand: float


@dataclass(frozen=True)
class ActiveVehicle:
    vehicle_id: str
    vehicle_type: str
    current_edge: tuple[str, str]
    next_node: str
    destination_node: str
    remaining_cargo: float


@dataclass(frozen=True)
class ShelterAllocationResult:
    node_id: str
    name: str
    demand: float
    allocated: float
    fulfillment_pct: float


@dataclass(frozen=True)
class FairnessComparisonResult:
    stage: int
    leximin_min_fulfillment_pct: float
    greedy_min_fulfillment_pct: float
    leximin_total_delivered: float
    greedy_total_delivered: float
    leximin_gini_index: float
    greedy_gini_index: float
    leximin_allocations: list[ShelterAllocationResult]
    greedy_allocations: list[ShelterAllocationResult]


@dataclass(frozen=True)
class VehicleRerouteResult:
    vehicle_id: str
    vehicle_type: str
    previous_edge: tuple[str, str]
    rerouted: bool
    new_route: list[str]
    travel_time_min: float
    replan_latency_ms: float
    reason: str


@dataclass(frozen=True)
class FleetRerouteReport:
    stage: int
    total_replan_latency_ms: float
    vehicles: list[VehicleRerouteResult]


DEFAULT_DEPOTS: tuple[DepotSupply, ...] = (
    DepotSupply("svyasa_campus", "S-VYASA Prashanti Kutiram Depot", 180.0),
    DepotSupply("bannerghatta_upper", "Bannerghatta Upper Staging Hub", 140.0),
)

DEFAULT_SHELTERS: tuple[ShelterDemand, ...] = (
    ShelterDemand("svyasa_campus", "S-VYASA Hostel Shelter", 110.0),
    ShelterDemand("kallubalu_vivekananda_turn", "Kallubalu Rural Shelter", 95.0),
    ShelterDemand("jigani_bus_stand", "Jigani Town Shelter", 105.0),
    ShelterDemand("jigani_apc_circle", "Hulimangala / Jigani Clinic Shelter", 80.0),
)

DEFAULT_VEHICLES: tuple[ActiveVehicle, ...] = (
    ActiveVehicle("AMB-TRAUMA-01", "Trauma Ambulance", ("jigani_bus_stand", "jigani_apc_circle"), "jigani_apc_circle", "svyasa_campus", 25.0),
    ActiveVehicle("AMB-TRAUMA-02", "Trauma Ambulance", ("ragihalli_bends", "kallubalu_vivekananda_turn"), "kallubalu_vivekananda_turn", "svyasa_campus", 20.0),
    ActiveVehicle("TRK-RELIEF-01", "Relief Supply Truck", ("jigani_bus_stand", "jigani_apc_circle"), "jigani_apc_circle", "svyasa_campus", 110.0),
    ActiveVehicle("TRK-RELIEF-02", "Relief Supply Truck", ("bannerghatta_upper", "koppa_ridge_bypass"), "koppa_ridge_bypass", "jigani_bus_stand", 95.0),
)


def compute_gini_index(values: list[float]) -> float:
    arr = np.maximum(0.0, np.asarray(values, dtype=float))
    if arr.size == 0 or np.allclose(arr.sum(), 0.0):
        return 0.0
    sorted_vals = np.sort(arr)
    n = sorted_vals.size
    idx = np.arange(1, n + 1, dtype=float)
    gini = (2.0 * np.sum(idx * sorted_vals)) / (n * np.sum(sorted_vals)) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def _shortest_safe_cost(passable_graph: nx.DiGraph, src: str, dst: str) -> float | None:
    if src == dst:
        return 0.0
    if src not in passable_graph or dst not in passable_graph:
        return None
    try:
        return float(nx.shortest_path_length(passable_graph, source=src, target=dst, weight="travel_time_min"))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def solve_leximin_allocation(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> list[ShelterAllocationResult]:
    s = clamp_stage(stage)
    passable = build_watershed_graph(stage=s, include_flooded=False)

    num_d = len(depots)
    num_s = len(shelters)
    if num_d == 0 or num_s == 0:
        return []

    costs = np.zeros((num_d, num_s), dtype=float)
    reachable = np.zeros((num_d, num_s), dtype=bool)
    for i, d in enumerate(depots):
        for j, sh in enumerate(shelters):
            dist = _shortest_safe_cost(passable, d.node_id, sh.node_id)
            if dist is not None:
                costs[i, j] = max(1.0, dist)
                reachable[i, j] = True

    demands = np.array([max(1.0, sh.demand) for sh in shelters], dtype=float)
    supplies = np.array([max(0.0, d.supply) for d in depots], dtype=float)

    # Variables: x[i, j] for i in 0..num_d-1, j in 0..num_s-1 (size num_d*num_s), plus floor z (last var)
    n_x = num_d * num_s
    n_vars = n_x + 1

    # Pass 1: Maximize minimum fulfillment floor z across shelters (minimize -z)
    c_pass1 = np.zeros(n_vars, dtype=float)
    c_pass1[-1] = -1.0

    a_ub_rows: list[np.ndarray] = []
    b_ub_list: list[float] = []

    # Depot supply limits: sum_j x[i, j] <= supply[i]
    for i in range(num_d):
        row = np.zeros(n_vars, dtype=float)
        for j in range(num_s):
            if reachable[i, j]:
                row[i * num_s + j] = 1.0
        a_ub_rows.append(row)
        b_ub_list.append(float(supplies[i]))

    # Shelter fulfillment floor: -sum_i x[i, j] + demand[j] * z <= 0
    for j in range(num_s):
        row = np.zeros(n_vars, dtype=float)
        for i in range(num_d):
            if reachable[i, j]:
                row[i * num_s + j] = -1.0
        row[-1] = float(demands[j])
        a_ub_rows.append(row)
        b_ub_list.append(0.0)

    bounds = []
    for i in range(num_d):
        for j in range(num_s):
            if reachable[i, j]:
                bounds.append((0.0, float(demands[j])))
            else:
                bounds.append((0.0, 0.0))
    bounds.append((0.0, 1.0))

    res1 = linprog(
        c=c_pass1,
        A_ub=np.vstack(a_ub_rows),
        b_ub=np.array(b_ub_list, dtype=float),
        bounds=bounds,
        method="highs",
    )

    z_star = float(max(0.0, min(1.0, res1.x[-1]))) if res1.success and res1.x is not None else 0.0

    # Pass 2: Minimize total travel-time-weighted delivery cost while keeping z >= z_star
    c_pass2 = np.zeros(n_vars, dtype=float)
    for i in range(num_d):
        for j in range(num_s):
            if reachable[i, j]:
                c_pass2[i * num_s + j] = costs[i, j] / max(1.0, demands[j])
    c_pass2[-1] = -1e-4

    bounds_pass2 = list(bounds[:-1]) + [(z_star * 0.999999, 1.0)]
    res2 = linprog(
        c=c_pass2,
        A_ub=np.vstack(a_ub_rows),
        b_ub=np.array(b_ub_list, dtype=float),
        bounds=bounds_pass2,
        method="highs",
    )

    x_sol = res2.x[:-1] if res2.success and res2.x is not None else (res1.x[:-1] if res1.x is not None else np.zeros(n_x))
    alloc_matrix = np.maximum(0.0, np.asarray(x_sol, dtype=float).reshape((num_d, num_s)))

    results: list[ShelterAllocationResult] = []
    for j, sh in enumerate(shelters):
        delivered = float(np.sum(alloc_matrix[:, j]))
        delivered = max(0.0, min(sh.demand, delivered))
        pct = float((delivered / max(1.0, sh.demand)) * 100.0)
        results.append(
            ShelterAllocationResult(
                node_id=sh.node_id,
                name=sh.name,
                demand=sh.demand,
                allocated=round(delivered, 2),
                fulfillment_pct=round(pct, 2),
            )
        )
    return results


def solve_greedy_allocation(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> list[ShelterAllocationResult]:
    s = clamp_stage(stage)
    passable = build_watershed_graph(stage=s, include_flooded=False)

    remaining_supply = {d.node_id: max(0.0, d.supply) for d in depots}
    delivered_by_shelter = {sh.node_id: 0.0 for sh in shelters}

    # Greedy nearest-first assigns as much as possible to closest reachable shelters until stock runs out
    pairs: list[tuple[float, str, str, float]] = []
    for d in depots:
        for sh in shelters:
            dist = _shortest_safe_cost(passable, d.node_id, sh.node_id)
            if dist is not None:
                pairs.append((dist, d.node_id, sh.node_id, sh.demand))
    pairs.sort(key=lambda item: item[0])

    for _dist, depot_id, shelter_id, demand in pairs:
        need = max(0.0, demand - delivered_by_shelter[shelter_id])
        avail = max(0.0, remaining_supply.get(depot_id, 0.0))
        transfer = max(0.0, min(need, avail))
        delivered_by_shelter[shelter_id] += transfer
        remaining_supply[depot_id] = avail - transfer

    return [
        ShelterAllocationResult(
            node_id=sh.node_id,
            name=sh.name,
            demand=sh.demand,
            allocated=round(max(0.0, delivered_by_shelter[sh.node_id]), 2),
            fulfillment_pct=round(max(0.0, (delivered_by_shelter[sh.node_id] / max(1.0, sh.demand)) * 100.0), 2),
        )
        for sh in shelters
    ]


def compare_allocations(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> FairnessComparisonResult:
    s = clamp_stage(stage)
    lex_allocs = solve_leximin_allocation(stage=s, depots=depots, shelters=shelters)
    grd_allocs = solve_greedy_allocation(stage=s, depots=depots, shelters=shelters)

    lex_pcts = [a.fulfillment_pct for a in lex_allocs]
    grd_pcts = [a.fulfillment_pct for a in grd_allocs]

    return FairnessComparisonResult(
        stage=s,
        leximin_min_fulfillment_pct=round(min(lex_pcts) if lex_pcts else 0.0, 2),
        greedy_min_fulfillment_pct=round(min(grd_pcts) if grd_pcts else 0.0, 2),
        leximin_total_delivered=round(sum(a.allocated for a in lex_allocs), 2),
        greedy_total_delivered=round(sum(a.allocated for a in grd_allocs), 2),
        leximin_gini_index=round(compute_gini_index(lex_pcts), 4),
        greedy_gini_index=round(compute_gini_index(grd_pcts), 4),
        leximin_allocations=lex_allocs,
        greedy_allocations=grd_allocs,
    )


def reroute_active_vehicles(
    stage: int,
    vehicles: list[ActiveVehicle] | tuple[ActiveVehicle, ...] = DEFAULT_VEHICLES,
) -> FleetRerouteReport:
    s = clamp_stage(stage)
    passable = build_watershed_graph(stage=s, include_flooded=False)
    node_ids = {n.node_id for n in WATERSHED_NODES}

    t_start = time.perf_counter()
    results: list[VehicleRerouteResult] = []

    for v in vehicles:
        v_t0 = time.perf_counter()
        src_edge, dst_edge = v.current_edge
        edge_flooded = any(
            e.source == src_edge and e.target == dst_edge and is_edge_flooded(e, s)
            for e in __import__("app.watershed", fromlist=["WATERSHED_EDGES"]).WATERSHED_EDGES
        )

        start_node = v.next_node if v.next_node in passable else (src_edge if src_edge in passable else "koppa_ridge_bypass")
        goal_node = v.destination_node if v.destination_node in passable else "svyasa_campus"

        rerouted = False
        route: list[str] = [start_node]
        travel_time = 0.0
        reason = "Current corridor passable"

        if edge_flooded or start_node != v.next_node:
            rerouted = True
            if start_node in passable and goal_node in passable and nx.has_path(passable, start_node, goal_node):
                route = list(nx.shortest_path(passable, source=start_node, target=goal_node, weight="travel_time_min"))
                travel_time = float(nx.shortest_path_length(passable, source=start_node, target=goal_node, weight="travel_time_min"))
                reason = f"Diverted around flooded edge {src_edge}->{dst_edge} via safe passable path"
            else:
                # Hold/reroute onto high-ground Koppa Ridge Bypass (928m)
                fallback_targets = ["koppa_ridge_bypass", "bannerghatta_upper", "jigani_bus_stand"]
                chosen = next((t for t in fallback_targets if t in node_ids and t in passable and nx.has_path(passable, start_node, t)), start_node)
                if chosen != start_node:
                    route = list(nx.shortest_path(passable, source=start_node, target=chosen, weight="travel_time_min"))
                    travel_time = float(nx.shortest_path_length(passable, source=start_node, target=chosen, weight="travel_time_min"))
                reason = f"Flooded corridor {src_edge}->{dst_edge} blocked; safe staging via {chosen}"
        else:
            if start_node in passable and goal_node in passable and nx.has_path(passable, start_node, goal_node):
                route = list(nx.shortest_path(passable, source=start_node, target=goal_node, weight="travel_time_min"))
                travel_time = float(nx.shortest_path_length(passable, source=start_node, target=goal_node, weight="travel_time_min"))

        latency_ms = max(0.01, (time.perf_counter() - v_t0) * 1000.0)
        results.append(
            VehicleRerouteResult(
                vehicle_id=v.vehicle_id,
                vehicle_type=v.vehicle_type,
                previous_edge=(src_edge, dst_edge),
                rerouted=rerouted,
                new_route=route,
                travel_time_min=round(travel_time, 2),
                replan_latency_ms=round(latency_ms, 4),
                reason=reason,
            )
        )

    total_latency_ms = max(0.01, (time.perf_counter() - t_start) * 1000.0)
    return FleetRerouteReport(
        stage=s,
        total_replan_latency_ms=round(total_latency_ms, 4),
        vehicles=results,
    )


def get_swarm_coordination_snapshot(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
    vehicles: list[ActiveVehicle] | tuple[ActiveVehicle, ...] = DEFAULT_VEHICLES,
) -> dict[str, Any]:
    s = clamp_stage(stage)
    reroute = reroute_active_vehicles(stage=s, vehicles=vehicles)
    comparison = compare_allocations(stage=s, depots=depots, shelters=shelters)

    vehicle_locations = [
        {
            "vehicle_id": v.vehicle_id,
            "vehicle_type": v.vehicle_type,
            "current_edge": list(v.current_edge),
            "next_node": v.next_node,
            "destination_node": v.destination_node,
            "remaining_cargo": v.remaining_cargo,
        }
        for v in vehicles
    ]

    available_and_local_supplies = [
        {
            "depot_id": d.node_id,
            "depot_name": d.name,
            "available_supplies": d.supply,
            "local_supplies": d.supply,
        }
        for d in depots
    ]

    safe_delivery_routes = [
        {
            "vehicle_id": rv.vehicle_id,
            "rerouted": rv.rerouted,
            "safe_route": rv.new_route,
            "travel_time_min": rv.travel_time_min,
            "replan_latency_ms": rv.replan_latency_ms,
        }
        for rv in reroute.vehicles
    ]

    specialised_ai_agents = [
        {
            "agent": "WeatherAndVehicleMonitorAgent",
            "role": "Monitor weather and vehicle locations across Stage 0-Stage 4 (T+0m-T+52m)",
            "active_stage": s,
            "vehicles_tracked": len(vehicle_locations),
        },
        {
            "agent": "SupplyAndLocalInventoryAgent",
            "role": "Identify available supplies and local supplies vs shelter demand",
            "total_available_supplies": sum(d.supply for d in depots),
            "total_shelter_demand": sum(sh.demand for sh in shelters),
        },
        {
            "agent": "SafeDeliveryRouteAgent",
            "role": "Determine safe delivery routes via NetworkX and Koppa Ridge Bypass (928m)",
            "total_replan_latency_ms": reroute.total_replan_latency_ms,
        },
        {
            "agent": "ReliefOrderSwarmCoordinatorAgent",
            "role": "Autonomously coordinate relief orders and deliveries through Two-Pass Leximin (SciPy HiGHS) and Gemini 2.5 Flash",
            "leximin_min_fulfillment_pct": comparison.leximin_min_fulfillment_pct,
        },
    ]

    return {
        "stage": s,
        "weather_and_vehicle_locations": vehicle_locations,
        "available_and_local_supplies": available_and_local_supplies,
        "safe_delivery_routes": safe_delivery_routes,
        "total_replan_latency_ms": reroute.total_replan_latency_ms,
        "specialised_ai_agents": specialised_ai_agents,
    }
