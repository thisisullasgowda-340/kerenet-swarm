"""Fair relief allocation, greedy baseline comparison, and mid-transit rerouting.

Implements:
1. Two-Pass Leximin Fair Allocation via `scipy.optimize.linprog` (`method="highs"`).
2. Greedy Nearest-Shelter Baseline Comparator with fulfillment & Gini metrics.
3. Mid-Transit Vehicle Rerouting around flooded edges with real latency timing.
"""

from __future__ import annotations

import time
from typing import Literal

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy.optimize import linprog

from app.watershed import (
    get_active_road_graph,
    validate_stage,
)


class ShelterDemand(BaseModel):
    """Relief/medical demand specification for a shelter or clinic."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    shelter_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    node_id: str = Field(..., min_length=1)
    demand: float = Field(..., gt=0.0, description="Required relief/medical units.")
    priority_weight: float = Field(default=1.0, gt=0.0)


class DepotSupply(BaseModel):
    """Supply specification for a relief depot / staging hub."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    depot_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    node_id: str = Field(..., min_length=1)
    supply: float = Field(..., ge=0.0, description="Available supply units.")


class ActiveVehicle(BaseModel):
    """In-flight truck or ambulance currently traversing a road edge."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    vehicle_id: str = Field(..., min_length=1)
    vehicle_type: Literal["ambulance", "relief_truck"] = Field(default="relief_truck")
    current_edge: tuple[str, str] = Field(..., description="(source_node, target_node) edge.")
    next_node: str = Field(..., min_length=1, description="Immediate target node at end of current_edge.")
    destination_node: str = Field(..., min_length=1, description="Intended shelter or destination node.")
    remaining_cargo: float = Field(..., ge=0.0, description="Remaining cargo/medical load.")

    @field_validator("current_edge")
    @classmethod
    def validate_edge_tuple(cls, value: tuple[str, str]) -> tuple[str, str]:
        if len(value) != 2 or not value[0] or not value[1]:
            raise ValueError("current_edge must be a non-empty (source, target) pair.")
        return value


class ShelterAllocationResult(BaseModel):
    """Allocation outcome for an individual shelter."""

    model_config = ConfigDict(frozen=True)

    shelter_id: str
    name: str
    node_id: str
    reachable: bool
    demand: float
    allocated: float
    fulfillment_ratio: float
    fulfillment_pct: float
    shortest_travel_time_min: float | None


class AllocationComparisonReport(BaseModel):
    """Comparison metrics between Two-Pass Leximin and Greedy Baseline."""

    model_config = ConfigDict(frozen=True)

    stage: int
    fairness_floor_z: float
    leximin_min_fulfillment_pct: float
    leximin_total_delivered: float
    leximin_gini_index: float
    leximin_total_weighted_time_min: float
    greedy_min_fulfillment_pct: float
    greedy_total_delivered: float
    greedy_gini_index: float
    greedy_total_weighted_time_min: float
    leximin_allocations: list[ShelterAllocationResult]
    greedy_allocations: list[ShelterAllocationResult]
    solver_status: str


class ReroutedVehicleResult(BaseModel):
    """Rerouting outcome for a single active vehicle in mid-transit."""

    model_config = ConfigDict(frozen=True)

    vehicle_id: str
    vehicle_type: str
    previous_edge: tuple[str, str]
    reroute_start_node: str
    destination_node: str
    remaining_cargo: float
    rerouted: bool
    reason: str
    rerouted_path: list[str]
    remaining_travel_time_min: float | None
    replan_latency_ms: float


class RerouteBatchReport(BaseModel):
    """Batch mid-transit rerouting report across active fleet."""

    model_config = ConfigDict(frozen=True)

    stage: int
    total_replan_latency_ms: float
    vehicles: list[ReroutedVehicleResult]


class SimulationRequestModel(BaseModel):
    """Validated payload for running fair allocation + rerouting simulation."""

    model_config = ConfigDict(frozen=True)

    stage: int = Field(default=3, ge=0, le=4)
    depots: list[DepotSupply] = Field(default_factory=lambda: list(DEFAULT_DEPOTS))
    shelters: list[ShelterDemand] = Field(default_factory=lambda: list(DEFAULT_SHELTERS))
    vehicles: list[ActiveVehicle] = Field(default_factory=lambda: list(DEFAULT_VEHICLES))

    @model_validator(mode="after")
    def validate_non_empty(self) -> "SimulationRequestModel":
        if not self.depots:
            raise ValueError("At least one depot must be provided.")
        if not self.shelters:
            raise ValueError("At least one shelter must be provided.")
        return self


DEFAULT_DEPOTS: tuple[DepotSupply, ...] = (
    DepotSupply(
        depot_id="depot_svyasa",
        name="S-VYASA Shelter & Relief Depot",
        node_id="svyasa_campus",
        supply=260.0,
    ),
    DepotSupply(
        depot_id="depot_bannerghatta",
        name="Bannerghatta Upper Staging Hub",
        node_id="bannerghatta_upper",
        supply=220.0,
    ),
)

DEFAULT_SHELTERS: tuple[ShelterDemand, ...] = (
    ShelterDemand(
        shelter_id="sh_svyasa_hostel",
        name="S-VYASA Hostel Shelter",
        node_id="svyasa_campus",
        demand=120.0,
        priority_weight=1.2,
    ),
    ShelterDemand(
        shelter_id="sh_kallubalu_rural",
        name="Kallubalu Rural Shelter",
        node_id="kallubalu_vivekananda_turn",
        demand=100.0,
        priority_weight=1.0,
    ),
    ShelterDemand(
        shelter_id="sh_jigani_town",
        name="Jigani Town Shelter",
        node_id="jigani_bus_stand",
        demand=110.0,
        priority_weight=1.0,
    ),
    ShelterDemand(
        shelter_id="sh_hulimangala_clinic",
        name="Hulimangala Clinic",
        node_id="koppa_ridge_bypass",
        demand=90.0,
        priority_weight=1.1,
    ),
)

DEFAULT_VEHICLES: tuple[ActiveVehicle, ...] = (
    ActiveVehicle(
        vehicle_id="AMB-01",
        vehicle_type="ambulance",
        current_edge=("jigani_bus_stand", "jigani_apc_circle"),
        next_node="jigani_apc_circle",
        destination_node="svyasa_campus",
        remaining_cargo=25.0,
    ),
    ActiveVehicle(
        vehicle_id="TRK-02",
        vehicle_type="relief_truck",
        current_edge=("jigani_bus_stand", "svyasa_campus"),
        next_node="svyasa_campus",
        destination_node="svyasa_campus",
        remaining_cargo=80.0,
    ),
    ActiveVehicle(
        vehicle_id="AMB-03",
        vehicle_type="ambulance",
        current_edge=("bannerghatta_upper", "koppa_ridge_bypass"),
        next_node="koppa_ridge_bypass",
        destination_node="jigani_bus_stand",
        remaining_cargo=30.0,
    ),
)


def compute_gini_index(values: list[float]) -> float:
    """Compute Gini inequality coefficient in [0.0, 1.0] for non-negative values."""
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    if np.any(arr < 0):
        raise ValueError("Gini index requires non-negative values.")
    total = float(np.sum(arr))
    if total == 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = len(sorted_arr)
    index = np.arange(1, n + 1, dtype=float)
    gini = (2.0 * np.sum(index * sorted_arr)) / (n * total) - (n + 1.0) / n
    return round(float(np.clip(gini, 0.0, 1.0)), 4)


def _shortest_path_time(
    passable_graph: nx.DiGraph,
    source_node: str,
    target_node: str,
) -> float | None:
    """Return shortest travel time (minutes) on passable_graph, or None if unreachable."""
    if source_node not in passable_graph or target_node not in passable_graph:
        return None
    if source_node == target_node:
        return 0.0
    try:
        return float(
            nx.shortest_path_length(
                passable_graph,
                source=source_node,
                target=target_node,
                weight="travel_time_min",
            )
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def solve_two_pass_leximin(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> tuple[float, list[ShelterAllocationResult], float, str]:
    """Solve Two-Pass Leximin Fair Allocation using `scipy.optimize.linprog` (HiGHS).

    Pass 1 maximizes the minimum fulfillment ratio `z` across all reachable shelters
    subject to depot supply limits, shelter demand caps, and road reachability.
    Pass 2 minimizes total travel-time-weighted delivery cost while enforcing that
    every reachable shelter achieves at least `z` (the fairness floor).

    Returns:
        Tuple of `(fairness_floor_z, shelter_results, total_weighted_time, status_message)`.
    """
    active_stage = validate_stage(stage)
    passable = get_active_road_graph(active_stage)

    num_depots = len(depots)
    num_shelters = len(shelters)

    # Pair (depot_idx, shelter_idx) -> shortest travel time if reachable
    travel_times: dict[tuple[int, int], float] = {}
    reachable_shelter_indices: list[int] = []

    for j, sh in enumerate(shelters):
        sh_reachable = False
        for i, dep in enumerate(depots):
            tt = _shortest_path_time(passable, dep.node_id, sh.node_id)
            if tt is not None:
                travel_times[(i, j)] = tt
                sh_reachable = True
        if sh_reachable:
            reachable_shelter_indices.append(j)

    if not reachable_shelter_indices:
        results = [
            ShelterAllocationResult(
                shelter_id=sh.shelter_id,
                name=sh.name,
                node_id=sh.node_id,
                reachable=False,
                demand=sh.demand,
                allocated=0.0,
                fulfillment_ratio=0.0,
                fulfillment_pct=0.0,
                shortest_travel_time_min=None,
            )
            for sh in shelters
        ]
        return 0.0, results, 0.0, "No shelters reachable under current flood stage."

    # Decision variables for Pass 1:
    # x_{i, j} for i in [0..num_depots-1], j in [0..num_shelters-1], plus scalar z at index -1.
    num_x = num_depots * num_shelters
    total_vars_p1 = num_x + 1

    def x_idx(i: int, j: int) -> int:
        return i * num_shelters + j

    # Objective Pass 1: maximize z  <=>  minimize -z
    c_p1 = np.zeros(total_vars_p1, dtype=float)
    c_p1[-1] = -1.0

    a_ub_rows: list[list[float]] = []
    b_ub_vals: list[float] = []

    # 1) Depot supply constraints: sum_j x_{i,j} <= supply_i
    for i, dep in enumerate(depots):
        row = np.zeros(total_vars_p1, dtype=float)
        for j in range(num_shelters):
            row[x_idx(i, j)] = 1.0
        a_ub_rows.append(row.tolist())
        b_ub_vals.append(float(dep.supply))

    # 2) Shelter demand upper bounds: sum_i x_{i,j} <= demand_j
    for j, sh in enumerate(shelters):
        row = np.zeros(total_vars_p1, dtype=float)
        for i in range(num_depots):
            row[x_idx(i, j)] = 1.0
        a_ub_rows.append(row.tolist())
        b_ub_vals.append(float(sh.demand))

    # 3) Fairness floor constraints on reachable shelters:
    #    -sum_i x_{i,j} + demand_j * z <= 0
    for j in reachable_shelter_indices:
        sh = shelters[j]
        row = np.zeros(total_vars_p1, dtype=float)
        for i in range(num_depots):
            row[x_idx(i, j)] = -1.0
        row[-1] = float(sh.demand)
        a_ub_rows.append(row.tolist())
        b_ub_vals.append(0.0)

    bounds_p1: list[tuple[float, float | None]] = []
    for i in range(num_depots):
        for j in range(num_shelters):
            if (i, j) in travel_times:
                bounds_p1.append((0.0, float(shelters[j].demand)))
            else:
                bounds_p1.append((0.0, 0.0))
    bounds_p1.append((0.0, 1.0))  # z in [0, 1]

    res_p1 = linprog(
        c=c_p1,
        A_ub=np.asarray(a_ub_rows, dtype=float),
        b_ub=np.asarray(b_ub_vals, dtype=float),
        bounds=bounds_p1,
        method="highs",
    )

    fairness_z = 0.0
    if res_p1.success and res_p1.x is not None:
        fairness_z = float(np.clip(res_p1.x[-1], 0.0, 1.0))

    # Pass 2: Minimize total travel-time-weighted delivery cost while enforcing
    # every reachable shelter gets >= fairness_z * demand_j.
    c_p2 = np.zeros(num_x, dtype=float)
    for i in range(num_depots):
        for j in range(num_shelters):
            tt = travel_times.get((i, j), 1e6)
            c_p2[x_idx(i, j)] = tt

    a_ub_p2: list[list[float]] = []
    b_ub_p2: list[float] = []

    # Depot supply constraints
    for i, dep in enumerate(depots):
        row = np.zeros(num_x, dtype=float)
        for j in range(num_shelters):
            row[x_idx(i, j)] = 1.0
        a_ub_p2.append(row.tolist())
        b_ub_p2.append(float(dep.supply))

    # Shelter demand upper bounds
    for j, sh in enumerate(shelters):
        row = np.zeros(num_x, dtype=float)
        for i in range(num_depots):
            row[x_idx(i, j)] = 1.0
        a_ub_p2.append(row.tolist())
        b_ub_p2.append(float(sh.demand))

    # Minimum fairness floor per reachable shelter: -sum_i x_{i,j} <= -fairness_z * demand_j
    for j in reachable_shelter_indices:
        sh = shelters[j]
        row = np.zeros(num_x, dtype=float)
        for i in range(num_depots):
            row[x_idx(i, j)] = -1.0
        a_ub_p2.append(row.tolist())
        b_ub_p2.append(-fairness_z * float(sh.demand))

    bounds_p2: list[tuple[float, float | None]] = []
    for i in range(num_depots):
        for j in range(num_shelters):
            if (i, j) in travel_times:
                bounds_p2.append((0.0, float(shelters[j].demand)))
            else:
                bounds_p2.append((0.0, 0.0))

    res_p2 = linprog(
        c=c_p2,
        A_ub=np.asarray(a_ub_p2, dtype=float),
        b_ub=np.asarray(b_ub_p2, dtype=float),
        bounds=bounds_p2,
        method="highs",
    )

    if res_p2.success and res_p2.x is not None:
        x_sol = res_p2.x
        status_msg = "Two-Pass Leximin optimal (HiGHS)"
    elif res_p1.success and res_p1.x is not None:
        x_sol = res_p1.x[:num_x]
        status_msg = "Pass-1 fairness solution retained (HiGHS)"
    else:
        x_sol = np.zeros(num_x, dtype=float)
        status_msg = f"Solver fallback: {res_p1.message}"

    shelter_results: list[ShelterAllocationResult] = []
    total_weighted_time = 0.0

    for j, sh in enumerate(shelters):
        delivered = sum(
            max(0.0, float(x_sol[x_idx(i, j)])) for i in range(num_depots)
        )
        delivered = min(delivered, sh.demand)
        ratio = delivered / sh.demand if sh.demand > 0 else 0.0
        best_tt = min(
            (travel_times[(i, j)] for i in range(num_depots) if (i, j) in travel_times),
            default=None,
        )
        for i in range(num_depots):
            if (i, j) in travel_times:
                total_weighted_time += max(0.0, float(x_sol[x_idx(i, j)])) * travel_times[(i, j)]

        shelter_results.append(
            ShelterAllocationResult(
                shelter_id=sh.shelter_id,
                name=sh.name,
                node_id=sh.node_id,
                reachable=best_tt is not None,
                demand=sh.demand,
                allocated=round(delivered, 2),
                fulfillment_ratio=round(ratio, 4),
                fulfillment_pct=round(ratio * 100.0, 2),
                shortest_travel_time_min=round(best_tt, 2) if best_tt is not None else None,
            )
        )

    return (
        round(fairness_z, 4),
        shelter_results,
        round(total_weighted_time, 2),
        status_msg,
    )


def solve_greedy_baseline(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> tuple[list[ShelterAllocationResult], float]:
    """Greedy baseline that allocates to nearest reachable shelters without a fairness floor."""
    active_stage = validate_stage(stage)
    passable = get_active_road_graph(active_stage)

    remaining_supply = {dep.depot_id: float(dep.supply) for dep in depots}
    allocated_by_shelter = {sh.shelter_id: 0.0 for sh in shelters}
    best_times: dict[str, float | None] = {sh.shelter_id: None for sh in shelters}
    total_weighted_time = 0.0

    # Candidate (travel_time, depot_idx, shelter_idx) pairs sorted by shortest travel time first
    candidates: list[tuple[float, int, int]] = []
    for i, dep in enumerate(depots):
        for j, sh in enumerate(shelters):
            tt = _shortest_path_time(passable, dep.node_id, sh.node_id)
            if tt is not None:
                candidates.append((tt, i, j))
                if best_times[sh.shelter_id] is None or tt < float(best_times[sh.shelter_id]):
                    best_times[sh.shelter_id] = tt

    candidates.sort(key=lambda item: item[0])

    for tt, i, j in candidates:
        dep = depots[i]
        sh = shelters[j]
        avail = remaining_supply[dep.depot_id]
        need = sh.demand - allocated_by_shelter[sh.shelter_id]
        if avail <= 0.0 or need <= 0.0:
            continue
        shipped = min(avail, need)
        remaining_supply[dep.depot_id] -= shipped
        allocated_by_shelter[sh.shelter_id] += shipped
        total_weighted_time += shipped * tt

    results: list[ShelterAllocationResult] = []
    for sh in shelters:
        delivered = allocated_by_shelter[sh.shelter_id]
        ratio = delivered / sh.demand if sh.demand > 0 else 0.0
        b_tt = best_times[sh.shelter_id]
        results.append(
            ShelterAllocationResult(
                shelter_id=sh.shelter_id,
                name=sh.name,
                node_id=sh.node_id,
                reachable=b_tt is not None,
                demand=sh.demand,
                allocated=round(delivered, 2),
                fulfillment_ratio=round(ratio, 4),
                fulfillment_pct=round(ratio * 100.0, 2),
                shortest_travel_time_min=round(b_tt, 2) if b_tt is not None else None,
            )
        )

    return results, round(total_weighted_time, 2)


def compare_allocations(
    stage: int,
    depots: list[DepotSupply] | tuple[DepotSupply, ...] = DEFAULT_DEPOTS,
    shelters: list[ShelterDemand] | tuple[ShelterDemand, ...] = DEFAULT_SHELTERS,
) -> AllocationComparisonReport:
    """Compare Two-Pass Leximin fair allocation against the Greedy baseline."""
    active_stage = validate_stage(stage)
    fairness_z, leximin_res, lex_time, status_msg = solve_two_pass_leximin(
        active_stage, depots=depots, shelters=shelters
    )
    greedy_res, greedy_time = solve_greedy_baseline(
        active_stage, depots=depots, shelters=shelters
    )

    lex_ratios = [r.fulfillment_ratio for r in leximin_res]
    greedy_ratios = [r.fulfillment_ratio for r in greedy_res]

    return AllocationComparisonReport(
        stage=active_stage,
        fairness_floor_z=fairness_z,
        leximin_min_fulfillment_pct=round(min(lex_ratios, default=0.0) * 100.0, 2),
        leximin_total_delivered=round(sum(r.allocated for r in leximin_res), 2),
        leximin_gini_index=compute_gini_index(lex_ratios),
        leximin_total_weighted_time_min=lex_time,
        greedy_min_fulfillment_pct=round(min(greedy_ratios, default=0.0) * 100.0, 2),
        greedy_total_delivered=round(sum(r.allocated for r in greedy_res), 2),
        greedy_gini_index=compute_gini_index(greedy_ratios),
        greedy_total_weighted_time_min=greedy_time,
        leximin_allocations=leximin_res,
        greedy_allocations=greedy_res,
        solver_status=status_msg,
    )


def reroute_active_vehicles(
    stage: int,
    vehicles: list[ActiveVehicle] | tuple[ActiveVehicle, ...] = DEFAULT_VEHICLES,
) -> RerouteBatchReport:
    """Reroute mid-transit vehicles around flooded edges for the active stage.

    Dynamically removes flooded edges for `stage`, treats each vehicle's `next_node`
    as its temporary start point, computes the safest shortest path via
    `networkx.shortest_path`, and records actual `replan_latency_ms`.
    """
    active_stage = validate_stage(stage)
    batch_start = time.perf_counter()

    passable_graph = get_active_road_graph(active_stage)
    vehicle_reports: list[ReroutedVehicleResult] = []

    for veh in vehicles:
        veh_start = time.perf_counter()
        src_edge_u, src_edge_v = veh.current_edge

        # Check if current edge is flooded in the passable graph
        current_edge_passable = passable_graph.has_edge(src_edge_u, src_edge_v)
        temp_start = veh.next_node

        if temp_start not in passable_graph:
            # If next_node itself is flooded at this stage, fall back to source node if passable
            if src_edge_u in passable_graph:
                temp_start = src_edge_u
            else:
                elapsed_ms = (time.perf_counter() - veh_start) * 1000.0
                vehicle_reports.append(
                    ReroutedVehicleResult(
                        vehicle_id=veh.vehicle_id,
                        vehicle_type=veh.vehicle_type,
                        previous_edge=veh.current_edge,
                        reroute_start_node=veh.next_node,
                        destination_node=veh.destination_node,
                        remaining_cargo=veh.remaining_cargo,
                        rerouted=False,
                        reason=(
                            f"Both next_node '{veh.next_node}' and origin '{src_edge_u}' "
                            f"are flooded at stage {active_stage}; holding at high ground."
                        ),
                        rerouted_path=[],
                        remaining_travel_time_min=None,
                        replan_latency_ms=round(elapsed_ms, 4),
                    )
                )
                continue

        if veh.destination_node not in passable_graph:
            elapsed_ms = (time.perf_counter() - veh_start) * 1000.0
            vehicle_reports.append(
                ReroutedVehicleResult(
                    vehicle_id=veh.vehicle_id,
                    vehicle_type=veh.vehicle_type,
                    previous_edge=veh.current_edge,
                    reroute_start_node=temp_start,
                    destination_node=veh.destination_node,
                    remaining_cargo=veh.remaining_cargo,
                    rerouted=False,
                    reason=(
                        f"Destination '{veh.destination_node}' is flooded/inundated at "
                        f"stage {active_stage}; staging at nearest passable node '{temp_start}'."
                    ),
                    rerouted_path=[temp_start],
                    remaining_travel_time_min=None,
                    replan_latency_ms=round(elapsed_ms, 4),
                )
            )
            continue

        try:
            path = nx.shortest_path(
                passable_graph,
                source=temp_start,
                target=veh.destination_node,
                weight="travel_time_min",
            )
            travel_time = float(
                nx.shortest_path_length(
                    passable_graph,
                    source=temp_start,
                    target=veh.destination_node,
                    weight="travel_time_min",
                )
            )
            elapsed_ms = (time.perf_counter() - veh_start) * 1000.0
            reason = (
                f"Current edge {veh.current_edge} flooded at stage {active_stage}; "
                f"rerouted from '{temp_start}' -> {path}."
                if not current_edge_passable
                else f"Active edge passable; verified shortest path from '{temp_start}' -> {path}."
            )
            vehicle_reports.append(
                ReroutedVehicleResult(
                    vehicle_id=veh.vehicle_id,
                    vehicle_type=veh.vehicle_type,
                    previous_edge=veh.current_edge,
                    reroute_start_node=temp_start,
                    destination_node=veh.destination_node,
                    remaining_cargo=veh.remaining_cargo,
                    rerouted=True,
                    reason=reason,
                    rerouted_path=path,
                    remaining_travel_time_min=round(travel_time, 2),
                    replan_latency_ms=round(elapsed_ms, 4),
                )
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            elapsed_ms = (time.perf_counter() - veh_start) * 1000.0
            vehicle_reports.append(
                ReroutedVehicleResult(
                    vehicle_id=veh.vehicle_id,
                    vehicle_type=veh.vehicle_type,
                    previous_edge=veh.current_edge,
                    reroute_start_node=temp_start,
                    destination_node=veh.destination_node,
                    remaining_cargo=veh.remaining_cargo,
                    rerouted=False,
                    reason=(
                        f"No flood-free path from '{temp_start}' to '{veh.destination_node}' "
                        f"at stage {active_stage}."
                    ),
                    rerouted_path=[],
                    remaining_travel_time_min=None,
                    replan_latency_ms=round(elapsed_ms, 4),
                )
            )

    total_ms = (time.perf_counter() - batch_start) * 1000.0
    return RerouteBatchReport(
        stage=active_stage,
        total_replan_latency_ms=round(total_ms, 4),
        vehicles=vehicle_reports,
    )
