from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from app.solver import (
    DEFAULT_DEPOTS,
    DEFAULT_SHELTERS,
    DEFAULT_VEHICLES,
    ActiveVehicle,
    DepotSupply,
    ShelterDemand,
    compare_allocations,
    get_swarm_coordination_snapshot,
    reroute_active_vehicles,
)
from app.watershed import (
    STAGE_DESCRIPTIONS,
    WATERSHED_EDGES,
    WATERSHED_NODES,
    clamp_stage,
    get_elevation_profile,
    get_golden_hour_status,
    is_edge_flooded,
    is_node_flooded,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="KereNet Swarm — Autonomous Emergency Response & Supply Chain Logistics Swarm",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class DepotInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    name: str
    supply: float = Field(ge=0.0)


class ShelterInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    name: str
    demand: float = Field(gt=0.0)


class VehicleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vehicle_id: str
    vehicle_type: str = "Relief Truck"
    current_edge: tuple[str, str]
    next_node: str
    destination_node: str
    remaining_cargo: float = Field(ge=0.0, default=25.0)


class SimulationRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stage: int = Field(default=0, ge=0, le=4)
    depots: list[DepotInput] | None = None
    shelters: list[ShelterInput] | None = None
    vehicles: list[VehicleInput] | None = None


class CommanderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1, max_length=1000)
    stage: int = Field(default=0, ge=0, le=4)
    vehicle_id: str = "AMB-TRAUMA-01"


def _serialize_state(stage: int) -> dict[str, Any]:
    s = clamp_stage(stage)
    nodes_payload = [
        {
            "id": n.node_id,
            "label": n.name,
            "lat": n.lat,
            "lng": n.lng,
            "elevation_m": n.elevation_m,
            "role": n.role,
            "flood_threshold_stage": n.flood_threshold_stage,
            "flooded": is_node_flooded(n, s),
        }
        for n in WATERSHED_NODES
    ]
    edges_payload = [
        {
            "source": e.source,
            "target": e.target,
            "road_name": e.road_name,
            "travel_time_min": e.travel_time_min,
            "flood_threshold_stage": e.flood_threshold_stage,
            "flooded": is_edge_flooded(e, s),
            "hazard_note": e.hazard_note,
        }
        for e in WATERSHED_EDGES
    ]
    reroute = reroute_active_vehicles(stage=s)
    return {
        "stage": s,
        "stage_info": STAGE_DESCRIPTIONS[s],
        "nodes": nodes_payload,
        "edges": edges_payload,
        "elevation_profile": get_elevation_profile(s),
        "active_vehicles": [asdict(v) for v in DEFAULT_VEHICLES],
        "reroute_preview": asdict(reroute),
        "golden_hour": get_golden_hour_status(s),
        "swarm_coordination": get_swarm_coordination_snapshot(stage=s),
    }


def _parse_override_with_gemini(command: str, stage: int) -> tuple[dict[str, Any], str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        prompt = (
            f"Flood cascade stage is {stage} (0 to 4). Parse this disaster commander instruction into JSON "
            f"with keys: intent (string), requested_edges (list of [src, dst] pairs), requested_nodes (list of node_ids), "
            f"priority_target (string or null), rationale (string). Return ONLY valid JSON.\nCommand: {command}"
        )
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
            if resp.status_code == 200:
                data = resp.json()
                raw_text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    if isinstance(parsed, dict):
                        return parsed, "gemini-2.5-flash"
        except Exception:
            pass

    lower = command.lower()
    requested_edges: list[list[str]] = []
    requested_nodes: list[str] = []
    if "apc circle" in lower or "jigani_apc_circle" in lower:
        requested_edges.append(["jigani_bus_stand", "jigani_apc_circle"])
        requested_nodes.append("jigani_apc_circle")
    if "kallubalu" in lower or "vivekananda" in lower:
        requested_edges.append(["ragihalli_bends", "kallubalu_vivekananda_turn"])
        requested_edges.append(["kallubalu_vivekananda_turn", "svyasa_campus"])
        requested_nodes.append("kallubalu_vivekananda_turn")
    if "koppa" in lower or "bypass" in lower:
        requested_nodes.append("koppa_ridge_bypass")
    if "s-vyasa" in lower or "svyasa" in lower:
        requested_nodes.append("svyasa_campus")

    return (
        {
            "intent": "commander_override",
            "requested_edges": requested_edges,
            "requested_nodes": requested_nodes,
            "priority_target": "svyasa_campus" if "svyasa" in lower else None,
            "rationale": f"Evaluated '{command}' at flood stage {stage}.",
        },
        "deterministic-parser",
    )


def _validate_override_against_physics(parsed: dict[str, Any], stage: int) -> tuple[bool, list[str], str]:
    s = clamp_stage(stage)
    violations: list[str] = []

    edge_lookup = {(e.source, e.target): e for e in WATERSHED_EDGES}
    node_lookup = {n.node_id: n for n in WATERSHED_NODES}

    for item in parsed.get("requested_edges") or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            src, dst = str(item[0]), str(item[1])
            edge = edge_lookup.get((src, dst))
            if edge and is_edge_flooded(edge, s):
                violations.append(f"Edge {src} -> {dst} ({edge.road_name}) is flooded at Stage {s} ({edge.hazard_note}).")

    for nid in parsed.get("requested_nodes") or []:
        node = node_lookup.get(str(nid))
        if node and is_node_flooded(node, s):
            violations.append(f"Node {node.node_id} ({node.name}) is flooded at Stage {s}.")

    if violations:
        explanation = (
            f"Override rejected by flood-physics validator at Stage {s}: "
            + " ".join(violations)
            + " Reroute via koppa_ridge_bypass (928m)."
        )
        return False, violations, explanation

    explanation = (
        f"Override approved at Stage {s}: requested corridor satisfies flood-physics constraints. "
        f"{parsed.get('rationale', '')}"
    ).strip()
    return True, [], explanation


def _log_simulation_to_supabase(payload: dict[str, Any]) -> str:
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_key = os.getenv("SUPABASE_KEY", "").strip()
    if supabase_url and supabase_key:
        try:
            with httpx.Client(timeout=6.0) as client:
                resp = client.post(
                    f"{supabase_url}/rest/v1/simulation_runs",
                    headers={
                        "apikey": supabase_key,
                        "Authorization": f"Bearer {supabase_key}",
                        "Content-Type": "application/json",
                        "Prefer": "return=minimal",
                    },
                    json={"stage": payload.get("stage"), "summary": payload.get("comparison", {})},
                )
            if resp.status_code in (200, 201, 204):
                return "supabase"
        except Exception:
            pass
    return "local-memory"


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/state")
def api_state(stage: int = Query(default=0, ge=0, le=4)) -> dict[str, Any]:
    return _serialize_state(stage)


@app.get("/api/swarm-coordination")
def api_swarm_coordination(stage: int = Query(default=0, ge=0, le=4)) -> dict[str, Any]:
    return get_swarm_coordination_snapshot(stage=clamp_stage(stage))


@app.post("/api/simulate")
def api_simulate(req: SimulationRequestModel) -> dict[str, Any]:
    s = clamp_stage(req.stage)
    depots = (
        [DepotSupply(d.node_id, d.name, d.supply) for d in req.depots]
        if req.depots is not None
        else list(DEFAULT_DEPOTS)
    )
    shelters = (
        [ShelterDemand(sh.node_id, sh.name, sh.demand) for sh in req.shelters]
        if req.shelters is not None
        else list(DEFAULT_SHELTERS)
    )
    vehicles = (
        [
            ActiveVehicle(
                v.vehicle_id,
                v.vehicle_type,
                v.current_edge,
                v.next_node,
                v.destination_node,
                v.remaining_cargo,
            )
            for v in req.vehicles
        ]
        if req.vehicles is not None
        else list(DEFAULT_VEHICLES)
    )

    comparison = compare_allocations(stage=s, depots=depots, shelters=shelters)
    reroute = reroute_active_vehicles(stage=s, vehicles=vehicles)
    swarm_snapshot = get_swarm_coordination_snapshot(
        stage=s, depots=depots, shelters=shelters, vehicles=vehicles
    )

    response_payload = {
        "stage": s,
        "comparison": {
            "stage": comparison.stage,
            "leximin_min_fulfillment_pct": comparison.leximin_min_fulfillment_pct,
            "greedy_min_fulfillment_pct": comparison.greedy_min_fulfillment_pct,
            "leximin_total_delivered": comparison.leximin_total_delivered,
            "greedy_total_delivered": comparison.greedy_total_delivered,
            "leximin_gini_index": comparison.leximin_gini_index,
            "greedy_gini_index": comparison.greedy_gini_index,
            "leximin_allocations": [asdict(a) for a in comparison.leximin_allocations],
            "greedy_allocations": [asdict(a) for a in comparison.greedy_allocations],
        },
        "reroute": asdict(reroute),
        "swarm_coordination": swarm_snapshot,
    }
    response_payload["telemetry_sink"] = _log_simulation_to_supabase(response_payload)
    return response_payload


@app.post("/api/commander")
def api_commander(req: CommanderRequest) -> dict[str, Any]:
    s = clamp_stage(req.stage)
    parsed, source = _parse_override_with_gemini(req.command, s)
    accepted, violations, explanation = _validate_override_against_physics(parsed, s)
    return {
        "accepted": accepted,
        "stage": s,
        "vehicle_id": req.vehicle_id,
        "source": source,
        "parsed_override": parsed,
        "physics_violations": violations,
        "ai_explanation": explanation,
    }
