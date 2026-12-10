"""FastAPI entry point and REST endpoints for KereNet Swarm.

Serves `static/index.html` at `/` and provides:
- `GET /api/state?stage=0`
- `POST /api/simulate`
- `POST /api/commander`
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from app.solver import (
    DEFAULT_VEHICLES,
    ActiveVehicle,
    SimulationRequestModel,
    compare_allocations,
    reroute_active_vehicles,
)
from app.watershed import (
    STAGE_DEFINITIONS,
    build_watershed_graph,
    detect_golden_hour_trap,
    validate_stage,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX_PATH = BASE_DIR / "static" / "index.html"

GEMINI_FLASH_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)

_LOCAL_SIMULATION_LOG: list[dict[str, Any]] = []

app = FastAPI(
    title="KereNet Swarm Disaster-Logistics API",
    version="1.0.0",
    description=(
        "Cascading flood simulation, Two-Pass Leximin fair relief allocation, "
        "mid-transit rerouting, and physics-validated AI commander for S-VYASA."
    ),
)


class CommanderRequest(BaseModel):
    """Natural-language command payload for `/api/commander`."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    command: str = Field(..., min_length=1, max_length=1000)
    stage: int = Field(default=3, ge=0, le=4)
    vehicle_id: str | None = Field(default="AMB-01")


class CommanderResponse(BaseModel):
    """Structured response from `/api/commander` after flood-physics validation."""

    model_config = ConfigDict(frozen=True)

    accepted: bool
    stage: int
    parsed_override: dict[str, Any]
    physics_violations: list[str]
    ai_explanation: str
    source: str


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output text."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed Gemini output was not a JSON object.")
    return parsed


def _heuristic_parse_command(command: str, stage: int) -> dict[str, Any]:
    """Deterministic fallback parser when GEMINI_API_KEY is not configured."""
    lower = command.lower()
    requested_edges: list[list[str]] = []

    edge_patterns: list[tuple[str, tuple[str, str]]] = [
        ("apc circle", ("jigani_bus_stand", "jigani_apc_circle")),
        ("apc", ("jigani_bus_stand", "jigani_apc_circle")),
        ("industrial phase 2", ("jigani_apc_circle", "jigani_industrial_phase2")),
        ("phase 2", ("jigani_apc_circle", "jigani_industrial_phase2")),
        ("kallubalu", ("kallubalu_vivekananda_turn", "svyasa_campus")),
        ("ragihalli bends", ("ragihalli_bends", "kallubalu_vivekananda_turn")),
        ("anekal culvert", ("jigani_apc_circle", "jigani_tank_anekal_culvert")),
        ("koppa ridge", ("bannerghatta_upper", "koppa_ridge_bypass")),
    ]
    for keyword, edge_pair in edge_patterns:
        if keyword in lower:
            requested_edges.append([edge_pair[0], edge_pair[1]])

    target_node = "svyasa_campus"
    if "jigani" in lower and "svyasa" not in lower:
        target_node = "jigani_bus_stand"
    elif "hulimangala" in lower or "clinic" in lower:
        target_node = "koppa_ridge_bypass"

    return {
        "action": "reroute_or_override",
        "stage": stage,
        "requested_edges": requested_edges,
        "target_node": target_node,
        "allow_flooded_override": "force" in lower or "override" in lower or "ignore flood" in lower,
    }


async def _call_gemini_commander(command: str, stage: int) -> tuple[dict[str, Any], str]:
    """Call Gemini 2.5 Flash REST API via `GEMINI_API_KEY` to parse override JSON."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _heuristic_parse_command(command, stage), "deterministic_fallback (no GEMINI_API_KEY)"

    prompt = (
        "You are a disaster-logistics command parser for KereNet Swarm at S-VYASA (Bengaluru). "
        "Parse the operator's natural-language command into strict JSON with keys: "
        '"action" (string), "stage" (int 0..4), "requested_edges" (list of [source, target] '
        'node pairs), "target_node" (string), and "allow_flooded_override" (boolean).\n'
        f"Active flood stage: {stage}\n"
        f"Operator command: {command}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(
                GEMINI_FLASH_URL,
                params={"key": api_key},
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
            candidates = body.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            raw_text = "".join(str(p.get("text", "")) for p in parts)
            parsed = _extract_json_block(raw_text)
            return parsed, "gemini-2.5-flash"
    except Exception:
        return _heuristic_parse_command(command, stage), "deterministic_fallback (gemini_error)"


def _validate_against_flood_physics(
    stage: int,
    parsed_override: dict[str, Any],
) -> tuple[bool, list[str], str]:
    """Reject overrides that attempt to use flooded edges or inundated nodes."""
    graph = build_watershed_graph(stage)
    violations: list[str] = []

    raw_edges = parsed_override.get("requested_edges")
    if isinstance(raw_edges, list):
        for item in raw_edges:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                u, v = str(item[0]), str(item[1])
                if graph.has_edge(u, v) and graph.edges[u, v].get("flooded", False):
                    thresh = graph.edges[u, v].get("flood_threshold_stage")
                    note = graph.edges[u, v].get("hazard_note", "")
                    violations.append(
                        f"Edge ({u} -> {v}) is FLOODED at Stage {stage} "
                        f"(threshold Stage {thresh}; {note})."
                    )
                elif graph.has_node(u) and graph.nodes[u].get("flooded", False):
                    violations.append(f"Origin node '{u}' is FLOODED at Stage {stage}.")
                elif graph.has_node(v) and graph.nodes[v].get("flooded", False):
                    violations.append(f"Target node '{v}' is FLOODED at Stage {stage}.")

    target_node = parsed_override.get("target_node")
    if isinstance(target_node, str) and graph.has_node(target_node):
        if graph.nodes[target_node].get("flooded", False):
            violations.append(
                f"Target node '{target_node}' is inundated at Stage {stage}."
            )

    if violations:
        explanation = (
            f"OVERRIDE REJECTED by Flood Physics Guard (Stage {stage}): "
            + " ".join(violations)
            + " Route ambulances and relief trucks via koppa_ridge_bypass (928m) instead."
        )
        return False, violations, explanation

    explanation = (
        f"OVERRIDE VALIDATED at Stage {stage}: requested corridor/node passes flood-physics "
        "checks and remains above critical inundation thresholds."
    )
    return True, [], explanation


async def _log_simulation_to_supabase(record: dict[str, Any]) -> dict[str, Any]:
    """Persist simulation run to Supabase REST API if configured; fallback locally."""
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_key = os.getenv("SUPABASE_KEY", "").strip()

    if supabase_url and supabase_key:
        endpoint = f"{supabase_url}/rest/v1/simulation_runs"
        headers = {
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(endpoint, headers=headers, json=record)
                resp.raise_for_status()
                return {"persisted": True, "backend": "supabase_rest"}
        except Exception as exc:
            _LOCAL_SIMULATION_LOG.append(record)
            return {
                "persisted": True,
                "backend": "local_fallback",
                "fallback_reason": str(exc),
            }

    _LOCAL_SIMULATION_LOG.append(record)
    return {"persisted": True, "backend": "local_fallback"}


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> Any:
    """Serve `static/index.html` if present, otherwise return a minimal status page."""
    if STATIC_INDEX_PATH.is_file():
        return FileResponse(STATIC_INDEX_PATH, media_type="text/html")
    return HTMLResponse(
        content=(
            "<!doctype html><html><head><title>KereNet Swarm</title></head>"
            "<body><h1>KereNet Swarm API</h1><p>Backend running. Place UI at static/index.html.</p></body></html>"
        ),
        status_code=200,
    )


@app.get("/api/state")
async def get_state(stage: int = Query(default=0, ge=0, le=4)) -> dict[str, Any]:
    """Return watershed nodes, edges, elevation profile, active vehicles, and Golden Hour status."""
    try:
        active_stage = validate_stage(stage)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    graph = build_watershed_graph(active_stage)
    nodes = [{"id": node_id, **attrs} for node_id, attrs in graph.nodes(data=True)]
    edges = [
        {"source": u, "target": v, **attrs}
        for u, v, attrs in graph.edges(data=True)
    ]
    elevation_profile = sorted(
        [
            {
                "node_id": n["id"],
                "label": n["label"],
                "elevation_m": n["elevation_m"],
                "role": n["role"],
                "flooded": n["flooded"],
            }
            for n in nodes
        ],
        key=lambda item: float(item["elevation_m"]),
        reverse=True,
    )
    golden_hour = detect_golden_hour_trap(active_stage)
    reroute_preview = reroute_active_vehicles(active_stage, vehicles=list(DEFAULT_VEHICLES))

    return {
        "stage": active_stage,
        "stage_info": STAGE_DEFINITIONS[active_stage].model_dump(),
        "nodes": nodes,
        "edges": edges,
        "elevation_profile": elevation_profile,
        "active_vehicles": [v.model_dump() for v in DEFAULT_VEHICLES],
        "reroute_preview": reroute_preview.model_dump(),
        "golden_hour": golden_hour.model_dump(),
    }


@app.post("/api/simulate")
async def run_simulation(payload: SimulationRequestModel) -> dict[str, Any]:
    """Run Two-Pass Leximin vs Greedy comparison + mid-transit reroute and log result."""
    active_stage = validate_stage(payload.stage)
    comparison = compare_allocations(
        stage=active_stage,
        depots=payload.depots,
        shelters=payload.shelters,
    )
    reroute_report = reroute_active_vehicles(
        stage=active_stage,
        vehicles=payload.vehicles,
    )
    golden_hour = detect_golden_hour_trap(active_stage)

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": active_stage,
        "fairness_floor_z": comparison.fairness_floor_z,
        "leximin_min_fulfillment_pct": comparison.leximin_min_fulfillment_pct,
        "greedy_min_fulfillment_pct": comparison.greedy_min_fulfillment_pct,
        "leximin_gini_index": comparison.leximin_gini_index,
        "greedy_gini_index": comparison.greedy_gini_index,
        "total_replan_latency_ms": reroute_report.total_replan_latency_ms,
    }
    persistence_info = await _log_simulation_to_supabase(record)

    return {
        "stage": active_stage,
        "comparison": comparison.model_dump(),
        "reroute": reroute_report.model_dump(),
        "golden_hour": golden_hour.model_dump(),
        "persistence": persistence_info,
    }


@app.post("/api/commander", response_model=CommanderResponse)
async def commander_override(payload: CommanderRequest) -> CommanderResponse:
    """Parse natural-language command via Gemini 2.5 Flash and validate against flood physics."""
    active_stage = validate_stage(payload.stage)
    parsed_override, source = await _call_gemini_commander(payload.command, active_stage)
    parsed_stage = parsed_override.get("stage", active_stage)
    if isinstance(parsed_stage, int) and 0 <= parsed_stage <= 4:
        active_stage = parsed_stage

    accepted, violations, explanation = _validate_against_flood_physics(
        stage=active_stage,
        parsed_override=parsed_override,
    )

    return CommanderResponse(
        accepted=accepted,
        stage=active_stage,
        parsed_override=parsed_override,
        physics_violations=violations,
        ai_explanation=explanation,
        source=source,
    )
