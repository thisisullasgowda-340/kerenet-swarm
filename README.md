# KereNet Swarm — Cascading Flood & Fair Relief Logistics Engine

**Hackathon:** PromptWars × NIAT S-VYASA  
**Target Watershed:** S-VYASA Prashanti Kutiram, Ragihalli, Kallubalu, Koppa Ridge & Jigani (Bengaluru, Karnataka, India)

---

## 1. System Overview & Architectural Thesis

In cascading dam/bund-breach disasters across undulating peri-urban watersheds, **naive shortest-path routing and greedy nearest-first relief dispatch fail catastrophically**:

1. **Gravitational Domino Effect:** Water flows downhill from higher catchments (`965m`–`975m`) into low-lying bottlenecks (`896m`–`906m`), severing roads sequentially across four cascade stages (`T+0m` to `T+52m`).
2. **The Golden Hour Entrapment Trap:** Ambulances and relief trucks dispatched after `T+18m` that descend toward low-lying crossings or industrial choke points risk becoming trapped in floodwater and washout gridlock instead of holding high ground on **Koppa Ridge Bypass (`928m`)**.
3. **Greedy Starvation vs. Leximin Fairness:** Greedy dispatch starves remote or contested shelters once supply becomes scarce. **KereNet Swarm** solves a **Two-Pass Leximin Linear Program** via **SciPy (`scipy.optimize.linprog` with the `HiGHS` LP solver)** to first maximize the worst-case shelter fulfillment floor $z$, and then minimize total travel-time-weighted delivery cost while locking in that fairness floor.
4. **Physics-Gated AI Commander:** Natural-language operator overrides are parsed via the **Gemini 2.5 Flash REST API** (`gemini-2.5-flash:generateContent`) and deterministically validated against the active flood-stage graph (`networkx.DiGraph`) before any override is accepted.
5. **Monitor weather and vehicle locations:** Continuously monitor weather flood-stage progression (Stage 0–Stage 4, T+0m–T+52m) and live vehicle locations (current_edge, next_node, destination_node, remaining_cargo) across the S-VYASA/Jigani watershed.
6. **Identify available supplies and local supplies:** Tracks available supplies and local supplies across staging depots (svyasa_campus, bannerghatta_upper) against shelter demand (S-VYASA Hostel Shelter, Kallubalu Rural Shelter, Jigani Town Shelter, Hulimangala Clinic).
7. **Determine safe delivery routes:** Dynamically filters flooded roads and determines safe delivery routes via NetworkX shortest-path routing onto Koppa Ridge Bypass (928m) with sub-millisecond replan latency and Golden Hour trap alerts.
8. **Autonomously coordinate relief orders and deliveries through a collaborative network of specialised AI agents:** Uses Two-Pass Leximin (SciPy HiGHS) optimization and Gemini 2.5 Flash physics-validated command parsing to autonomously coordinate relief orders and deliveries through a collaborative network of specialised AI agents.
---

## 2. Real-World Watershed Coordinates & 4-Stage Flood Cascade

All 10 nodes in `app/watershed.py` use geodetic WGS-84 coordinates (`lat`, `lng`) and mean-sea-level elevations (`elevation_m`) around S-VYASA Prashanti Kutiram and Jigani:

| Node ID | Location Name | Latitude | Longitude | Elevation (MSL) | Operational Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bannerghatta_upper` | Bannerghatta Upper | `12.8008` | `77.5755` | `975m` | Upper staging depot |
| `ragihalli_catchment` | Ragihalli Catchment | `12.7389` | `77.5744` | `965m` | Breach surge origin (`Stage 1`) |
| `ragihalli_bends` | Ragihalli Bends | `12.7485` | `77.5960` | `935m` | Bend inundation (`Stage 2`) |
| `koppa_ridge_bypass` | Koppa Ridge Bypass | `12.7920` | `77.6280` | `928m` | High-ground emergency bypass |
| `kallubalu_vivekananda_turn` | Kallubalu Vivekananda Turn | `12.7560` | `77.6190` | `920m` | Main-gate cutoff approach (`Stage 2`) |
| `svyasa_campus` | S-VYASA Prashanti Kutiram Campus | `12.7567` | `77.6248` | `918m` | Critical shelter + relief depot |
| `jigani_bus_stand` | Jigani Bus Stand | `12.7798` | `77.6355` | `906m` | Town shelter & transit hub |
| `jigani_apc_circle` | Jigani APC Circle | `12.7835` | `77.6426` | `905m` | Industrial bottleneck (`Stage 3`) |
| `jigani_industrial_phase2` | Jigani Industrial Phase 2 | `12.7861` | `77.6386` | `904m` | Washout gridlock zone (`Stage 3`) |
| `jigani_tank_anekal_culvert` | Jigani Tank – Anekal Culvert | `12.7750` | `77.6450` | `896m` | Southern culvert severance (`Stage 4`) |

### Cascading Timeline (`app/watershed.py`)
* **Stage 0 (Baseline):** All corridors open; sensors nominal.
* **Stage 1 (`T+0m`):** Ragihalli bund breach initiates surge from `ragihalli_catchment` (`12.7389, 77.5744`, `965m`) toward `ragihalli_bends`.
* **Stage 2 (`T+18m`):** Floods `ragihalli_bends` and `kallubalu_vivekananda_turn` (`12.7560, 77.6190`, `920m`), isolating the direct approach to `svyasa_campus` (`12.7567, 77.6248`, `918m`).
* **Stage 3 (`T+34m`):** Floods `jigani_apc_circle` (`12.7835, 77.6426`, `905m`) and `jigani_industrial_phase2` (`12.7861, 77.6386`, `904m`) with ~2 ft water and oil washout gridlock.
* **Stage 4 (`T+52m`):** Floods `jigani_tank_anekal_culvert` (`12.7750, 77.6450`, `896m`), severing the southern Anekal highway corridor.

---

## 3. Repository Structure & Technical Stack

```text
kerenet-swarm/
├── app/
│   ├── __init__.py
│   ├── watershed.py      # WGS-84 nodes, elevations, NetworkX DiGraph, 4-stage cascade & Golden Hour detector
│   ├── solver.py         # Two-Pass Leximin (SciPy HiGHS), Greedy baseline, Gini index & mid-transit rerouter
│   └── main.py           # FastAPI app, REST endpoints, Gemini 2.5 Flash parser + physics guard & Supabase logger
├── static/
│   └── index.html        # WCAG AAA dark command-center UI (Tailwind CSS, Leaflet GridLayer, Chart.js)
├── tests/
│   └── test_swarm.py     # Pytest suite for elevation gradient, flood stages, Leximin vs Greedy, reroute & physics guard
├── Dockerfile            # Python 3.11-slim container exposing port 8080
├── requirements.txt      # fastapi, uvicorn, pydantic, scipy, networkx, httpx, pytest
└── README.md
