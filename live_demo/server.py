"""Web server of the interactive «Говорун» RCA demo.

Production-like setup (one server, two laptops with a browser):

    docker compose -f live_demo/docker-compose.yml up -d --build
    -> http://<server>:3000            Grafana (start page with both roles)
       http://<server>:3000/sim/...    this app behind the same nginx origin

Without Docker (single machine, no Grafana):

    python -m live_demo.server          # http://localhost:8000/operator , /engineer
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from live_demo.engine import ClusterSim
from live_demo.grafana_api import action_frame, build_router

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Говорун — интерактивная демонстрация RCA")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
SIM: Optional[ClusterSim] = None


def sim() -> ClusterSim:
    global SIM
    if SIM is None:
        SIM = ClusterSim()
    return SIM


app.include_router(build_router(sim), prefix="/g")


class BreakRequest(BaseModel):
    target: str               # host | switch | rack
    target_id: int
    component: str
    fault_id: str
    severity: float = 0.35


class RandomRequest(BaseModel):
    severity: float = 0.35


class FixRequest(BaseModel):
    sub: str
    node_id: int
    component: Optional[str] = None


@app.on_event("startup")
def _warm() -> None:
    sim()


@app.get("/health")
def health():
    return {"status": "ok", "ready": SIM is not None}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/operator")
def operator_page() -> FileResponse:
    return FileResponse(STATIC / "operator.html")


@app.get("/engineer")
def engineer_page() -> FileResponse:
    return FileResponse(STATIC / "engineer.html")


@app.get("/racks")
def racks_page() -> FileResponse:
    """Compact rack map embedded as a panel in the Grafana engineer dashboard."""
    return FileResponse(STATIC / "racks.html")


@app.get("/api/topology")
def topology():
    return sim().topology()


@app.get("/api/state")
async def state(role: str = Query("engineer"), since: int = Query(-1)):
    """Long-poll: returns as soon as the state version differs from ``since``."""
    s = sim()
    for _ in range(50):  # up to ~10 s
        if s.version() != since:
            break
        await asyncio.sleep(0.2)
    return s.state(role)


@app.get("/api/components/{target}/{target_id}")
def components(target: str, target_id: int):
    if target not in ("host", "switch"):
        raise HTTPException(404, "Неизвестная цель")
    try:
        return sim().components(target, target_id)
    except (IndexError, KeyError) as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/break")
def break_component(req: BreakRequest):
    try:
        return sim().break_component(req.target, req.target_id, req.component, req.fault_id, req.severity)
    except (ValueError, RuntimeError, KeyError, StopIteration) as exc:
        raise HTTPException(409, str(exc) or "Недопустимая цель")


@app.post("/api/random")
def random_break(req: RandomRequest):
    try:
        return sim().random_break(req.severity)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/reset")
def reset():
    sim().reset()
    return {"ok": True}


@app.post("/api/fix")
def fix(req: FixRequest):
    try:
        return sim().fix(req.sub, req.node_id, req.component)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.get("/act/frame")
def fix_frame(req: str = ""):
    """Embedded in the Grafana engineer dashboard; req = ${fix} = 'sub.node_id.comp.nonce'."""
    return action_frame(sim, req)


def _lan_ips() -> list[str]:
    ips: set[str] = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outbound interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main() -> int:
    p = argparse.ArgumentParser(description="Interactive Govorun RCA demo")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llm", action="store_true", help="Use Ollama/Mistral for the playbook (falls back to rules)")
    args = p.parse_args()

    import uvicorn

    global SIM
    print("Загрузка GNN и симулятора «Говоруна»...")
    SIM = ClusterSim(use_llm=args.llm or os.environ.get("LIVE_DEMO_LLM") == "1")
    print(f"Готово за {SIM.startup_s} c.\n")
    print("=" * 64)
    print(f"  Оператор: http://localhost:{args.port}/operator")
    for ip in _lan_ips():
        print(f"  Инженер (с другого ноутбука): http://{ip}:{args.port}/engineer")
    print("  Grafana: docker compose -f live_demo/docker-compose.yml up -d")
    print("=" * 64)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
