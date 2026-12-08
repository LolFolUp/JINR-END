"""Grafana-facing endpoints (Infinity datasource, flat JSON arrays).

Mounted under ``/g`` by ``live_demo.server``. Everything here is the *engineer*
view: no ground truth is ever returned. ``action_frame`` (served at ``/act/frame``)
performs the repairs requested by the «починить» data links, see below.
"""

from __future__ import annotations

import html
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse

from live_demo.govorun import RACKS, SPINES, SUBSYSTEM_RU

ACTIONS_RU = {
    "CHECK_METRICS": "Проверить метрики", "ISOLATE_NODE": "Изолировать узел", "RESTART_SERVICE": "Перезапустить сервис",
    "MIGRATE_JOB": "Мигрировать задачи", "NOTIFY_OPERATOR": "Оповестить дежурного",
    "SCHEDULE_MAINTENANCE": "Запланировать обслуживание", "APPLY_QOS": "Применить QoS",
}
PRIORITY_RU = {1: "CRITICAL", 2: "HIGH", 3: "NORMAL"}
STATUS_RU = {"healthy": "НОРМА", "propagating": "НОРМА", "incident": "ИНЦИДЕНТ", "resolved": "УСТРАНЁН"}


def build_router(get_sim: Callable[[], Any]) -> APIRouter:
    r = APIRouter()

    def resolve(target: str) -> Tuple[str, int]:
        """'auto' | hostname | leaf-N | rack-N  ->  (target kind, id). Spines fall back to 'auto'."""
        sim = get_sim()
        status, inc, _ = sim.current()
        if target.startswith("rack-") and target[5:].isdigit() and 1 <= int(target[5:]) <= len(RACKS):
            return "switch", int(target[5:]) - 1     # rack aggregate in the node graph -> its leaf switch
        if target in ("", "auto", "$host") or target in SPINES:
            if inc and status in ("incident", "resolved"):
                top = inc["top"][0]
                return top["target"], top["node_id"]
            return "host", 0
        if target in sim.gov.by_name:
            return "host", sim.gov.by_name[target].idx
        for i in range(len(RACKS)):
            if target == sim.gov.leaf_name(i):
                return "switch", i
        raise HTTPException(404, f"Неизвестный узел {target}")

    @r.get("/summary")
    def summary() -> List[Dict[str, Any]]:
        sim = get_sim()
        status, inc, _ = sim.current()
        row: Dict[str, Any] = {
            "status": STATUS_RU[status], "status_code": {"healthy": 0, "propagating": 0, "incident": 2, "resolved": 1}[status],
            "incident_id": "—", "elapsed_s": 0, "rc": "—", "rc_place": "—", "confidence": 0.0,
            "fault": "—", "jobs_at_risk": 0, "attempts": 0, "gnn_ms": 0, "candidates": 0,
            "nodes": len(sim.gov.hosts), "jobs": sim.topology()["num_jobs"],
        }
        if inc and status in ("incident", "resolved"):
            top = inc["top"][0]
            elapsed = (inc["resolved"]["elapsed_s"] if status == "resolved" and inc.get("resolved")
                       else time.time() - inc["detected_at"])
            row.update({
                "incident_id": inc["incident_id"], "elapsed_s": round(elapsed),
                "rc": top["label"], "rc_place": top["place"], "confidence": inc["confidence"],
                "fault": inc["fault_guess"][0]["label"] if inc["fault_guess"] else "—",
                "jobs_at_risk": inc["jobs_at_risk"], "attempts": len(inc["attempts"]),
                "gnn_ms": inc["inference_ms"], "candidates": inc["candidate_count"],
            })
        return [row]

    @r.get("/rca")
    def rca() -> List[Dict[str, Any]]:
        sim = get_sim()
        status, inc, _ = sim.current()
        if not inc or status not in ("incident", "resolved"):
            return []
        wrong = {(a["sub"], a["node_id"]) for a in inc["attempts"] if not a["correct"] and not a.get("component")}
        rows = []
        for c in inc["top"]:
            rows.append({
                "rank": c["rank"], "label": c["label"], "place": c["place"], "sub": c["sub"], "sub_ru": c["sub_ru"],
                "node_id": c["node_id"], "rack": c["rack"], "score": c["score"],
                "metrics": ", ".join(f"{k} {v:+.1f}σ" for k, v in c["key_metrics"].items()),
                "action": "проверено — не причина" if (c["sub"], c["node_id"]) in wrong
                          else ("починить" if status == "incident" else "—"),
            })
        return rows

    def _graph(sim) -> tuple:
        """Readable topology for the Grafana node graph: spine -> leaf -> rack aggregate + suspect hosts.

        100 host nodes in one layer are unreadable, so healthy hosts collapse into one node per rack;
        the hosts among the GNN top-5 (and the true host after a repair) are drawn individually.
        The full per-host picture is the rack-map panel next to it.
        """
        status, inc, _ = sim.current()
        scores = (inc or {}).get("scores") if status in ("incident", "resolved") else None
        top1 = inc["top"][0] if scores else None

        def host_score(h) -> float:
            if not scores:
                return 0.0
            return max(scores[s][h.idx] for s in ("cpu", "ram", "hdd", "gpu") if sim.gov.exists(s, h.idx))

        suspects = []
        if scores:
            for c in inc["top"][:5]:
                if c["target"] == "host" and c["node_id"] not in suspects:
                    suspects.append(c["node_id"])
        nodes, edges = [], []
        for s in SPINES:
            nodes.append({"id": s, "title": s, "subTitle": "spine", "mainStat": "core", "secondaryStat": "",
                          "arc__fault": 0.0, "arc__ok": 1.0, "detail__type": "switch"})
        for l in range(len(RACKS)):
            sc = scores["switch"][l] if scores else 0.0
            leaf = sim.gov.leaf_name(l)
            is_top = bool(top1 and top1["target"] == "switch" and top1["node_id"] == l)
            nodes.append({"id": leaf, "title": leaf, "subTitle": RACKS[l]["leaf"].split("(")[-1].rstrip(")"),
                          "mainStat": ("№1 " if is_top else "") + (f"{sc:.2f}" if scores else "ok"),
                          "secondaryStat": "leaf", "arc__fault": round(sc, 4), "arc__ok": round(1 - sc, 4),
                          "detail__type": "switch"})
            for s in SPINES:
                edges.append({"id": f"{leaf}-{s}", "source": s, "target": leaf, "mainStat": ""})
            in_rack = [h for h in sim.gov.hosts if h.rack == l]
            rest = [h for h in in_rack if h.idx not in suspects]
            rest_max = max((host_score(h) for h in rest), default=0.0)
            agg = f"rack-{l + 1}"
            nodes.append({"id": agg, "title": f"стойка {l + 1}", "subTitle": RACKS[l]["title"].split("·", 1)[-1].strip(),
                          "mainStat": f"{len(rest)} узлов", "secondaryStat": f"макс {rest_max:.2f}" if scores else "норма",
                          "arc__fault": round(rest_max, 4), "arc__ok": round(1 - rest_max, 4), "detail__type": "rack"})
            edges.append({"id": f"{leaf}-{agg}", "source": leaf, "target": agg, "mainStat": ""})
            for h in in_rack:
                if h.idx not in suspects:
                    continue
                sc = host_score(h)
                rank = next(c["rank"] for c in inc["top"] if c["target"] == "host" and c["node_id"] == h.idx)
                nodes.append({"id": h.name, "title": h.name, "subTitle": h.cls.key.upper(),
                              "mainStat": f"№{rank} · {sc:.2f}", "secondaryStat": f"задач: {len(sim.host_to_jobs[h.idx])}",
                              "arc__fault": round(sc, 4), "arc__ok": round(1 - sc, 4), "detail__type": "host"})
                edges.append({"id": f"{leaf}-{h.name}", "source": leaf, "target": h.name, "mainStat": ""})
        return nodes, edges

    @r.get("/topology/nodes")
    def topo_nodes() -> List[Dict[str, Any]]:
        return _graph(get_sim())[0]

    @r.get("/topology/edges")
    def topo_edges() -> List[Dict[str, Any]]:
        return _graph(get_sim())[1]

    @r.get("/hosts")
    def hosts() -> List[Dict[str, Any]]:
        sim = get_sim()
        out = [{"text": "auto (первопричина №1)", "value": "auto"}]
        out += [{"text": sim.gov.leaf_name(l), "value": sim.gov.leaf_name(l)} for l in range(len(RACKS))]
        out += [{"text": h.name, "value": h.name} for h in sim.gov.hosts]
        return out

    @r.get("/node")
    def node(host: str = Query("auto")) -> List[Dict[str, Any]]:
        sim = get_sim()
        target, tid = resolve(host)
        status, inc, _ = sim.current()
        scores = (inc or {}).get("scores") if status in ("incident", "resolved") else None
        if target == "switch":
            name, cls, rack = sim.gov.leaf_name(tid), "Leaf-коммутатор InfiniBand / Omni-Path", RACKS[tid]["title"]
            sc = scores["switch"][tid] if scores else None
            parts = {"switch": sc}
        else:
            h = sim.gov.hosts[tid]
            name, cls, rack = h.name, h.cls.title, RACKS[h.rack]["title"]
            parts = {s: (scores[s][tid] if scores else None) for s in ("cpu", "ram", "hdd", "gpu") if sim.gov.exists(s, tid)}
        gnn = " · ".join(f"{SUBSYSTEM_RU[s]} {v:.2f}" for s, v in parts.items() if v is not None) or "инцидента нет"
        return [{"name": name, "class": cls, "rack": rack, "jobs": sim.jobs_on("switch" if target == "switch" else "cpu", tid),
                 "gnn": gnn}]

    @r.get("/components")
    def components(host: str = Query("auto")) -> List[Dict[str, Any]]:
        sim = get_sim()
        target, tid = resolve(host)
        status, _, _ = sim.current()
        rows = []
        for c in sim.components(target, tid):
            rows.append({
                "component": c["label"], "model": c["model"], "status": c["status"], "sensors": c["sensors"],
                "sub": c["sub"], "node_id": tid, "id": c["id"],
                "action": ("заменить / починить" if c["repairable"] and status == "incident"
                           else ("не диагностируется моделью" if not c["repairable"] else "—")),
            })
        rows.sort(key=lambda x: (x["status"] != "СБОЙ",))
        return rows

    @r.get("/timeseries")
    def timeseries(host: str = Query("auto"), minutes: int = Query(5, ge=1, le=30)) -> List[Dict[str, Any]]:
        sim = get_sim()
        target, tid = resolve(host)
        return sim.timeseries(target, tid, minutes=minutes)

    @r.get("/playbook")
    def playbook() -> List[Dict[str, Any]]:
        sim = get_sim()
        status, inc, _ = sim.current()
        if not inc or status not in ("incident", "resolved"):
            return []
        pb = inc.get("playbook")
        if not pb:
            return [{"step": 0, "action": "Генерация плана…", "target": "", "params": "", "priority": "", "ttr_s": 0}]
        if pb.get("error"):
            return [{"step": 0, "action": f"Ошибка: {pb['error']}", "target": "", "params": "", "priority": "", "ttr_s": 0}]
        rows = [{"step": i + 1, "action": ACTIONS_RU.get(a["action_id"], a["action_id"]), "target": a["target_node"],
                 "params": ", ".join(f"{k}={v}" for k, v in a["parameters"].items()),
                 "priority": PRIORITY_RU.get(a["priority"], str(a["priority"])), "ttr_s": a["estimated_ttr_seconds"]}
                for i, a in enumerate(pb["actions"])]
        rows.append({"step": len(rows) + 1, "action": f"Semantic Firewall: {pb.get('firewall')}",
                     "target": pb.get("backend", ""), "params": pb.get("explanation", ""), "priority": "", "ttr_s": 0})
        return rows

    @r.get("/events")
    def events() -> List[Dict[str, Any]]:
        sim = get_sim()
        st = sim.state("engineer")
        return [{"time": int(e["at"] * 1000), "who": {"system": "система", "engineer": "инженер"}.get(e["who"], e["who"]),
                 "text": e["text"]} for e in st["events"]]

    return r


# ---------------------------------------------------------------------------
# In-dashboard repair action
# ---------------------------------------------------------------------------
# Grafana routes every same-origin data link through its own SPA router, so a link straight to
# /sim/act/fix lands on Grafana's "Page not found". Instead the «починить» links only set the hidden
# dashboard variable `fix` (= "sub.node_id.comp.nonce"); a thin HTML panel embeds
# /sim/act/frame?req=${fix}, which performs the repair once per nonce and shows the outcome in place.

_done: "Dict[str, Tuple[str, str, str]]" = {}
_HINT = ("Найдите неисправность: карта стоек → узел → таблица «Компоненты узла». "
         "Действие «заменить / починить» (или «починить подсистему» в RCA) выполняется прямо здесь.")


def _outcome(get_sim: Callable[[], Any], sub: str, node_id: int, comp: Optional[str]) -> Tuple[str, str, str]:
    try:
        res = get_sim().fix(sub, node_id, comp or None)
    except RuntimeError as exc:
        return "Действие недоступно", "#8b98a8", str(exc)
    if res["correct"]:
        return "Сбой устранён", "#3fb950", f"{res['label']} — это была первопричина."
    if res["right_place"]:
        return ("Не помогло", "#d29922",
                f"{res['label']}: подсистема верная, но неисправен другой компонент — смотрите датчики в таблице.")
    return "Не помогло", "#f85149", f"{res['label']} — не первопричина."


def action_frame(get_sim: Callable[[], Any], req: str) -> HTMLResponse:
    parts = req.split(".") if req else []
    result = None
    if len(parts) == 4 and parts[1].isdigit() and parts[0] in ("cpu", "gpu", "ram", "hdd", "switch"):
        sub, node_id, comp, nonce = parts[0], int(parts[1]), parts[2], parts[3]
        key = f"{sub}.{node_id}.{comp}.{nonce}"
        if key not in _done:            # a page reload re-requests the same nonce: never repair twice
            if len(_done) > 500:
                _done.clear()
            _done[key] = _outcome(get_sim, sub, node_id, comp)
        result = _done[key]
    if result:
        title, color, text = result
        inner = f'<b style="color:{color}">{html.escape(title)}</b><span>{html.escape(text)}</span>'
        border = color
    else:
        inner = f'<b style="color:#8b98a8">Действия инженера</b><span>{html.escape(_HINT)}</span>'
        border = "#2a3340"
    clear = """<script>
setTimeout(() => { try {            // drop var-fix from the dashboard URL so the hint comes back
  const t = window.top, u = new URL(t.location.href);
  if (t !== window && u.searchParams.get("var-fix")) {
    u.searchParams.delete("var-fix");
    t.history.replaceState(t.history.state, "", u.pathname + u.search);
    t.dispatchEvent(new PopStateEvent("popstate", { state: t.history.state }));
  }
} catch (e) {} }, 7000);
</script>""" if result else ""
    body = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><meta name="color-scheme" content="dark">
<style>:root{{color-scheme:dark}}html,body{{margin:0;background:#181b1f;color:#e6edf3;font:13px Segoe UI,system-ui,sans-serif;overflow:hidden}}
.b{{display:flex;gap:14px;align-items:center;height:100vh;box-sizing:border-box;padding:0 14px;border-left:4px solid {border};
border-radius:6px;background:#1b222c}}b{{font-size:15px;white-space:nowrap}}</style></head>
<body><div class="b">{inner}</div>{clear}</body></html>"""
    return HTMLResponse(body)
