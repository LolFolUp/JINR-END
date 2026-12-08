"""Interactive «Говорун» simulator for the two-laptop RCA demo.

Flow of one round
-----------------
1. The operator breaks a concrete component (e.g. ``gpu-a100-07 / GPU 3``) with a
   concrete fault ("перегрев, троттлинг").
2. The fault maps to one of the 9 trained scenarios on a model subsystem
   (``gpu`` of host 66). The dataset generator the GNN was trained on simulates
   90 ticks of telemetry with that scenario forced onto that exact subsystem.
3. The trained ``GATv2Hetero`` ranks all RC candidates; candidates that do not
   exist in the CMDB (GPU of a CPU-only node) are filtered out.
4. The engineer (Grafana or the fallback web page) sees the alarm, the ranked
   root causes, a fault-type guess, the remediation playbook and the
   component-level sensors of each node (drill-down to the exact disk / GPU).
5. The engineer repairs a subsystem or a component; the operator sees the result.

The ground truth is kept in ``_truth`` and is only exposed to the operator role.
"""

from __future__ import annotations

import random
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import training_pipeline.dataset_generator as dg
from gnn.inference import GNNInferenceEngine
from gnn.model import RC_CANDIDATE_TYPES
from live_demo.govorun import (
    FAULTS, RACKS, SCENARIO_RU, SPINES, SUBSYSTEM_RU, SWITCH_COMPONENTS, RACK_COMPONENTS,
    Govorun, component_status, format_sensors, ramp, sensor_values,
)

# Signature metrics of each scenario (normalised delta_long of the RC subsystem),
# used to guess the fault class: the GNN localises the node, it does not classify.
FAULT_SIGNATURES: Dict[str, List[Tuple[str, float]]] = {
    "hdd_degradation": [("disk_reallocated_sectors", +1), ("disk_latency_ms", +1), ("disk_read_iops", -1)],
    "disk_full": [("disk_usage_percent", +1), ("disk_write_iops", -1)],
    "network_congestion": [("switch_packet_loss_percent", +1), ("switch_latency_ms", +1)],
    "ram_leak": [("ram_used_percent", +1), ("ram_available_mb", -1), ("ram_fragmentation_score", +1)],
    "memory_bandwidth_saturation": [("ram_bandwidth_mb", +1), ("ram_latency_ns", +1)],
    "swap_thrashing": [("ram_page_faults_ps", +1), ("ram_swap_used_percent", +1)],
    "cpu_frequency_drop": [("cpu_frequency_mhz", -1), ("cpu_temperature_celsius", -1), ("cpu_power_watts", -1)],
    "cpu_cache_thrashing": [("cpu_context_switches_ps", +1), ("cpu_usage_total_percent", +1)],
    "gpu_thermal_throttle": [("gpu_temperature_celsius", +1), ("gpu_fan_speed_percent", +1), ("gpu_sm_clock_mhz", -1)],
}
SCENARIOS_BY_SUB: Dict[str, List[str]] = {
    "cpu": ["cpu_frequency_drop", "cpu_cache_thrashing"],
    "gpu": ["gpu_thermal_throttle"],
    "ram": ["ram_leak", "memory_bandwidth_saturation", "swap_thrashing"],
    "hdd": ["hdd_degradation", "disk_full"],
    "switch": ["network_congestion"],
}

DETECTION_DELAY_S = 2.5        # fault onset -> telemetry window collected -> alarm
PRE_ONSET_S = 30.0             # sensors start drifting this long before the operator's click
AUTO_CLEAR_AFTER_S = 15.0      # resolved incident returns to healthy after this
HEALTHY_TICK_S = 5.0           # refresh of healthy telemetry snapshot
_CHANNELS = 4                  # value, delta_short, delta_long, rolling_var
_DELTA_LONG = 2


def _sev_factor(severity: float) -> float:
    """Severity 0.15..0.45 -> fraction of the full sensor effect 0.55..1.0."""
    return 0.55 + (min(max(severity, 0.15), 0.45) - 0.15) / 0.30 * 0.45


class ClusterSim:
    """Shared, thread-safe state of the interactive demo."""

    def __init__(self, topo_seed: int = 2026, use_llm: bool = False) -> None:
        self.use_llm = use_llm
        self._lock = threading.RLock()
        self._version = 0
        self._seed_rng = random.Random()
        self.gov = Govorun()

        t0 = time.perf_counter()
        # Scaler: reproduce generate_dataset() exactly (rng seed 42, first draws).
        rng = np.random.default_rng(42)
        healthy_x = []
        for _ in range(dg._SCALER_FIT_SAMPLES):
            seed = int(rng.integers(0, 2**31))
            healthy_x.append(dg.build_final_node_features(dg.simulate_healthy_trajectory(seed=seed)))
        self.scaler = dg.fit_global_scaler(healthy_x)

        self.engine = GNNInferenceEngine()
        self.feature_ordering = self.engine.metadata.get("feature_ordering", {})

        self.routing_maps = self.gov.routing_maps(dg.NUM_JOBS, dg.NUM_LEAF, dg.NUM_SPINE, topo_seed)
        h2l, l2s, j2h, h2j = self.routing_maps
        self.host_to_jobs = h2j
        self.edge_index = dg.build_edge_indices(h2l, l2s, j2h)
        self.edge_attr = dg.build_edge_attr(self.edge_index, rng=np.random.default_rng(topo_seed + 1))
        self.startup_s = round(time.perf_counter() - t0, 2)

        self._status = "healthy"           # healthy | propagating | incident | resolved
        self._incident: Optional[Dict[str, Any]] = None
        self._truth: Optional[Dict[str, Any]] = None
        self._repaired_at: Optional[float] = None
        self._graph = None
        self._monitor: Dict[str, Any] = {}
        self._history: List[Dict[str, Any]] = []
        self._events: List[Dict[str, Any]] = []
        self._resolved_at: Optional[float] = None

        self._healthy_snapshot()
        self._stop = threading.Event()
        threading.Thread(target=self._ticker, daemon=True).start()

    # ------------------------------------------------------------------
    # Topology
    # ------------------------------------------------------------------

    def topology(self) -> Dict[str, Any]:
        d = self.gov.to_dict()
        for rack in d["racks"]:
            for h in rack["hosts"]:
                h["jobs"] = len(self.host_to_jobs[h["idx"]])
        d["num_jobs"] = dg.NUM_JOBS
        d["candidate_count"] = sum(1 for nt in RC_CANDIDATE_TYPES
                                   for i in range(dg.NUM_SWITCHES if nt == "switch" else dg.NUM_HOSTS)
                                   if self.gov.exists(nt, i))
        return d

    def jobs_on(self, sub: str, node_id: int) -> int:
        if sub == "switch":
            if node_id >= dg.NUM_LEAF:
                return dg.NUM_JOBS
            return sum(len(self.host_to_jobs[h.idx]) for h in self.gov.hosts if h.rack == node_id)
        return len(self.host_to_jobs[node_id])

    # ------------------------------------------------------------------
    # Operator actions
    # ------------------------------------------------------------------

    def _resolve_target(self, target: str, target_id: int, component: str, fault_id: str) -> Dict[str, Any]:
        """Validate a break request and map it onto a model scenario."""
        if target == "host":
            if not 0 <= target_id < len(self.gov.hosts):
                raise ValueError("Неверный узел")
            host = self.gov.hosts[target_id]
            comp = host.comp(component)
            place, sub, node_id = host.name, comp.subsystem, host.idx
        elif target == "switch":
            if not 0 <= target_id < dg.NUM_LEAF + dg.NUM_SPINE:
                raise ValueError("Неверный коммутатор")
            if target_id >= dg.NUM_LEAF:
                raise ValueError(FAULTS["spine"][0]["reason"])
            comp = next(c for c in SWITCH_COMPONENTS if c.id == component)
            place, sub, node_id = self.gov.leaf_name(target_id), comp.subsystem, target_id
        elif target == "rack":
            comp = next(c for c in RACK_COMPONENTS if c.id == component)
            raise ValueError(FAULTS[comp.kind][0]["reason"])
        else:
            raise ValueError("Неизвестный тип цели")
        fault = next((f for f in FAULTS[comp.kind] if f["id"] == fault_id), None)
        if fault is None:
            raise ValueError("Такой поломки нет для этого компонента")
        if fault["scenario"] is None or sub is None:
            raise ValueError(fault.get("reason", "Сценарий не обучен"))
        return {
            "target": target, "target_id": target_id, "place": place,
            "component": comp.id, "component_label": comp.label, "component_model": comp.model, "kind": comp.kind,
            "fault_id": fault["id"], "fault_label": fault["label"], "scenario": fault["scenario"],
            "scenario_label": SCENARIO_RU[fault["scenario"]],
            "sub": sub, "node_id": node_id,
            "label": f"{place} / {comp.label}",
            "sub_label": self.gov.subsystem_label(sub, node_id),
        }

    def break_component(self, target: str, target_id: int, component: str, fault_id: str,
                        severity: float = 0.35) -> Dict[str, Any]:
        info = self._resolve_target(target, target_id, component, fault_id)
        severity = float(min(max(severity, 0.15), 0.45))
        with self._lock:
            if self._status in ("propagating", "incident"):
                raise RuntimeError("Уже идёт инцидент. Дождитесь инженера или нажмите «Сбросить».")
            incident_id = uuid.uuid4().hex[:6].upper()
            self._truth = dict(info, incident_id=incident_id, severity=severity, started_at=time.time())
            self._incident = None
            self._repaired_at = None
            self._status = "propagating"
            self._log("operator", f"Сломан {info['label']} ({info['component_model']}): {info['fault_label']}")
            self._bump()
        threading.Thread(target=self._run_incident, args=(incident_id,), daemon=True).start()
        return {"ok": True, "incident_id": incident_id}

    def random_break(self, severity: float = 0.35) -> Dict[str, Any]:
        options: List[Tuple[str, int, str, str]] = []
        for h in self.gov.hosts:
            for c in h.components:
                for f in FAULTS[c.kind]:
                    if f["scenario"]:
                        options.append(("host", h.idx, c.id, f["id"]))
        for leaf in range(dg.NUM_LEAF):
            for c in SWITCH_COMPONENTS:
                for f in FAULTS[c.kind]:
                    if f["scenario"]:
                        options.extend([("switch", leaf, c.id, f["id"])] * 6)  # don't drown switches
        return self.break_component(*random.choice(options), severity=severity)

    def reset(self) -> None:
        with self._lock:
            if self._truth is not None and self._status != "resolved":
                self._repaired_at = time.time()
            self._status = "healthy"
            self._incident = None
            self._truth = None
            self._resolved_at = None
            self._log("system", "Кластер восстановлен, мониторинг в штатном режиме")
            self._bump()
        self._healthy_snapshot()

    # ------------------------------------------------------------------
    # Engineer actions
    # ------------------------------------------------------------------

    def fix(self, sub: str, node_id: int, component: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._status != "incident" or self._truth is None or self._incident is None:
                raise RuntimeError("Сейчас нет активного инцидента")
            t = self._truth
            right_place = sub == t["sub"] and node_id == t["node_id"]
            correct = right_place and (component is None or component == t["component"])
            label = self.gov.subsystem_label(sub, node_id)
            if component:
                place = self.gov.hosts[node_id].name if sub != "switch" else self.gov.leaf_name(node_id)
                comp_label = self._component_label(sub, node_id, component)
                label = f"{place} / {comp_label}"
            attempt = {"sub": sub, "node_id": node_id, "component": component, "label": label,
                       "correct": correct, "at": time.time()}
            self._incident["attempts"].append(attempt)
            if correct:
                elapsed = attempt["at"] - t["started_at"]
                self._status = "resolved"
                self._resolved_at = time.time()
                self._repaired_at = time.time()
                self._incident["resolved"] = {"elapsed_s": round(elapsed, 1),
                                              "attempts": len(self._incident["attempts"]), "truth": dict(t)}
                self._history.insert(0, {
                    "incident_id": t["incident_id"], "label": t["label"], "fault_label": t["fault_label"],
                    "gnn_rank": self._incident.get("truth_rank"),
                    "attempts": len(self._incident["attempts"]), "elapsed_s": round(elapsed, 1),
                })
                del self._history[20:]
                self._log("engineer", f"Устранено: {label} — верно (попыток: {len(self._incident['attempts'])})")
            else:
                hint = " (подсистема верная — найдите конкретный компонент)" if right_place else ""
                self._log("engineer", f"Ремонт {label} не помог{hint}")
            self._bump()
            return {"ok": True, "correct": correct, "right_place": right_place, "label": label}

    def _component_label(self, sub: str, node_id: int, component: str) -> str:
        comps = SWITCH_COMPONENTS if sub == "switch" else self.gov.hosts[node_id].components
        return next((c.label for c in comps if c.id == component), component)

    # ------------------------------------------------------------------
    # Read side
    # ------------------------------------------------------------------

    def state(self, role: str) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {
                "version": self._version,
                "status": self._status,
                "server_time": time.time(),
                "monitor": self._monitor,
                # Operator entries name the broken part -> never send them to the engineer.
                "events": [e for e in self._events if role == "operator" or e["who"] != "operator"][:15],
                "history": self._history if role == "operator" else [],
                "llm_mode": "ollama+fallback" if self.use_llm else "rule_based",
            }
            if self._incident is not None:
                inc = dict(self._incident)
                if role != "operator":
                    inc.pop("truth_rank", None)
                    if self._status != "resolved":
                        inc.pop("resolved", None)
                out["incident"] = inc
            if role == "operator" and self._truth is not None:
                out["truth"] = self._truth
            return out

    def version(self) -> int:
        return self._version

    def current(self) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        with self._lock:
            return self._status, self._incident, self._truth

    def _fault_on(self, sub: str, node_id: int, comp_id: str, now: float) -> Tuple[Optional[str], float]:
        """(scenario, level 0..1) affecting one component at time ``now``."""
        t = self._truth
        if t is None or t["sub"] != sub or t["node_id"] != node_id or t["component"] != comp_id:
            return None, 0.0
        if self._status not in ("propagating", "incident", "resolved"):
            return None, 0.0
        if self._repaired_at is not None and now >= self._repaired_at:
            return None, 0.0
        # The simulated window is 90 ticks with the fault starting at tick 50, i.e. the
        # fault had been developing for a while when it became visible. Mirror that in
        # the sensors: the rise starts PRE_ONSET_S before the click and is complete by
        # the time the alarm is raised.
        return t["scenario"], ramp(now - (t["started_at"] - PRE_ONSET_S), rise_s=PRE_ONSET_S + DETECTION_DELAY_S) \
            * _sev_factor(t["severity"])

    def components(self, target: str, target_id: int, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Component-level sensors of a host or leaf switch (drill-down)."""
        now = now or time.time()
        bucket = int(now // 5)
        if target == "switch":
            comps, sub, place = SWITCH_COMPONENTS, "switch", self.gov.leaf_name(target_id)
        else:
            host = self.gov.hosts[target_id]
            comps, sub, place = host.components, None, host.name
        rows = []
        for c in comps:
            csub = "switch" if target == "switch" else c.subsystem
            scen, level = self._fault_on(csub, target_id, c.id, now) if csub else (None, 0.0)
            vals = sensor_values(c.kind, (target, target_id, c.id, bucket), scen, level)
            rows.append({
                "place": place, "target": target, "target_id": target_id, "sub": csub or "",
                "id": c.id, "kind": c.kind, "label": c.label, "model": c.model,
                "status": component_status(c.kind, vals), "sensors": format_sensors(c.kind, vals),
                "values": vals, "repairable": csub is not None,
            })
        return rows

    def timeseries(self, target: str, target_id: int, minutes: int = 5, step_s: int = 5) -> List[Dict[str, Any]]:
        """Wide-format sensor history for Grafana (one row per timestamp)."""
        now = time.time()
        start = (int(now) // step_s) * step_s - minutes * 60
        rows = []
        leaf = target_id if target == "switch" else self.gov.hosts[target_id].rack
        for ts in range(start, int(now) + 1, step_s):
            comps = {c["id"]: c for c in self.components(target, target_id, now=ts)}
            sw = comps if target == "switch" else {c["id"]: c for c in self.components("switch", leaf, now=ts)}
            a = sw["asic"]["values"]
            row: Dict[str, Any] = {"time": ts * 1000, "net_loss": a["loss"], "net_lat": a["lat"], "net_util": a["util"],
                                   "net_crc": max(sw["uplink0"]["values"]["crc"], sw["uplink1"]["values"]["crc"])}
            if target != "switch":
                vals = [c["values"] for c in comps.values()]
                kinds = [c["kind"] for c in comps.values()]
                pick = lambda k: [v for v, kk in zip(vals, kinds) if kk == k]  # noqa: E731
                cpus, dimms, disks, gpus = pick("cpu"), pick("dimm") + pick("pmem"), pick("disk"), pick("gpu")
                mem = comps["memsys"]["values"]
                row.update({
                    "cpu_temp": max(v["temp"] for v in cpus),
                    "cpu_freq": min(v["freq"] for v in cpus),
                    "mem_used": mem["used"], "swap": mem["swap"],
                    "mem_lat": max(v["lat"] for v in pick("dimm")),
                    "disk_lat": max(v["lat"] for v in disks),
                    "disk_usage": max(v["usage"] for v in disks),
                    "smart": max(v["realloc"] for v in disks),
                    "gpu_temp": max((v["temp"] for v in gpus), default=None),
                    "gpu_clock": min((v["clock"] for v in gpus), default=None),
                })
            rows.append(row)
        return rows

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _bump(self) -> None:
        self._version += 1

    def _log(self, who: str, text: str) -> None:
        self._events.insert(0, {"at": time.time(), "who": who, "text": text})
        del self._events[50:]

    def _ticker(self) -> None:
        while not self._stop.wait(1.0):
            now = time.time()
            if self._status == "resolved" and self._resolved_at and now - self._resolved_at > AUTO_CLEAR_AFTER_S:
                self.reset()
            elif self._status == "healthy" and now - self._monitor.get("at", 0) > HEALTHY_TICK_S:
                self._healthy_snapshot()

    def _assemble(self, temporal_state) -> Any:
        x = dg.build_final_node_features(temporal_state)
        nx = dg.normalize_features(x, self.scaler)
        return dg.assemble_heterodata(nx, {}, {}, self.edge_index, self.edge_attr)

    def _rank(self, graph) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, List[float]]]:
        """Full GNN ranking, filtered to hardware that exists (CMDB filter)."""
        result = self.engine.run(graph, top_k=dg.NUM_HOSTS * 4 + dg.NUM_SWITCHES)
        scores: Dict[str, List[float]] = {nt: [0.0] * (dg.NUM_SWITCHES if nt == "switch" else dg.NUM_HOSTS)
                                          for nt in RC_CANDIDATE_TYPES}
        ranked = []
        for c in result["rca"]["top_k"]:
            if not self.gov.exists(c["node_type"], c["node_id"]):
                continue
            scores[c["node_type"]][c["node_id"]] = round(c["score"], 4)
            ranked.append(dict(c, rank=len(ranked) + 1))
        return result, ranked, scores

    def _healthy_snapshot(self) -> None:
        """Refresh healthy telemetry. No GNN alarm logic here.

        The checkpoint was trained with a global CE over candidates, so its
        sigmoid score is a *ranking* signal, not a calibrated "is anything
        broken" detector (on healthy snapshots the top candidate scores >= 0.5
        about a third of the time). Incident detection comes from the monitoring
        layer; the GNN localises the root cause once an incident is open.
        """
        seed = self._seed_rng.randrange(2**31)
        traj = dg.simulate_healthy_trajectory(seed=seed)
        traj = dg._add_transient_spikes_healthy(traj, np.random.default_rng(seed + 1))
        graph = self._assemble(traj)
        with self._lock:
            if self._status != "healthy":
                return
            self._graph = graph
            self._monitor = {"at": time.time(), "nodes": len(self.gov.hosts), "jobs": dg.NUM_JOBS,
                             "racks": len(RACKS), "switches": dg.NUM_SWITCHES}
            self._bump()

    def _forced_plan(self, scenario: str, sub: str, node_id: int, severity: float):
        """Rejection-sample the generator's fault plan until the RC is the chosen subsystem."""
        base = self._seed_rng.randrange(2**31)
        for k in range(50000):
            frng = np.random.default_rng(base + k)
            plan = dg._resolve_fault_plan(scenario, severity, self.routing_maps, frng)
            if plan["rc_node_type"] == sub and int(plan["rc_node_id"]) == node_id:
                return plan, frng
        raise RuntimeError("Не удалось сгенерировать сбой на выбранном узле")

    def _classify_fault(self, graph, node_type: str, node_id: int) -> List[Dict[str, Any]]:
        cont = (self.feature_ordering.get(node_type) or {}).get("continuous", [])
        row = graph[node_type].x[node_id].float()
        dev = {f: float(row[i * _CHANNELS + _DELTA_LONG]) for i, f in enumerate(cont)
               if i * _CHANNELS + _DELTA_LONG < row.shape[0]}
        ranked = []
        for ft in SCENARIOS_BY_SUB.get(node_type, []):
            sig = FAULT_SIGNATURES[ft]
            s = sum(max(0.0, sign * dev.get(f, 0.0)) for f, sign in sig) / len(sig)
            ranked.append({"fault_type": ft, "label": SCENARIO_RU[ft], "score": round(s, 2)})
        ranked.sort(key=lambda r: r["score"], reverse=True)
        return ranked

    def _candidate(self, graph, c: Dict[str, Any]) -> Dict[str, Any]:
        sub, nid = c["node_type"], c["node_id"]
        if sub == "switch":
            place, rack = self.gov.leaf_name(nid) if nid < dg.NUM_LEAF else SPINES[nid - dg.NUM_LEAF], nid
            target = "switch"
        else:
            h = self.gov.hosts[nid]
            place, rack, target = h.name, h.rack, "host"
        return {
            "rank": c["rank"], "sub": sub, "node_id": nid, "target": target,
            "label": self.gov.subsystem_label(sub, nid), "place": place,
            "sub_ru": SUBSYSTEM_RU[sub], "rack": RACKS[rack]["title"] if rack < len(RACKS) else "ядро сети",
            "score": round(c["score"], 4),
            "key_metrics": self.engine._anomalous_metrics(graph, sub, nid, top_n=3),
        }

    def _run_incident(self, incident_id: str) -> None:
        truth = self._truth
        if truth is None:
            return
        t_start = time.time()
        try:
            plan, frng = self._forced_plan(truth["scenario"], truth["sub"], truth["node_id"], truth["severity"])
            seed = self._seed_rng.randrange(2**31)
            st = dg.simulate_trajectory_with_fault(plan, seed=seed)
            st = dg._break_argmax_shortcut(st, truth["sub"], truth["node_id"], frng, n_decoys=4, decoy_scale=0.12)
            st = dg._add_healthy_outliers(st, frng, spike_prob=0.06, spike_scale=0.08)
            graph = self._assemble(st)
            result, ranked, scores = self._rank(graph)
        except Exception as exc:  # pragma: no cover - surfaced in UI
            with self._lock:
                self._log("system", f"Ошибка симуляции: {exc}")
                self._status = "healthy"
                self._truth = None
                self._bump()
            return

        rc = ranked[0]
        top = [self._candidate(graph, c) for c in ranked[:10]]
        fault_guess = self._classify_fault(graph, rc["node_type"], rc["node_id"])
        truth_rank = next((c["rank"] for c in ranked
                           if c["node_type"] == truth["sub"] and c["node_id"] == truth["node_id"]), None)

        wait = DETECTION_DELAY_S - (time.time() - t_start)
        if wait > 0:
            time.sleep(wait)

        with self._lock:
            if self._truth is None or self._truth["incident_id"] != incident_id:
                return  # reset while we were computing
            self._graph = graph
            self._incident = {
                "incident_id": incident_id,
                "detected_at": time.time(),
                "confidence": round(rc["score"], 4),
                "top": top,
                "fault_guess": fault_guess,
                "affected_count": len(result["graph_context"]["affected_nodes"]),
                "jobs_at_risk": self.jobs_on(rc["node_type"], rc["node_id"]),
                "inference_ms": result["timing"]["gnn_inference_ms"],
                "candidate_count": len(ranked),
                "scores": scores,
                "attempts": [],
                "playbook": None,
                "truth_rank": truth_rank,
            }
            self._status = "incident"
            self._log("system", f"ТРЕВОГА: мониторинг зафиксировал аномалию, GNN №1 — {top[0]['label']} (score {rc['score']:.2f})")
            self._bump()

        gnn_out = dict(result)
        gnn_out["rca"] = dict(result["rca"], top_k=[dict(c, node_label=c["node_label"]) for c in ranked[:5]])
        gnn_out["rca"]["root_cause"] = gnn_out["rca"]["top_k"][0]
        threading.Thread(target=self._make_playbook, args=(incident_id, gnn_out, fault_guess, top[0]), daemon=True).start()

    def _make_playbook(self, incident_id: str, gnn_out: Dict[str, Any], fault_guess: List[Dict[str, Any]],
                       rc: Dict[str, Any]) -> None:
        try:
            from app.demo_gnn_llm_pipeline import MockQdrantStore
            from integrations.gnn_to_incident import gnn_to_inference
            from llm.llm_client import LLMClient
            from rag.history_tickets import HistoryTicketsStore
            from rag.redis_context import RedisContextStore
            from remediation.pipeline import run_pipeline

            if fault_guess:
                gnn_out["fault_type_hint"] = {"value": fault_guess[0]["fault_type"],
                                              "provenance": "metric_signature_heuristic"}
            inference = gnn_to_inference(gnn_out)
            inference["rc_node"] = dict(inference.get("rc_node", {}), id=rc["place"], host_id=rc["place"])
            playbook, meta = run_pipeline(
                inference,
                llm_client=LLMClient(force_rule_based=not self.use_llm),
                qdrant_store=MockQdrantStore(),
                context_store=RedisContextStore(client=None),
                history_store=HistoryTicketsStore(),
            )
            payload = {
                "fault_type": playbook.fault_type, "rc_node": playbook.rc_node,
                "actions": [a.model_dump() for a in playbook.actions],
                "explanation": playbook.explanation,
                "firewall": meta.get("firewall_status"), "backend": meta.get("llm_backend"),
            }
        except Exception as exc:  # pragma: no cover - surfaced in UI
            payload = {"error": str(exc)}
        with self._lock:
            if self._incident is not None and self._incident["incident_id"] == incident_id:
                self._incident["playbook"] = payload
                self._bump()
