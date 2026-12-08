"""Topology of the «Говорун» supercomputer, scaled to the trained GNN graph.

The node classes follow the project's explanatory note (artifacts/_zapiska_extract.txt):
  * H04 compute nodes, Intel Cascade Lake + DDR4 + Intel Optane PMEM (RSC Tornado);
  * Intel Xeon Gold nodes with large RAM, local disks and InfiniBand 100 Gb/s;
  * GPU nodes AMD EPYC + NVIDIA A100;
  * GPU nodes with NVIDIA H100;
  * Lustre storage (OSS/OST, MDS/MDT) and service nodes;
  * two-level Spine-Leaf fabric (InfiniBand 100 / Omni-Path), liquid cooling, PDUs.

The GNN checkpoint was trained on graphs with exactly 100 hosts, 4 leaf and 2 spine
switches and 500 SLURM jobs, every host having one cpu/gpu/ram/hdd node. So the real
machine is *scaled* onto that graph: 4 racks (one per leaf), 100 nodes in total.
Counts are approximate and easy to edit in RACKS below; they are not an inventory.

Every physical component maps onto one of the model's subsystems (cpu / ram / hdd /
gpu / switch). The GNN localises the *subsystem of a node*; the exact component
(which disk, which GPU) is then found from component-level sensors (drill-down).
Components or faults the model was never trained on are listed but disabled, with
the reason, so the demo never pretends to diagnose what it cannot.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Fault catalogue: what can break, and which trained scenario it maps to
# ---------------------------------------------------------------------------

NOT_TRAINED_NIC = "В графе модели нет узлов типа «сетевой адаптер» — сценарий не обучен"
NOT_TRAINED_POWER = "Отказ питания/охлаждения стойки затрагивает много узлов сразу — в графе нет типа узла power/cooling"
NOT_TRAINED_SPINE = "В обучающих сценариях первопричиной сети был только leaf-коммутатор"

# kind -> list of faults. scenario=None means "listed but not available".
FAULTS: Dict[str, List[Dict[str, Any]]] = {
    "cpu": [
        {"id": "cpu_freq", "label": "Падение частоты (VRM / power capping)", "scenario": "cpu_frequency_drop"},
        {"id": "cpu_cache", "label": "Пробуксовка кэша LLC (шумный сосед)", "scenario": "cpu_cache_thrashing"},
    ],
    "dimm": [
        {"id": "dimm_lat", "label": "Деградация модуля: ECC-ошибки, рост латентности", "scenario": "memory_bandwidth_saturation"},
    ],
    "pmem": [
        {"id": "pmem_lat", "label": "Деградация Optane PMEM: рост латентности", "scenario": "memory_bandwidth_saturation"},
    ],
    "memsys": [
        {"id": "ram_leak", "label": "Утечка памяти в задаче SLURM", "scenario": "ram_leak"},
        {"id": "swap", "label": "Своппинг (swap thrashing)", "scenario": "swap_thrashing"},
        {"id": "mem_bw", "label": "Насыщение пропускной способности памяти", "scenario": "memory_bandwidth_saturation"},
    ],
    "disk": [
        {"id": "smart", "label": "Деградация диска (SMART: переназначенные сектора)", "scenario": "hdd_degradation"},
        {"id": "full", "label": "Переполнение файловой системы", "scenario": "disk_full"},
    ],
    "gpu": [
        {"id": "gpu_hot", "label": "Перегрев GPU, троттлинг", "scenario": "gpu_thermal_throttle"},
        {"id": "gpu_pump", "label": "Отказ контура охлаждения GPU (помпа / теплообменник)", "scenario": "gpu_thermal_throttle"},
    ],
    "nic": [
        {"id": "nic_flap", "label": "Флаппинг порта", "scenario": None, "reason": NOT_TRAINED_NIC},
    ],
    "sw_asic": [
        {"id": "congestion", "label": "Перегрузка буферов (MPI all-to-all)", "scenario": "network_congestion"},
    ],
    "sw_uplink": [
        {"id": "crc", "label": "CRC-ошибки, деградация кабеля", "scenario": "network_congestion"},
    ],
    "sw_psu": [
        {"id": "psu", "label": "Отказ блока питания", "scenario": None, "reason": NOT_TRAINED_POWER},
    ],
    "spine": [
        {"id": "spine_fail", "label": "Отказ spine-коммутатора", "scenario": None, "reason": NOT_TRAINED_SPINE},
    ],
    "cdu": [
        {"id": "cdu_pump", "label": "Падение давления насоса RSC Tornado", "scenario": None, "reason": NOT_TRAINED_POWER},
    ],
    "pdu": [
        {"id": "pdu_phase", "label": "Перекос фаз / отключение PDU", "scenario": None, "reason": NOT_TRAINED_POWER},
    ],
}

# Which model subsystem each component kind belongs to.
KIND_SUBSYSTEM: Dict[str, Optional[str]] = {
    "cpu": "cpu", "dimm": "ram", "pmem": "ram", "memsys": "ram", "disk": "hdd", "gpu": "gpu",
    "nic": None, "sw_asic": "switch", "sw_uplink": "switch", "sw_psu": None,
    "spine": None, "cdu": None, "pdu": None,
}

SUBSYSTEM_RU = {"cpu": "процессоры", "ram": "память", "hdd": "накопители", "gpu": "GPU", "switch": "коммутатор"}

SCENARIO_RU = {
    "hdd_degradation": "Деградация диска (SMART)",
    "disk_full": "Переполнение диска",
    "network_congestion": "Перегрузка коммутатора",
    "ram_leak": "Утечка памяти",
    "memory_bandwidth_saturation": "Насыщение / деградация канала памяти",
    "swap_thrashing": "Своппинг",
    "cpu_frequency_drop": "Падение частоты CPU",
    "cpu_cache_thrashing": "Пробуксовка кэша CPU",
    "gpu_thermal_throttle": "Перегрев GPU (троттлинг)",
}

# ---------------------------------------------------------------------------
# Node classes and racks
# ---------------------------------------------------------------------------


@dataclass
class Component:
    id: str            # unique within a node, e.g. "gpu3"
    kind: str          # key of FAULTS
    label: str         # "GPU 3"
    model: str         # "NVIDIA A100 80GB"

    @property
    def subsystem(self) -> Optional[str]:
        return KIND_SUBSYSTEM[self.kind]


@dataclass
class NodeClass:
    key: str
    title: str
    cpu: str
    dimms: int
    dimm_model: str
    disks: List[Tuple[str, str]]          # (label prefix, model)
    gpus: int = 0
    gpu_model: str = ""
    pmem: int = 0
    nic: str = "InfiniBand HDR100 HCA"
    sockets: int = 2
    jobs: bool = True                     # runs SLURM jobs

    def components(self) -> List[Component]:
        out: List[Component] = []
        for s in range(self.sockets):
            out.append(Component(f"cpu{s}", "cpu", f"CPU {s}", self.cpu))
        out.append(Component("memsys", "memsys", "Подсистема памяти (ОС / задачи)", f"{self.dimms}× {self.dimm_model}"))
        for d in range(self.dimms):
            out.append(Component(f"dimm{d}", "dimm", f"DIMM {d}", self.dimm_model))
        for p in range(self.pmem):
            out.append(Component(f"pmem{p}", "pmem", f"PMEM {p}", "Intel Optane PMem 200"))
        n = 0
        for label, model in self.disks:
            out.append(Component(f"disk{n}", "disk", label, model))
            n += 1
        for g in range(self.gpus):
            out.append(Component(f"gpu{g}", "gpu", f"GPU {g}", self.gpu_model))
        out.append(Component("nic0", "nic", "Сетевой адаптер", self.nic))
        return out


CLASSES: Dict[str, NodeClass] = {
    "h04": NodeClass("h04", "Вычислительный узел H04 (Cascade Lake + Optane)", "Intel Xeon (Cascade Lake)",
                     12, "DDR4-2933 32GB", [("NVMe (система)", "Intel SSD DC P4510 1TB")], pmem=4,
                     nic="Intel Omni-Path HFI 100"),
    "xg": NodeClass("xg", "Вычислительный узел Xeon Gold (большой объём RAM)", "Intel Xeon Gold",
                    16, "DDR4-2933 64GB",
                    [("SSD (система)", "SATA SSD 480GB"), ("HDD scratch 0", "SAS HDD 2.4TB"), ("HDD scratch 1", "SAS HDD 2.4TB")]),
    "a100": NodeClass("a100", "GPU-узел AMD EPYC + 8× NVIDIA A100", "AMD EPYC",
                      16, "DDR4-3200 64GB", [("NVMe 0", "NVMe 3.84TB"), ("NVMe 1", "NVMe 3.84TB")],
                      gpus=8, gpu_model="NVIDIA A100 80GB"),
    "h100": NodeClass("h100", "GPU-узел 8× NVIDIA H100", "Intel Xeon (Sapphire Rapids)",
                      16, "DDR5-4800 64GB", [("NVMe 0", "NVMe 7.68TB"), ("NVMe 1", "NVMe 7.68TB")],
                      gpus=8, gpu_model="NVIDIA H100 SXM 80GB"),
    "oss": NodeClass("oss", "Сервер хранения Lustre OSS", "Intel Xeon",
                     8, "DDR4 32GB",
                     [("SSD (система)", "SATA SSD 480GB")] + [(f"OST {i}", "NL-SAS HDD 16TB") for i in range(12)],
                     jobs=False),
    "mds": NodeClass("mds", "Сервер метаданных Lustre MDS", "Intel Xeon",
                     12, "DDR4 32GB", [(f"MDT {i}", "NVMe 1.6TB") for i in range(4)], jobs=False),
    "login": NodeClass("login", "Login / сервисный узел", "Intel Xeon",
                       8, "DDR4 32GB", [("SSD (система)", "SATA SSD 960GB")], nic="10GbE + InfiniBand", jobs=False),
}

# (rack title, leaf title, [(class key, hostname prefix, count, number width)])
RACKS: List[Dict[str, Any]] = [
    {"title": "Стойка 1 · RSC Tornado · CPU H04", "leaf": "leaf-1 (Omni-Path)",
     "groups": [("h04", "cn-h04-", 36, 3)]},
    {"title": "Стойка 2 · RSC Tornado · CPU Xeon Gold", "leaf": "leaf-2 (InfiniBand 100G)",
     "groups": [("xg", "cn-xg-", 28, 3)]},
    {"title": "Стойка 3 · GPU-компонента", "leaf": "leaf-3 (InfiniBand 100G)",
     "groups": [("a100", "gpu-a100-", 16, 2), ("h100", "gpu-h100-", 4, 2)]},
    {"title": "Стойка 4 · СХД Lustre и сервисные узлы", "leaf": "leaf-4 (InfiniBand 100G)",
     "groups": [("oss", "oss-", 12, 2), ("mds", "mds-", 2, 2), ("login", "login-", 2, 2)]},
]

SPINES = ["spine-1", "spine-2"]
SWITCH_COMPONENTS = [
    Component("asic", "sw_asic", "Коммутационная матрица (ASIC)", "InfiniBand HDR switch ASIC"),
    Component("uplink0", "sw_uplink", "Uplink → spine-1", "QSFP56 AOC"),
    Component("uplink1", "sw_uplink", "Uplink → spine-2", "QSFP56 AOC"),
    Component("psu", "sw_psu", "Блок питания", "PSU 1100W"),
]
RACK_COMPONENTS = [
    Component("cdu", "cdu", "Контур жидкостного охлаждения (CDU)", "RSC Tornado CDU"),
    Component("pdu", "pdu", "PDU стойки", "Интеллектуальный PDU 3×32A"),
]


@dataclass
class Host:
    idx: int                 # model host index 0..99
    name: str
    cls: NodeClass
    rack: int                # = leaf index
    components: List[Component] = field(default_factory=list)

    def comp(self, cid: str) -> Component:
        for c in self.components:
            if c.id == cid:
                return c
        raise KeyError(cid)

    @property
    def has_gpu(self) -> bool:
        return self.cls.gpus > 0


class Govorun:
    def __init__(self) -> None:
        self.hosts: List[Host] = []
        for r, rack in enumerate(RACKS):
            for cls_key, prefix, count, width in rack["groups"]:
                cls = CLASSES[cls_key]
                for n in range(1, count + 1):
                    h = Host(len(self.hosts), f"{prefix}{n:0{width}d}", cls, r)
                    h.components = cls.components()
                    self.hosts.append(h)
        assert len(self.hosts) == 100, "the GNN graph has exactly 100 hosts"
        self.by_name = {h.name: h for h in self.hosts}

    # ---- routing maps in the generator's format -------------------------
    def routing_maps(self, num_jobs: int, num_leaf: int, num_spine: int, seed: int):
        rng = random.Random(seed)
        host_to_leaf = {h.idx: h.rack for h in self.hosts}
        leaf_to_spines = {l: list(range(num_leaf, num_leaf + num_spine)) for l in range(num_leaf)}
        job_hosts = [h.idx for h in self.hosts if h.cls.jobs]
        job_to_host = {j: rng.choice(job_hosts) for j in range(num_jobs)}
        host_to_jobs: Dict[int, List[int]] = {h.idx: [] for h in self.hosts}
        for j, h in job_to_host.items():
            host_to_jobs[h].append(j)
        return host_to_leaf, leaf_to_spines, job_to_host, host_to_jobs

    # ---- labels ---------------------------------------------------------
    @staticmethod
    def leaf_name(leaf: int) -> str:
        return RACKS[leaf]["leaf"].split(" ")[0]

    def subsystem_label(self, sub: str, node_id: int) -> str:
        if sub == "switch":
            return self.leaf_name(node_id) if node_id < len(RACKS) else SPINES[node_id - len(RACKS)]
        return f"{self.hosts[node_id].name} · {SUBSYSTEM_RU[sub]}"

    def exists(self, sub: str, node_id: int) -> bool:
        """CMDB filter: a GNN candidate must correspond to real hardware."""
        if sub == "switch":
            return True
        if sub == "gpu":
            return self.hosts[node_id].has_gpu
        return True

    def to_dict(self) -> Dict[str, Any]:
        def comp_dict(c: Component) -> Dict[str, Any]:
            return {"id": c.id, "kind": c.kind, "label": c.label, "model": c.model, "subsystem": c.subsystem,
                    "faults": FAULTS[c.kind]}
        racks = []
        for r, rack in enumerate(RACKS):
            racks.append({
                "id": r,
                "title": rack["title"],
                "leaf": {"id": r, "name": self.leaf_name(r), "title": rack["leaf"],
                         "components": [comp_dict(c) for c in SWITCH_COMPONENTS]},
                "rack_components": [comp_dict(c) for c in RACK_COMPONENTS],
                "hosts": [{"idx": h.idx, "name": h.name, "class": h.cls.key, "class_title": h.cls.title,
                           "components": [comp_dict(c) for c in h.components]}
                          for h in self.hosts if h.rack == r],
            })
        return {
            "racks": racks,
            "spines": [{"id": len(RACKS) + i, "name": s,
                        "components": [comp_dict(Component("chassis", "spine", "Коммутатор целиком", "InfiniBand HDR director"))]}
                       for i, s in enumerate(SPINES)],
            "scenario_labels": SCENARIO_RU,
            "subsystem_labels": SUBSYSTEM_RU,
        }


# ---------------------------------------------------------------------------
# Component-level sensors (drill-down) and telemetry time series
# ---------------------------------------------------------------------------

# kind -> [(metric key, label, unit, nominal, noise)]
SENSORS: Dict[str, List[Tuple[str, str, str, float, float]]] = {
    "cpu": [("temp", "Температура", "°C", 58, 3), ("freq", "Частота", "ГГц", 2.9, 0.05),
            ("power", "Мощность", "Вт", 185, 8), ("llc_miss", "LLC miss", "%", 8, 1.5)],
    "dimm": [("lat", "Латентность", "нс", 88, 2), ("ecc", "ECC corr/ч", "", 0, 0.4)],
    "pmem": [("lat", "Латентность", "нс", 310, 8), ("health", "Здоровье", "%", 100, 0)],
    "memsys": [("used", "Занято RAM", "%", 58, 6), ("swap", "Swap", "%", 1, 0.5), ("pf", "Page faults/с", "", 300, 60)],
    "disk": [("realloc", "SMART realloc", "", 0, 0.3), ("lat", "Задержка", "мс", 2.2, 0.4),
             ("usage", "Заполнено", "%", 52, 10), ("temp", "Температура", "°C", 36, 1.5)],
    "gpu": [("temp", "Температура", "°C", 61, 3), ("clock", "SM clock", "МГц", 1410, 15),
            ("power", "Мощность", "Вт", 310, 15), ("pump", "Помпа/вентилятор", "%", 55, 3)],
    "nic": [("err", "Ошибки порта/мин", "", 0, 0.2)],
    "sw_asic": [("loss", "Потери пакетов", "%", 0.01, 0.005), ("lat", "Задержка", "мкс", 1.2, 0.1), ("util", "Загрузка", "%", 42, 6)],
    "sw_uplink": [("crc", "CRC-ошибки/мин", "", 0, 0.3), ("util", "Загрузка", "%", 45, 6)],
    "sw_psu": [("power", "Мощность", "Вт", 650, 20)],
}

# (kind, scenario) -> {metric: value at full severity}
FAULT_EFFECT: Dict[Tuple[str, str], Dict[str, float]] = {
    ("cpu", "cpu_frequency_drop"): {"freq": 1.2, "power": 95, "temp": 46},
    ("cpu", "cpu_cache_thrashing"): {"llc_miss": 46, "temp": 66},
    ("dimm", "memory_bandwidth_saturation"): {"lat": 175, "ecc": 140},
    ("pmem", "memory_bandwidth_saturation"): {"lat": 720, "health": 61},
    ("memsys", "ram_leak"): {"used": 98, "swap": 35},
    ("memsys", "swap_thrashing"): {"swap": 88, "pf": 26000},
    ("memsys", "memory_bandwidth_saturation"): {"used": 72},
    ("disk", "hdd_degradation"): {"realloc": 1850, "lat": 48, "temp": 46},
    ("disk", "disk_full"): {"usage": 100, "lat": 9},
    ("gpu", "gpu_thermal_throttle"): {"temp": 92, "clock": 890, "power": 215, "pump": 100},
    ("sw_asic", "network_congestion"): {"loss": 4.8, "lat": 26, "util": 99},
    ("sw_uplink", "network_congestion"): {"crc": 950, "util": 97},
}

# Upper "warning" thresholds used by the drill-down table (component health).
WARN = {"temp": 80, "llc_miss": 25, "lat_dimm": 120, "ecc": 20, "used": 92, "swap": 20, "pf": 5000,
        "realloc": 50, "usage": 95, "clock_low": 1150, "freq_low": 2.2, "loss": 0.5, "crc": 50,
        "lat_disk": 15, "lat_pmem": 450, "health_low": 85, "lat_sw": 5, "err": 5}


def _noise(*key: Any) -> float:
    """Deterministic pseudo-noise in [-1, 1] for a key (stable across refreshes)."""
    return random.Random(hash(key) & 0xFFFFFFFF).uniform(-1.0, 1.0)


def sensor_values(kind: str, seed_key: Tuple, fault: Optional[str], level: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    effect = FAULT_EFFECT.get((kind, fault), {}) if fault else {}
    for key, _label, _unit, nominal, noise in SENSORS.get(kind, []):
        v = nominal + noise * _noise(seed_key, key)
        if key in effect:
            v = v + (effect[key] - nominal) * level
        out[key] = round(max(v, 0.0), 3 if nominal < 1 else 1)
    return out


def component_status(kind: str, vals: Dict[str, float]) -> str:
    bad = False
    if kind == "cpu":
        bad = vals["temp"] > WARN["temp"] or vals["freq"] < WARN["freq_low"] or vals["llc_miss"] > WARN["llc_miss"]
    elif kind == "dimm":
        bad = vals["lat"] > WARN["lat_dimm"] or vals["ecc"] > WARN["ecc"]
    elif kind == "pmem":
        bad = vals["lat"] > WARN["lat_pmem"] or vals["health"] < WARN["health_low"]
    elif kind == "memsys":
        bad = vals["used"] > WARN["used"] or vals["swap"] > WARN["swap"] or vals["pf"] > WARN["pf"]
    elif kind == "disk":
        bad = vals["realloc"] > WARN["realloc"] or vals["usage"] > WARN["usage"] or vals["lat"] > WARN["lat_disk"]
    elif kind == "gpu":
        bad = vals["temp"] > WARN["temp"] or vals["clock"] < WARN["clock_low"]
    elif kind == "sw_asic":
        bad = vals["loss"] > WARN["loss"] or vals["lat"] > WARN["lat_sw"]
    elif kind == "sw_uplink":
        bad = vals["crc"] > WARN["crc"]
    elif kind == "nic":
        bad = vals["err"] > WARN["err"]
    return "СБОЙ" if bad else "OK"


def format_sensors(kind: str, vals: Dict[str, float]) -> str:
    parts = []
    for key, label, unit, _n, _z in SENSORS.get(kind, []):
        v = vals.get(key)
        if v is None:
            continue
        txt = f"{v:g}" if isinstance(v, float) else str(v)
        parts.append(f"{label} {txt}{(' ' + unit) if unit else ''}")
    return " · ".join(parts)


def ramp(elapsed: float, rise_s: float = 40.0) -> float:
    """Fault level 0..1 as a function of seconds since onset (smooth S-curve)."""
    if elapsed <= 0:
        return 0.0
    x = min(1.0, elapsed / rise_s)
    return 0.5 - 0.5 * math.cos(math.pi * x)
