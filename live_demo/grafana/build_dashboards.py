"""Generate the Grafana dashboards of the «Говорун» live demo.

    python -m live_demo.grafana.build_dashboards

Writes JSON into live_demo/grafana/dashboards/ (committed, so the server does not
need to run this). Grafana reaches the simulator through the Infinity datasource
at ``${sim}`` (docker service ``sim:8000``); browser-side links (repair buttons,
the embedded operator console) use the nginx path ``/sim/...`` on the same origin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from live_demo.govorun import Govorun

OUT = Path(__file__).resolve().parent / "dashboards"
DS = {"type": "yesoreyeram-infinity-datasource", "uid": "govorun_sim"}
SIM_URL = "http://sim:8000"
ENG_UID, OP_UID, HOME_UID = "govorun-engineer", "govorun-operator", "govorun-home"

_id = 0


def nid() -> int:
    global _id
    _id += 1
    return _id


def col(selector: str, text: Optional[str] = None, typ: str = "string") -> Dict[str, str]:
    return {"selector": selector, "text": text or selector, "type": typ}


def target(path: str, columns: List[Dict[str, str]], ref: str = "A", fmt: str = "table", root: str = "") -> Dict[str, Any]:
    return {"refId": ref, "datasource": DS, "type": "json", "source": "url", "url": "${sim}" + path,
            "url_options": {"method": "GET"}, "parser": "backend", "format": fmt, "root_selector": root,
            "columns": columns}


def by_name(name: str, *props: Dict[str, Any]) -> Dict[str, Any]:
    return {"matcher": {"id": "byName", "options": name}, "properties": list(props)}


def prop(pid: str, value: Any) -> Dict[str, Any]:
    return {"id": pid, "value": value}


def hidden(name: str) -> Dict[str, Any]:
    return by_name(name, prop("custom.hidden", True))


def link(title: str, url: str) -> Dict[str, Any]:
    return prop("links", [{"title": title, "url": url, "targetBlank": False}])


def stat(title: str, field: str, typ: str, x: int, y: int, w: int, h: int = 4, unit: Optional[str] = None,
         mappings: Optional[list] = None, thresholds: Optional[list] = None, color_mode: str = "background",
         decimals: Optional[int] = None, desc: str = "") -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "color": {"mode": "thresholds"},
        "thresholds": {"mode": "absolute", "steps": thresholds or [
            {"color": "#2a3340" if color_mode == "background" else "#e6edf3", "value": None}]},
        "mappings": mappings or [],
    }
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "id": nid(), "type": "stat", "title": title, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": f"/^{field}$/", "values": False},
                    "orientation": "auto", "textMode": "value", "colorMode": color_mode, "graphMode": "none",
                    "justifyMode": "center", "wideLayout": True},
        "targets": [target("/g/summary", [col(field, field, typ)])],
    }


def value_map(mapping: Dict[str, str]) -> List[Dict[str, Any]]:
    return [{"type": "value", "options": {k: {"color": c, "index": i} for i, (k, c) in enumerate(mapping.items())}}]


def text_panel(title: str, content: str, x: int, y: int, w: int, h: int, mode: str = "markdown") -> Dict[str, Any]:
    return {"id": nid(), "type": "text", "title": title, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "options": {"mode": mode, "content": content}}


def sim_var() -> Dict[str, Any]:
    return {"name": "sim", "type": "constant", "hide": 2, "query": SIM_URL,
            "current": {"text": SIM_URL, "value": SIM_URL}, "label": "sim"}


def dashboard(uid: str, title: str, panels: List[Dict[str, Any]], variables: List[Dict[str, Any]],
              refresh: str = "2s", tags: Optional[List[str]] = None, hide_time: bool = False) -> Dict[str, Any]:
    return {
        "uid": uid, "title": title, "tags": tags or ["govorun", "rca"], "timezone": "browser",
        "schemaVersion": 39, "version": 1, "editable": True, "graphTooltip": 1,
        "refresh": refresh, "time": {"from": "now-5m", "to": "now"},
        "timepicker": {"refresh_intervals": ["1s", "2s", "5s", "10s", "30s"], "hidden": hide_time},
        "templating": {"list": variables}, "panels": panels,
        "links": [
            {"title": "Инженер", "type": "link", "url": f"/d/{ENG_UID}", "icon": "dashboard", "targetBlank": False},
            {"title": "Оператор", "type": "link", "url": f"/d/{OP_UID}", "icon": "bolt", "targetBlank": False},
        ],
    }


# ---------------------------------------------------------------------------
# Engineer dashboard
# ---------------------------------------------------------------------------

def fix_link(action: str) -> str:
    """Data link for a repair. Grafana SPA-routes same-origin links, so the link does not call the sim:
    it sets the hidden variable `fix` = "sub.node_id.comp.nonce" (nonce = ${__from}, new on every refresh)
    and the action banner panel (/sim/act/frame?req=${fix}) performs the repair in place."""
    return (f"/d/{ENG_UID}?var-host=${{host}}&var-fix={action}.${{__from}}&refresh=2s&${{__url_time_range}}")


def engineer(gov: Govorun) -> Dict[str, Any]:
    p: List[Dict[str, Any]] = []
    red, green, blue = "#f85149", "#3fb950", "#58a6ff"

    # --- status row --------------------------------------------------------
    p.append(stat("Статус", "status", "string", 0, 0, 3,
                  mappings=value_map({"НОРМА": green, "ИНЦИДЕНТ": red, "УСТРАНЁН": blue})))
    p.append(stat("Инцидент", "incident_id", "string", 3, 0, 3, color_mode="none"))
    p.append(stat("Прошло", "elapsed_s", "number", 6, 0, 2, unit="s", color_mode="none"))
    p.append(stat("Первопричина (GNN №1)", "rc", "string", 8, 0, 6, color_mode="value",
                  thresholds=[{"color": "#ffa657", "value": None}],
                  desc="Подсистема узла, которую GNN (GATv2Hetero) поставила на первое место среди всех кандидатов"))
    p.append(stat("Уверенность", "confidence", "number", 14, 0, 3, unit="percentunit", decimals=0,
                  thresholds=[{"color": "#8b98a8", "value": None}, {"color": "#d29922", "value": 0.5}, {"color": red, "value": 0.9}],
                  color_mode="value", desc="Оценка GNN для первопричины №1"))
    p.append(stat("Тип сбоя (эвристика)", "fault", "string", 17, 0, 4, color_mode="value",
                  desc="GNN определяет узел, а не тип; тип — по сигнатуре метрик подсистемы-первопричины"))
    p.append(stat("Задач в риске", "jobs_at_risk", "number", 21, 0, 3, color_mode="value",
                  desc="Задачи, запущенные на узле-первопричине или за его коммутатором"))

    # --- rack map + topology + RCA ------------------------------------------
    racks = text_panel("Карта стоек «Говоруна» — все 100 узлов (цвет — оценка GNN, клик по узлу → детализация)",
                       '<iframe src="/sim/racks" style="width:100%;height:100%;min-height:360px;border:0;'
                       'background:transparent" scrolling="no"></iframe>', 0, 4, 14, 13, mode="html")
    racks["options"]["code"] = {"language": "html", "showLineNumbers": False}
    p.append(racks)
    p.append({
        "id": nid(), "type": "nodeGraph", "title": "Сетевая топология: spine → leaf → стойки и подозреваемые узлы (кольцо — оценка GNN, клик → детализация)",
        "datasource": DS, "gridPos": {"x": 0, "y": 17, "w": 24, "h": 11},
        "fieldConfig": {"defaults": {"links": [{"title": "Детализация узла", "url": f"/d/{ENG_UID}?var-host=${{__data.fields.id}}"}]},
                        "overrides": [
                            by_name("arc__fault", prop("color", {"fixedColor": red, "mode": "fixed"}), prop("displayName", "оценка GNN")),
                            by_name("arc__ok", prop("color", {"fixedColor": "#2a3340", "mode": "fixed"}), prop("displayName", "норма")),
                        ]},
        "options": {"nodes": {"mainStatUnit": "", "secondaryStatUnit": ""}},
        "targets": [
            target("/g/topology/nodes", [col("id"), col("title"), col("subTitle"), col("mainStat"), col("secondaryStat"),
                                         col("arc__fault", typ="number"), col("arc__ok", typ="number"), col("detail__type")],
                   ref="nodes", fmt="node-graph-nodes"),
            target("/g/topology/edges", [col("id"), col("source"), col("target"), col("mainStat")],
                   ref="edges", fmt="node-graph-edges"),
        ],
    })
    p.append({
        "id": nid(), "type": "table", "title": "Первопричины — ранжирование GNN",
        "datasource": DS, "gridPos": {"x": 14, "y": 4, "w": 10, "h": 13},
        "fieldConfig": {
            "defaults": {"custom": {"align": "left", "cellOptions": {"type": "auto"}, "inspect": False}},
            "overrides": [
                by_name("rank", prop("displayName", "#"), prop("custom.width", 40)),
                by_name("label", prop("displayName", "Подсистема"), prop("custom.width", 185),
                        link("Детализация узла", f"/d/{ENG_UID}?var-host=${{__data.fields.place}}")),
                by_name("score", prop("displayName", "Оценка"), prop("custom.width", 100), prop("min", 0), prop("max", 1),
                        prop("decimals", 3),
                        prop("custom.cellOptions", {"type": "gauge", "mode": "basic", "valueDisplayMode": "text"}),
                        prop("thresholds", {"mode": "absolute", "steps": [{"color": "#6e7681", "value": None},
                                                                          {"color": "#d29922", "value": 0.3},
                                                                          {"color": red, "value": 0.8}]})),
                by_name("metrics", prop("displayName", "Аномальные метрики (σ)")),
                by_name("action", prop("displayName", "Действие"), prop("custom.width", 110),
                        prop("custom.cellOptions", {"type": "color-text"}),
                        prop("mappings", value_map({"починить": green, "проверено — не причина": "#8b98a8"})),
                        link("Починить подсистему", fix_link("${__data.fields.sub}.${__data.fields.node_id}."))),
                hidden("sub"), hidden("node_id"), hidden("place"), hidden("rack"), hidden("sub_ru"),
            ],
        },
        "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
        "targets": [target("/g/rca", [col("rank", typ="number"), col("label"), col("score", typ="number"), col("action"),
                                      col("metrics"), col("sub"), col("node_id", typ="number"), col("place"),
                                      col("rack"), col("sub_ru")])],
    })

    # --- drill-down --------------------------------------------------------
    p.append({"id": nid(), "type": "row", "title": "Детализация: $host  (auto = первопричина №1)", "collapsed": False,
              "gridPos": {"x": 0, "y": 18, "w": 24, "h": 1}, "panels": []})
    p.append({
        "id": nid(), "type": "table", "title": "Узел", "datasource": DS, "gridPos": {"x": 0, "y": 19, "w": 24, "h": 4},
        "fieldConfig": {"defaults": {"custom": {"align": "left"}}, "overrides": [
            by_name("name", prop("displayName", "Узел"), prop("custom.width", 160)),
            by_name("class", prop("displayName", "Класс")), by_name("rack", prop("displayName", "Стойка")),
            by_name("jobs", prop("displayName", "Задач SLURM"), prop("custom.width", 110)),
            by_name("gnn", prop("displayName", "Оценки GNN по подсистемам")),
        ]},
        "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
        "targets": [target("/g/node?host=${host}", [col("name"), col("class"), col("rack"), col("jobs", typ="number"), col("gnn")])],
    })
    p.append({
        "id": nid(), "type": "table", "title": "Компоненты узла и датчики (найдите конкретный неисправный компонент)",
        "datasource": DS, "gridPos": {"x": 0, "y": 23, "w": 16, "h": 13},
        "fieldConfig": {"defaults": {"custom": {"align": "left", "cellOptions": {"type": "auto"}}}, "overrides": [
            by_name("component", prop("displayName", "Компонент"), prop("custom.width", 165)),
            by_name("model", prop("displayName", "Модель"), prop("custom.width", 135)),
            by_name("status", prop("displayName", "Статус"), prop("custom.width", 70),
                    prop("custom.cellOptions", {"type": "color-background"}),
                    prop("mappings", value_map({"OK": "#1f6f3a", "СБОЙ": red}))),
            by_name("sensors", prop("displayName", "Датчики")),
            by_name("action", prop("displayName", "Действие"), prop("custom.width", 150),
                    prop("custom.cellOptions", {"type": "color-text"}),
                    prop("mappings", value_map({"заменить / починить": green, "не диагностируется моделью": "#8b98a8"})),
                    link("Заменить / починить компонент",
                         fix_link("${__data.fields.sub}.${__data.fields.node_id}.${__data.fields.id}"))),
            hidden("sub"), hidden("node_id"), hidden("id"),
        ]},
        "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
        "targets": [target("/g/components?host=${host}", [col("component"), col("status"), col("sensors"), col("model"),
                                                          col("action"), col("sub"), col("node_id", typ="number"), col("id")])],
    })

    def ts_panel(title: str, x: int, y: int, w: int, h: int, fields: List[tuple], right: Optional[str] = None) -> Dict[str, Any]:
        cols = [col("time", "time", "timestamp_epoch")] + [col(f, name, "number") for f, name, _u in fields]
        overrides = [by_name(name, prop("unit", unit)) for _f, name, unit in fields if unit]
        if right:
            overrides.append(by_name(right, prop("custom.axisPlacement", "right")))
        return {
            "id": nid(), "type": "timeseries", "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "fieldConfig": {"defaults": {"custom": {"lineWidth": 2, "fillOpacity": 8, "showPoints": "never", "spanNulls": True},
                                         "color": {"mode": "palette-classic"}}, "overrides": overrides},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
            "targets": [target("/g/timeseries?host=${host}", cols)],
        }

    p.append(ts_panel("Температуры и частоты", 16, 23, 8, 6,
                      [("cpu_temp", "CPU, °C", "celsius"), ("gpu_temp", "GPU, °C", "celsius"),
                       ("cpu_freq", "Частота CPU, ГГц", "")], right="Частота CPU, ГГц"))
    p.append(ts_panel("Память, диски, сеть", 16, 29, 8, 7,
                      [("mem_used", "RAM, %", "percent"), ("swap", "Swap, %", "percent"), ("disk_usage", "Заполнение диска, %", "percent"),
                       ("disk_lat", "Задержка диска, мс", "ms"), ("net_loss", "Потери пакетов leaf, %", "percent")],
                      right="Задержка диска, мс"))

    # --- playbook + log ----------------------------------------------------
    p.append({
        "id": nid(), "type": "table", "title": "План устранения (RAG/LLM + Semantic Firewall)", "datasource": DS,
        "gridPos": {"x": 0, "y": 36, "w": 14, "h": 9},
        "fieldConfig": {"defaults": {"custom": {"align": "left", "cellOptions": {"type": "auto"}}}, "overrides": [
            by_name("step", prop("displayName", "#"), prop("custom.width", 40)),
            by_name("action", prop("displayName", "Действие"), prop("custom.width", 230)),
            by_name("target", prop("displayName", "Цель"), prop("custom.width", 180)),
            by_name("params", prop("displayName", "Параметры")),
            by_name("priority", prop("displayName", "Приоритет"), prop("custom.width", 95),
                    prop("custom.cellOptions", {"type": "color-text"}),
                    prop("mappings", value_map({"CRITICAL": red, "HIGH": "#d29922", "NORMAL": "#8b98a8"}))),
            by_name("ttr_s", prop("displayName", "TTR"), prop("unit", "s"), prop("custom.width", 70)),
        ]},
        "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
        "targets": [target("/g/playbook", [col("step", typ="number"), col("action"), col("target"), col("params"),
                                           col("priority"), col("ttr_s", typ="number")])],
    })
    p.append({
        "id": nid(), "type": "table", "title": "Журнал событий", "datasource": DS,
        "gridPos": {"x": 14, "y": 36, "w": 10, "h": 9},
        "fieldConfig": {"defaults": {"custom": {"align": "left"}}, "overrides": [
            by_name("time", prop("displayName", "Время"), prop("unit", "dateTimeAsLocal"), prop("custom.width", 150)),
            by_name("who", prop("displayName", "Источник"), prop("custom.width", 90)),
            by_name("text", prop("displayName", "Событие")),
        ]},
        "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
        "targets": [target("/g/events", [col("time", typ="timestamp_epoch"), col("who"), col("text")])],
    })

    for panel in p:
        # the Infinity backend parser returns columns alphabetically: put them back in the declared order
        if panel["type"] == "table":
            names = [c["text"] for c in panel["targets"][0]["columns"]]
            panel["transformations"] = [{"id": "organize", "options": {"indexByName": {n: i for i, n in enumerate(names)}}}]
    for panel in p:          # everything from the drill-down row on sits below the 26-row overview
        if panel["gridPos"]["y"] >= 18:
            panel["gridPos"]["y"] += 10

    for panel in p:          # room for the action banner under the status row
        if panel["gridPos"]["y"] >= 4:
            panel["gridPos"]["y"] += 2
    banner = text_panel("", '<iframe src="/sim/act/frame?req=${fix:percentencode}" style="width:100%;height:52px;'
                            'border:0;display:block" scrolling="no"></iframe>', 0, 4, 24, 2, mode="html")
    banner["transparent"] = True
    banner["options"]["code"] = {"language": "html", "showLineNumbers": False}
    p.append(banner)

    hosts = ["auto"] + [gov.leaf_name(i) for i in range(4)] + [h.name for h in gov.hosts]
    host_var = {
        "name": "host", "label": "Узел", "type": "custom", "query": ",".join(hosts),
        "current": {"text": "auto", "value": "auto"},
        "options": [{"text": h, "value": h, "selected": h == "auto"} for h in hosts],
        "multi": False, "includeAll": False,
    }
    fix_var = {"name": "fix", "type": "textbox", "hide": 2, "query": "", "current": {"text": "", "value": ""},
               "options": [], "label": "fix"}
    return dashboard(ENG_UID, "Говорун — инженер (мониторинг и RCA)", p, [sim_var(), host_var, fix_var])


# ---------------------------------------------------------------------------
# Operator + home dashboards
# ---------------------------------------------------------------------------

def operator() -> Dict[str, Any]:
    iframe = ('<iframe src="/sim/operator" style="width:100%;height:1040px;border:0;border-radius:8px;'
              'background:#0d1117"></iframe>')
    panels = [text_panel("", iframe, 0, 0, 24, 36, mode="html")]
    panels[0]["options"]["code"] = {"language": "html", "showLineNumbers": False}
    return dashboard(OP_UID, "Говорун — оператор (сценарий сбоя)", panels, [], refresh="", tags=["govorun"], hide_time=True)


def home() -> Dict[str, Any]:
    md = f"""
## «Говорун» — интерактивная демонстрация RCA

| Ноутбук | Роль | Что делает |
|---|---|---|
| 1 | **[Оператор → открыть](/d/{OP_UID}?kiosk)** | Выбирает стойку → узел → компонент (CPU, DIMM, PMEM, диск/OST, GPU, uplink…) и ломает его |
| 2 | **[Инженер → открыть](/d/{ENG_UID})** | Видит тревогу, первопричины от GNN, датчики компонентов, план устранения и чинит |

Топология: 4 стойки, 100 узлов (H04 Cascade Lake + Optane, Xeon Gold + IB, AMD EPYC + 8×A100, 8×H100, Lustre OSS/MDS, login),
4 leaf + 2 spine, 500 задач SLURM — граф того размера, на котором обучена GATv2Hetero.

Ссылка `?kiosk` открывает дашборд без меню Grafana (выход — Esc).
"""
    return dashboard(HOME_UID, "Говорун — старт", [text_panel("", md, 0, 0, 24, 12)], [], refresh="", tags=["govorun"])


def main() -> int:
    import argparse

    global SIM_URL
    p = argparse.ArgumentParser(description="Generate «Говорун» Grafana dashboards")
    p.add_argument("--sim-url", default=SIM_URL,
                   help="URL of the simulator as seen by the Grafana SERVER (default: docker service http://sim:8000)")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    SIM_URL = args.sim_url
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gov = Govorun()
    for name, d in (("govorun_engineer.json", engineer(gov)), ("govorun_operator.json", operator()),
                    ("govorun_home.json", home())):
        (out / name).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
