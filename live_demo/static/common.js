// Shared helpers for operator.html and engineer.html.
// All URLs are RELATIVE so the pages work both at http://host:8000/ and behind
// nginx at http://host:3000/sim/ (same origin as Grafana).
const $ = (sel, root = document) => root.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const CLASS_COLOR = { h04: "#58a6ff", xg: "#a371f7", a100: "#3fb950", h100: "#2ea043", oss: "#d29922", mds: "#db6d28", login: "#8b98a8" };
const CLASS_SHORT = { h04: "H04", xg: "XG", a100: "A100", h100: "H100", oss: "OSS", mds: "MDS", login: "LGN" };

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

// Long-poll loop: calls onState(state) whenever the server state changes.
async function pollState(role, onState) {
  let version = -1;
  const conn = $("#conn");
  for (;;) {
    try {
      const s = await api(`api/state?role=${role}&since=${version}`);
      version = s.version;
      if (conn) { conn.classList.remove("off"); $(".lbl", conn).textContent = "на связи"; }
      onState(s);
    } catch (e) {
      if (conn) { conn.classList.add("off"); $(".lbl", conn).textContent = "нет связи с сервером"; }
      await sleep(1500);
    }
  }
}

// Rack map: spines on top, one column per rack (leaf switch + rack gear + hosts).
function renderRacks(root, topo, opts = {}) {
  root.innerHTML = "";
  const sp = document.createElement("div");
  sp.className = "spines";
  for (const s of topo.spines) sp.appendChild(tile("sw", s.name, { type: "switch", id: s.id }, opts));
  root.appendChild(sp);
  const racks = document.createElement("div");
  racks.className = "racks";
  for (const r of topo.racks) {
    const box = document.createElement("div");
    box.className = "rack";
    box.innerHTML = `<div class="rack-title">${esc(r.title)}</div>`;
    const gear = document.createElement("div");
    gear.className = "rack-gear";
    gear.appendChild(tile("sw leaf", r.leaf.title, { type: "switch", id: r.leaf.id }, opts));
    if (opts.showRackGear) for (const c of r.rack_components) gear.appendChild(tile("gear", c.label.split(" (")[0], { type: "rack", id: r.id, comp: c.id }, opts));
    box.appendChild(gear);
    const hosts = document.createElement("div");
    hosts.className = "hostgrid";
    for (const h of r.hosts) {
      const t = tile("host", "", { type: "host", id: h.idx }, opts);
      t.style.setProperty("--cls", CLASS_COLOR[h.class] || "#8b98a8");
      t.innerHTML = `<span class="hn">${esc(h.name.replace(/^(cn-|gpu-)/, ""))}</span>`;
      t.title = `${h.name} · ${h.class_title} · задач: ${h.jobs}`;
      hosts.appendChild(t);
    }
    box.appendChild(hosts);
    racks.appendChild(box);
  }
  root.appendChild(racks);
}

function tile(cls, text, ref, opts) {
  const el = document.createElement("div");
  el.className = "tile " + cls;
  el.dataset.type = ref.type;
  el.dataset.id = ref.id;
  if (ref.comp) el.dataset.comp = ref.comp;
  el.textContent = text;
  if (opts.onClick) el.addEventListener("click", () => opts.onClick(ref));
  return el;
}

function eachTile(root, fn) {
  root.querySelectorAll(".tile[data-type]").forEach((el) => fn(el, el.dataset.type, Number(el.dataset.id), el.dataset.comp));
}

// score 0..1 -> heat colour (dark slate -> amber -> red)
function heat(score) {
  const stops = [[0, [36, 48, 64]], [0.15, [110, 74, 31]], [0.5, [210, 153, 34]], [1, [248, 81, 73]]];
  const s = Math.max(0, Math.min(1, score || 0));
  for (let i = 1; i < stops.length; i++) {
    if (s <= stops[i][0]) {
      const [a, ca] = stops[i - 1], [b, cb] = stops[i];
      const t = (s - a) / (b - a);
      return `rgb(${ca.map((v, k) => Math.round(v + (cb[k] - v) * t)).join(",")})`;
    }
  }
  return "rgb(248,81,73)";
}

function fmtTime(ts) {
  return new Date(ts * 1000).toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
function fmtDur(sec) {
  sec = Math.max(0, Math.floor(sec));
  return `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
}

let toastTimer = null;
function toast(text, kind = "info", ms = 3500) {
  let el = $("#toast");
  if (!el) { el = document.createElement("div"); el.id = "toast"; document.body.appendChild(el); }
  el.className = `toast ${kind}`;
  el.textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
}

function renderLog(root, events) {
  root.innerHTML = events.map((e) =>
    `<div class="e"><span class="t">${fmtTime(e.at)}</span><span class="who-${e.who}">${esc(e.text)}</span></div>`
  ).join("") || `<span class="muted">Пока событий нет</span>`;
}

// Group a node's components for the chassis view
function groupComponents(comps) {
  const groups = [
    ["Процессоры", (c) => c.kind === "cpu"],
    ["Память", (c) => c.kind === "memsys" || c.kind === "dimm" || c.kind === "pmem"],
    ["Накопители", (c) => c.kind === "disk"],
    ["GPU", (c) => c.kind === "gpu"],
    ["Сеть", (c) => c.kind === "nic"],
    ["Коммутатор", (c) => c.kind.startsWith("sw_") || c.kind === "spine"],
    ["Инженерные системы стойки", (c) => c.kind === "cdu" || c.kind === "pdu"],
  ];
  return groups.map(([title, f]) => [title, comps.filter(f)]).filter(([, l]) => l.length);
}

let clockOffset = 0;
function syncClock(s) { clockOffset = s.server_time - Date.now() / 1000; }
function serverNow() { return Date.now() / 1000 + clockOffset; }
