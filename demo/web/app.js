// Demo UI (docs/demo_design.md section 8). Plain JS + vendored Chart.js 4.4.1. All numbers come from the server.
"use strict";

const MAX_ROWS = 50;
const rows = new Map();          // flow_id -> latest flow_update
let selected = null;
let detailTimer = null;
let ws = null;
let tau = 0.5;                   // display threshold (server: POST /api/config); a row is uncertain if top-1 < tau
let tauDragging = false;

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const fmt = (n) => (n == null ? "–" : Number(n).toLocaleString("en-US"));

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// ---------------------------------------------------------------- charts
Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
Chart.defaults.animation = false;
function axisColors() {
  return { ticks: { color: css("--text-secondary") }, grid: { color: css("--grid") }, border: { color: css("--border") } };
}

const labels30 = Array.from({ length: 30 }, (_, i) => String(i + 1));
function ppiChart(canvas, yTitle, tooltipLabel, yTick) {
  const ax = axisColors();
  return new Chart(canvas, {
    type: "bar",
    data: { labels: labels30, datasets: [
      { label: "client → server", data: [], backgroundColor: css("--series-1"), borderRadius: 4, borderSkipped: "start" },
      { label: "server → client", data: [], backgroundColor: css("--series-2"), borderRadius: 4, borderSkipped: "start" },
    ] },
    options: {
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: tooltipLabel } } },
      scales: {
        x: { stacked: true, ...ax, grid: { display: false }, ticks: { ...ax.ticks, maxRotation: 0, autoSkip: true, maxTicksLimit: 10 }, title: { display: true, text: "payload packet #", color: css("--text-muted") } },
        y: { stacked: true, ...ax, title: { display: false, text: yTitle }, ticks: { ...ax.ticks, callback: yTick } },
      },
      datasets: { bar: { categoryPercentage: 0.9, barPercentage: 0.9 } },
    },
  });
}
let cSize, cIpt, cTop3, cCat;
let currentDetail = null;

function initCharts() {
  cSize = ppiChart($("c-size"), "bytes",
    (ctx) => `${ctx.dataset.label}: ${Math.abs(ctx.raw)} bytes`, (v) => Math.abs(v));
  cIpt = ppiChart($("c-ipt"), "log1p(ms)",
    (ctx) => {
      const ms = currentDetail ? currentDetail.ppi.ipt_ms[ctx.dataIndex] : null;
      return `${ctx.dataset.label}: ${ms} ms (log1p = ${Number(ctx.raw).toFixed(2)})`;
    }, (v) => v);
  const ax = axisColors();
  cTop3 = new Chart($("c-top3"), {
    type: "bar",
    data: { labels: [], datasets: [{ label: "probability", data: [], backgroundColor: css("--series-1"), borderRadius: 4, borderSkipped: "start" }] },
    options: {
      indexAxis: "y", maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => pct(c.raw) } } },
      scales: { x: { min: 0, max: 1, ...ax, ticks: { ...ax.ticks, callback: (v) => pct(v, 0) } },
                y: { ...ax, grid: { display: false }, ticks: { ...ax.ticks, color: css("--text-primary") } } },
    },
  });
  cCat = new Chart($("c-cat"), {
    type: "bar",
    data: { labels: [], datasets: [{ label: "flows", data: [], backgroundColor: css("--series-1"), borderRadius: 4, borderSkipped: "start" }] },
    options: {
      indexAxis: "y", maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw} flows` } } },
      scales: { x: { beginAtZero: true, ...ax, ticks: { ...ax.ticks, precision: 0 } },
                y: { ...ax, grid: { display: false }, ticks: { ...ax.ticks, color: css("--text-primary") } } },
    },
  });
}

function drawDetail(d) {
  currentDetail = d;
  const p = d.ppi, n = 30;
  const c2s = Array(n).fill(null), s2c = Array(n).fill(null), i1 = Array(n).fill(null), i2 = Array(n).fill(null);
  p.sizes.forEach((s, i) => {
    const ipt = Math.log1p(Math.max(p.ipt_ms[i], 0));
    if (p.directions[i] > 0) { c2s[i] = s; i1[i] = ipt; } else { s2c[i] = -s; i2[i] = ipt; }
  });
  cSize.data.datasets[0].data = c2s; cSize.data.datasets[1].data = s2c; cSize.update();
  cIpt.data.datasets[0].data = i1; cIpt.data.datasets[1].data = i2; cIpt.update();
  const top = d.cnn ? d.cnn.top3 : [];
  cTop3.data.labels = top.map(([name, prob]) => `${name} · ${pct(prob)}`);
  cTop3.data.datasets[0].data = top.map(([, prob]) => prob);
  cTop3.update();
  const prov = d.cnn && !d.cnn.final ? ` · provisional (n=${d.cnn.n_payload_packets}<${d.n_target || 30})` : "";
  $("top3-title").textContent = d.cnn ? `Top-3 probabilities${prov}` : "Top-3 probabilities · not predicted yet";
  $("detail-id").textContent = `${d.flow_id} · ${d.server} · ${d.n_payload_packets} payload packets · ${d.state}`;
  $("detail-empty").hidden = true;
  $("detail").hidden = false;
}

async function loadDetail(fid) {
  try {
    const r = await fetch(`/api/flow/${encodeURIComponent(fid)}`);
    if (r.ok && selected === fid) drawDetail(await r.json());
  } catch (e) { /* server gone; banner shows it */ }
}

function scheduleDetail(fid) {             // throttle refreshes of the selected flow
  if (detailTimer) return;
  detailTimer = setTimeout(() => { detailTimer = null; loadDetail(fid); }, 300);
}

// ---------------------------------------------------------------- table
function renderRow(tr, f) {
  tr.replaceChildren();
  const t = new Date(f.first_seen);
  tr.append(el("td", null, t.toLocaleTimeString("en-GB")));
  const server = el("td", "clip", f.server);           // .clip: one line with an ellipsis, full text in the tooltip
  server.title = f.server;
  const ref = el("td", "ref clip");
  if (f.reference_kind === "sni" && f.reference_sni) {   // live: the SNI, below it the class it maps to (or none)
    ref.append(el("span", "ref-sni clip", f.reference_sni),
               el("span", "ref-class clip", f.reference_label ? `→ ${f.reference_label}` : "(no class)"));
    ref.title = `${f.reference_sni} ${f.reference_label ? `→ ${f.reference_label}` : "(no class)"}`;
  } else {
    ref.textContent = f.reference_label ?? f.reference_sni ?? "–";
    ref.title = ref.textContent;
  }
  tr.append(server, ref);
  const nPk = f.n_payload_packets ?? 0, nT = f.n_target ?? 30;
  tr.append(el("td", nPk < nT && f.state !== "ended" ? "collecting" : null, `${Math.min(nPk, nT)} / ${nT}`));

  const pred = el("td", "pred");
  const conf = el("td");
  const lat = el("td", "num");
  const c = f.cnn;
  tr.className = "";
  if (!c) {
    pred.append(el("span", "collecting", "collecting…"));
  } else {
    const uncertain = c.top3[0][1] < tau;          // recomputed here so a new τ applies to every shown row
    const name = el("span", "pred-name", c.top3[0][0] + (uncertain ? " ?" : ""));
    pred.append(name);
    if (!c.final) { tr.classList.add("provisional"); pred.append(el("span", "tag", `provisional (n<${nT})`)); }
    if (uncertain) { tr.classList.add("uncertain"); pred.append(el("span", "tag", "uncertain")); }
    pred.append(el("span", "pred-cat", c.category ?? ""));
    tr.title = pred.title = "Top-3: " + c.top3.map(([n, p]) => `${n} ${pct(p)}`).join(", ");
    const wrap = el("div", "conf"), track = el("div", "conf-track"), fill = el("div", "conf-fill");
    fill.style.width = `${(100 * c.top3[0][1]).toFixed(1)}%`;
    track.append(fill); wrap.append(track, el("span", null, pct(c.top3[0][1], 0)));
    conf.append(wrap);
    lat.textContent = c.latency_ms.toFixed(1);
    lat.title = `batch latency (CPU): ${c.latency_ms.toFixed(1)} ms for a batch of ${fmt(c.batch_size)} flow(s)`;
  }
  tr.append(pred, conf, lat);
  const m = el("td");
  if (f.match === true) { m.className = "match-yes"; m.textContent = "✓"; m.title = "match"; m.setAttribute("aria-label", "match"); }
  else if (f.match === false) {
    m.className = "match-no"; m.textContent = "✗";
    m.title = `miss: predicted ${c.top3[0][0]}, reference ${f.reference_label}`;
    m.setAttribute("aria-label", m.title);
  } else { m.className = "match-na"; m.textContent = "–"; m.title = "no prediction or no reference"; }
  tr.append(m);
  if (f.flow_id === selected) tr.classList.add("selected");
}

function upsert(f, fresh) {
  rows.set(f.flow_id, Object.assign(rows.get(f.flow_id) || {}, f));
  const tbody = $("flows").tBodies[0];
  let tr = tbody.querySelector(`tr[data-id="${CSS.escape(f.flow_id)}"]`);
  if (!tr) {
    tr = document.createElement("tr");
    tr.dataset.id = f.flow_id;
    tr.addEventListener("click", () => select(f.flow_id));
    // newest first by first_seen_s
    const before = [...tbody.rows].find((r) => (rows.get(r.dataset.id)?.first_seen_s ?? 0) < (f.first_seen_s ?? 0));
    tbody.insertBefore(tr, before || null);
    while (tbody.rows.length > MAX_ROWS) {
      const last = tbody.rows[tbody.rows.length - 1];
      rows.delete(last.dataset.id);
      last.remove();
    }
    if (!tr.isConnected) return;           // older than every shown row
  }
  renderRow(tr, rows.get(f.flow_id));
  if (fresh) tr.classList.add("fresh");
  if (f.flow_id === selected) scheduleDetail(selected);
  else if (selected === null && f.cnn && f.cnn.final) select(f.flow_id);   // never leave the detail panel empty
}

function rerenderRows() {
  for (const tr of $("flows").tBodies[0].rows) {
    const f = rows.get(tr.dataset.id);
    if (f) renderRow(tr, f);
  }
}

function clearTable() {
  rows.clear(); $("flows").tBodies[0].replaceChildren();
  selected = null; currentDetail = null;
  $("detail").hidden = true; $("detail-empty").hidden = false; $("detail-id").textContent = "select a row";
}

function select(fid) {
  selected = fid;
  for (const r of $("flows").tBodies[0].rows) r.classList.toggle("selected", r.dataset.id === fid);
  loadDetail(fid);
}

// ---------------------------------------------------------------- KPIs, status, categories
function showStats(s) {
  $("k-seen").textContent = fmt(s.flows_seen);
  $("k-open").textContent = `${fmt(s.open_tls_flows)} of them still open`;
  $("k-tracked").textContent = `TCP flows tracked: ${fmt(s.open_flows)} (${fmt(s.open_flows - s.open_tls_flows)} without ClientHello)`;
  $("k-final").textContent = fmt(s.flows_classified);
  $("k-prov").textContent = `${fmt(s.provisional_predictions)} provisional predictions so far`;
  $("k-acc").textContent = s.comparable ? `${fmt(s.matched)} / ${fmt(s.comparable)} = ${pct(s.running_accuracy, 0)}` : "–";
  $("k-top3").textContent = s.comparable ? `top-3: ${fmt(s.top3_matched)} / ${fmt(s.comparable)} = ${pct(s.running_top3_accuracy, 0)}` : " ";
  $("k-tau").textContent = `τ = ${tau.toFixed(2)}`;
  $("k-lat").textContent = s.mean_latency_ms == null ? "–" : `${s.mean_latency_ms.toFixed(1)} ms`;
  $("k-lat-n").textContent = `running mean over ${fmt(s.latency_batches)} batches`;
  const entries = Object.entries(s.category_counts || {});
  const top = entries.slice(0, 8);
  const other = entries.slice(8).reduce((a, [, v]) => a + v, 0);
  if (other) top.push(["Other", other]);
  cCat.data.labels = top.map(([k]) => k);
  cCat.data.datasets[0].data = top.map(([, v]) => v);
  cCat.update();
  $("cat-window").textContent = `final predictions, last ${Math.round((s.category_window_s || 300) / 60)} min`;
  if (s.status) showStatus(s.status);
}

function setTau(t) {
  if (t == null || t === tau) return;
  tau = t;
  if (!tauDragging) { $("tau").value = String(t); $("tau-val").textContent = t.toFixed(2); }
  $("k-tau").textContent = `τ = ${t.toFixed(2)}`;
  rerenderRows();
}

function showStatus(st) {
  $("mode").textContent = st.mode.toUpperCase();
  let src;
  if (st.mode === "dataset") src = `CESNET-TLS22 test flows (${st.source}) · speed ${st.speed}×`;
  else if (st.mode === "pcap") {
    const p = st.pcap || {};
    src = `pcap replay ${st.source} · ${st.speed === "max" ? "max speed" : `speed ${st.speed}×`} · ` +
          `${fmt(p.packets_replayed)} / ${fmt(p.packets_total)} packets (${p.replay_time_s} / ${p.duration_s} s)`;
  } else src = `live capture on ${st.interface} (${st.bpf_filter})`;
  $("status-line").textContent =
    `${src} · model ${st.model} · quiet trigger ${st.quiet_trigger_s} s · IPT ${st.ipt_rounding}` +
    (st.source_error ? ` · CAPTURE ERROR: ${st.source_error}` : "") +
    (st.source_exhausted && !st.source_error ? " · source finished" : "");
  const why = [];
  for (const b of document.querySelectorAll(".mode-btn")) {
    const m = b.dataset.mode, av = (st.modes || {})[m] || { available: true };
    b.setAttribute("aria-pressed", String(m === st.mode));
    b.setAttribute("aria-disabled", String(!av.available));   // not `disabled`: the tooltip must still show
    b.title = av.available ? `switch to ${m} mode` : `unavailable: ${av.reason}`;
    if (!av.available) why.push(`${b.textContent} unavailable: ${av.reason}`);
  }
  $("mode-why").textContent = why.join(" · ");
  $("mode-why").hidden = !why.length;
  if (st.mode === "pcap" && st.speed != null) $("pcap-speed").value = String(st.speed);
  $("tau").max = String(st.tau_max ?? 0.9);
  setTau(st.tau);
  $("ref-head").textContent = st.mode === "dataset" ? "Dataset label" : "SNI (reference)";
  $("k-acc-label").textContent = st.mode === "dataset" ? "Running accuracy vs dataset label" : "Running accuracy vs SNI label";
  const b = $("pause");
  b.textContent = st.paused ? "Resume" : "Pause";
  b.setAttribute("aria-pressed", String(st.paused));
}

$("pause").addEventListener("click", async () => {
  const paused = $("pause").getAttribute("aria-pressed") !== "true";
  try { showStatus(await postJson("/api/pause", { paused })); } catch (e) { /* banner */ }
});

async function postJson(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
  return j;
}

function modeMsg(text) {
  $("mode-msg").textContent = text || "";
  $("mode-msg").hidden = !text;
}

async function switchMode(mode) {
  const body = { mode };
  if (mode === "pcap") body.speed = $("pcap-speed").value;
  modeMsg(`switching to ${mode}…`);
  try { showStatus(await postJson("/api/mode", body)); modeMsg(""); }   // the server also sends a new snapshot
  catch (e) { modeMsg(`Mode switch failed: ${e.message}`); }
}
for (const b of document.querySelectorAll(".mode-btn"))
  b.addEventListener("click", () => {
    if (b.getAttribute("aria-disabled") === "true") { modeMsg(b.title); return; }
    switchMode(b.dataset.mode);
  });
$("pcap-speed").addEventListener("change", () => {
  if ($("mode").textContent === "PCAP") switchMode("pcap");             // restart the replay at the new speed
});

$("tau").addEventListener("input", () => { tauDragging = true; $("tau-val").textContent = Number($("tau").value).toFixed(2); });
$("tau").addEventListener("change", async () => {
  tauDragging = false;
  try { const st = await postJson("/api/config", { tau: Number($("tau").value) }); setTau(st.tau); }
  catch (e) { modeMsg(`τ not set: ${e.message}`); }
});

// ---------------------------------------------------------------- offline panel
async function loadOffline() {
  const r = await fetch("/api/metrics");
  const m = await r.json();
  const box = $("offline");
  box.replaceChildren();
  const t = el("table", "off-table");
  const head = el("tr");
  ["Model", "Test macro-F1", "Test accuracy", "n"].forEach((h) => head.append(el("th", null, h)));
  t.append(head);
  const ms = (x) => (x.std == null ? x.mean.toFixed(4) : `${x.mean.toFixed(4)} ± ${x.std.toFixed(4)}`);
  for (const mod of m.models) {
    const tr = el("tr");
    tr.append(el("td", mod.ablation ? "ablation" : null, mod.name + (mod.shown_live ? " (live)" : "")),
              el("td", null, ms(mod.test_macro_f1)), el("td", null, ms(mod.test_accuracy)),
              el("td", null, `${mod.test_macro_f1.n_seeds} ${mod.test_macro_f1.n_seeds === 1 ? "run" : "seeds"}`));
    t.append(tr);
  }
  box.append(t);
  box.append(el("div", "off-note",
    `Train ${m.train_period} → val ${m.val_period} → test ${m.test_period} · ${fmt(m.num_classes)} services · ${fmt(m.test_flows)} test flows · ` +
    `± = sample std over seeds. Live model: ${m.demo_model.tag} (test macro-F1 ${m.demo_model.test_macro_f1.toFixed(4)}). ` +
    `The RF and MLPs are not used live.`));
  $("off-src").textContent = `from ${m.source}`;
  const op = m.offline_cpu_protocol;
  $("k-lat-off").textContent = `offline, batched: ${m.offline_cpu_ms_per_1k_flows.toFixed(1)} ms per ` +
    `${fmt(op.flows_per_call)} flows (${op.threads} threads)`;
  $("k-lat-off").title = `${m.source} → inference_cpu_1k.cnn.median_ms: median of ${op.timed_calls} calls`;
}

// ---------------------------------------------------------------- websocket
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { $("banner").hidden = true; };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "snapshot") {               // on connect and after every mode switch
      clearTable();
      showStatus(m.status);
      m.flows.forEach((f) => upsert(f, false));
      showStats(m.stats);
    } else if (m.type === "flow_update") {
      upsert(m, !rows.has(m.flow_id));
    } else if (m.type === "stats") {
      showStats(m);
    } else if (m.type === "config") {
      setTau(m.tau);
    }
  };
  ws.onclose = () => { $("banner").hidden = false; setTimeout(connect, 2000); };
}

initCharts();
loadOffline().catch(() => { $("offline").textContent = "offline results unavailable"; });
connect();
