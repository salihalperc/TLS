# TLS Service Classification - Live Web Demo Design Document

Nov 5, 2026 (status updated Dec 11, 2026, chronological rebuild) · Salih Alper Çetin

## 0. Status and adjustments (read first)

- **Status:** M0–M4 are implemented and their automated tests pass (`demo/tests/`). The M3 manual live tests are closed (Dec 18: own-traffic parity 3/3, rehearsal pcap, `ipt_rounding` floor kept; docs/status.md "M3 live validation"). M4 done with reduced scope (Dec 18, section 15). M5 done (Dec 22, section 15). Open: one manual item of the acceptance checklist (section 14).
- **Chronological rebuild (Dec 11):** `artifacts/` (label_map, train-fitted scaler, feature_order, ppi_config, sni_domains) and `models/` (`cnn.pt` = `cnn_seed1.pt`, `mlp.pt`, `rf.joblib`, `manifest.json` with hashes) come from the chronological split (train W-2021-40 Mon–Sat, validation Sun 2021-10-10, test W-2021-41) and are tested in `tests/test_artifacts.py`.
- **Offline parity:** on all 200,000 stored test flows, tensors rebuilt from raw datazoo PPI arrays match the stored ones exactly (`results/preprocessing_parity.json` → `ppi_parity.max_abs_diff_per_channel` = 0.0). Reloaded on the CPU, `models/cnn.pt` reproduces the saved test predictions with agreement 0.999995 (`model_parity.cnn_pred_agreement`). The one differing flow is an exact tie between two classes; the model was trained on MPS (Apple GPU). Fixture: `results/fixtures/parity_500.npz` (500 seeded-random test flows). Transform: `artifacts/ppi_config.json` (log1p(ms), ±1 direction, size/1500, first 30 payload packets, zero padding, no clipping).
- **Not yet proven on own traffic:** live packets → PPI arrays against tshark. The test exists (section 5) and SKIPs until the own-traffic pcap is recorded.
- **Model choices for the demo:** CNN is the main model. **MLP is not shown.** ~~RF optional second opinion~~ **dropped from the live table (M4 scope decision, Dec 18):** the RF needs whole-flow statistics, so it predicts only after the flow ends, which can take minutes (FIN/RST or up to the 300 s idle / 319 s active timeout); its model file is ~1.2 GB; and its offline test macro-F1 is clearly below the CNN's (RF test macro-F1 0.6909 (`results/verified_numbers.json` → `metrics.rf.test_macro_f1`) versus CNN 0.8565 ± 0.0050 (`metrics.cnn.test_macro_f1`); model file 1,188.9 MB (`results/rf_train_eval.json` → `saved_model.size_mb`)). The RF stays in the offline results panel, which lists RF, MLP, MLP ablation (labelled) and CNN test scores from `results/verified_numbers.json`. Sections 6 ("Final (RF)"), 7 (`rf` field, `show_rf`) and 8 (RF on/off, RF column) are superseded by this: there is no `rf` field, no `rf_enabled`, no RF column, and the RF is never loaded by the demo.
- Reuse the existing build functions in `src/` and the artifacts; never reimplement transforms in `demo/`.
- Start implementation at **M1** (section 15). Stop after each milestone and show files + test output.

## 1. Purpose and scope

The demo shows the trained models labelling our own TLS traffic live, in a browser. The professor sees each new HTTPS connection appear and get a predicted service within its first packets. The demo uses only flow metadata: packet sizes, directions, timing and flow statistics. It never reads payload, and it never uses the SNI as a model input.

**What the professor sees**

- A presenter opens sites on the demo laptop (YouTube, Google, GitHub, a news site, and so on).
- Each new TLS-over-TCP flow appears in a live table and gets a prediction as soon as it reaches N packets (default N = 30, matching the training data).
- For every flow the table shows the top-3 predicted services, the confidence, and the SNI as a *reference label*. The SNI is never shown to the model.
- A detail panel draws the selected flow's packet sequence (size × direction over time), which is the signal the 1D-CNN reads.
- A running counter compares predictions with the SNI-derived label, so the audience sees live accuracy, not only the offline test score.

**In scope**

- Live capture on the presenter's own laptop (macOS; Linux optional).
- Replay of a saved pcap, and replay of CESNET-TLS22 test flows. Both act as fallbacks.
- The CNN as the main model, with RF as an optional second opinion.
- A local web UI served from the same laptop.

**Out of scope**

- QUIC / HTTP/3 traffic. The model was trained on TLS over TCP only, so QUIC is disabled during the demo (section 4).
- Retraining or fine-tuning on our own traffic.
- Capturing anyone else's traffic, or any deployment beyond the laptop.
- Payload inspection or decryption.

## 2. Prerequisites

| ID | Item | Status |
| --- | --- | --- |
| P1 | Target = service (APP), 183 classes | Done |
| P2 | label_map.json with real service names (and parent category if available) | Done (check category field) |
| P3 | Frozen preprocessing artifacts | Done |
| P4 | Exported CNN and RF with manifest + hashes | Done |
| P5 | CPU inference time per flow measured | Done: `results/verified_numbers.json` → `inference_cpu_1k` (CPU, 4 threads, 20 timed calls on 1,000 flows, median + IQR; `scripts/verify_report_numbers.py`) |
| P6 | MLP sanity | MLP not shown in demo |

**Target.** APP is the main target. Show the parent category next to each prediction if label_map has it (a lookup, not a second model).

## 3. System architecture

Three input sources feed one pipeline, so the models and the UI are the same in every mode. Capture runs as root in its own process; everything after the queue runs as a normal user.

```
[Live capture (root)] ─┐
[PCAP replay]         ─┼─> [Flow assembler] ──> [Feature builder] ──> [Inference (CPU)] ──> [FastAPI server] ──> [Web UI]
[Dataset replay]      ─┘     5-tuple, client      src/ + artifacts/     CNN at 30 payload      WebSocket /ws        flow table, KPIs
                             side, skip zero-     CNN: PPI 3x30         packets; RF (lazy)     REST /api/*          PPI chart, top-3
                             payload, timeouts    RF: 11 stats at end   at flow end; top-3     not root             Chart.js
                                   │
                                   └── SNI (reference label only) ─────────────────────────────> [FastAPI server]
```

The SNI goes from the flow assembler straight to the server as a reference label. It never passes through the feature builder or the models.

## 4. Packet capture and flow assembly

**Capture**

- Tool: Wireshark's `dumpcap` (M3; scapy was the original plan). BPF filter `tcp port 443`, no promiscuous mode, classic pcap on a pipe, kernel snaplen = `capture.snaplen` (section 11). `dumpcap` is the only privileged process (ChmodBPF group access on macOS, or `sudo -n dumpcap` via `run_demo.sh --sudo-capture`); `python -m demo.capture live` runs as a normal user, parses the pipe and emits metadata-only JSON lines; the server starts it as a child (`LiveSource`).
- Interface: set by config (`capture.iface`, `en0` on macOS Wi-Fi).
- Per packet, keep only: timestamp, src/dst IP and port, TCP flags, TCP payload length, and, for the client's ClientHello, the bytes needed to parse the SNI. Everything else is cut at once in memory.
- Before the demo, disable QUIC in the browser (Chrome: `chrome://flags/#enable-quic` → Disabled; Firefox: `network.http.http3.enable = false`). Otherwise most Google and YouTube traffic goes over UDP 443 and never reaches the model.

**Flow assembly**

- Flow key: the 5-tuple sorted so both directions map to the same flow.
- Client = the side that sent the SYN. If the SYN was missed, the side with the ephemeral (higher) port is the client.
- A flow is **ready to classify** when it has 30 packets with TCP payload, or when it ends early.
- A flow **ends** on FIN/RST, after `idle_timeout_s` of inactivity, or when its duration reaches `active_timeout_s` (`demo/config.yaml`). Both timeouts come from the stored data so that no stored flow is split: `idle_timeout_s` = 300 = ceil(`results/demo_ppi_facts.json` → `max_ipt_ms_all_splits` / 1000) and `active_timeout_s` = 319 = ceil(`max_ppi_span_ms_all_splits` / 1000). The design's 30 s idle and 300 s active would split stored flows (`*.flows_with_gap_gt_30000ms`, `*.flows_with_ppi_span_gt_300000ms`). Checked by `demo/tests/test_dataset_parity.py` (`test_configured_idle_timeout_splits_no_stored_flow`, `test_configured_active_timeout_splits_no_stored_flow`).
- Keep a flow only if it has a TLS ClientHello, is bidirectional, and has at least 3 packets (the dataset's inclusion rule).
- Limit memory: at most 2,000 live flows; evict the oldest idle flow when full.

**SNI parsing (reference label only)**

- Parse the SNI from the ClientHello with a small hand parser of the `server_name` extension (`demo/tls_sni.py`).
- Store it in a field named `reference_sni`. The feature builder must not be able to read this field (rule F0).

## 5. Feature parity with CESNET-TLS22

**Rules**

- **F0, no leakage.** The model input never contains SNI, IP addresses, ports, or the reference label. The feature builder receives a `FlowRecord` without these fields. A unit test checks this.
- **F1, one code path.** The demo uses the transforms in `src/` and the fitted artifacts in `artifacts/`. It never re-implements `log1p`, scaling, or clipping.
- **F2, same feature order.** Read from `artifacts/feature_order.json`.

**PPI sequence (CNN input, 3 × 30)** — per `artifacts/ppi_config.json`:

| Channel | Definition | Live computation |
| --- | --- | --- |
| Sequence | First 30 packets of the bidirectional flow that carry TCP payload; pure ACKs skipped; zero-padded | Count only packets with TCP payload length > 0, in arrival order, both directions |
| 0: inter-packet time | ms since previous kept packet, first = 0, then log1p | `(t_i − t_{i−1}) × 1000`, then the stored transform |
| 1: direction | +1 client → server, −1 server → client | From the flow's client side |
| 2: size | TCP payload length / 1500 | `len(tcp.payload) / 1500` |

**Flow statistics (RF input, 11 features)**: BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION (whole flow, available only at flow end), PPI_LEN, PPI_DURATION, PPI_ROUNDTRIPS (after 30 payload packets), and 3 derived (BYTES/PACKETS, BYTES_REV/PACKETS_REV, log1p(BYTES_REV/(BYTES+1)) as in the corrected `src/preprocess.py`). The live definitions of BYTES/PACKETS (IP length / count over all packets per direction) are unverified; RF is only a second opinion.

**Consequence.** The CNN can predict after 30 payload packets, usually within a second. The RF can only predict when the flow ends; the UI shows it as a later second opinion.

**Parity tests**

1. Offline (done): rebuilt CESNET tensors match stored tensors (max abs diff < 1e-6), fixture-based (`demo/tests/test_dataset_parity.py`).
2. **Live:** `demo/tests/test_pcap_parity.py` builds PPI with the demo's assembler and compares sizes, directions and IPT (ms) with what tshark reports for the same packets (zero-payload packets skipped, payload length = `tcp.len`). It passes on a synthetic pcap. The own-traffic fixture `demo/tests/fixtures/live_parity.pcap` (headers + ClientHello only) is **git-ignored** (it holds our IPs and visited domains), so it is never committed; without it the two own-traffic tests **SKIP** with the command to record it (`venv/bin/python -m demo.capture record --iface en0 --duration 60 --out demo/tests/fixtures/live_parity.pcap`). A SKIP is not a pass.

## 6. Inference and early classification

1. **Early (CNN).** At 30 payload packets, or at flow end if the flow is shorter. Zero-padded exactly as in training.
2. **Final (RF, optional, lazy-loaded).** At flow end, from the 11 flow statistics. If CNN and RF disagree, the row shows both.
3. **Optional progressive mode.** Run the CNN at 10 and 20 packets (zero-padded) and show confidence growth. Label it "not evaluated offline".

**Output per prediction:** top-3 classes with softmax probabilities; service name (and category) from `label_map.json`; confidence = top-1 probability; inference latency in ms.

**Uncertain label.** If top-1 probability < τ (default 0.5, config), show "uncertain" with the top-3. The model is closed-set; τ is a display rule, not a calibrated reject option.

**Performance:** load models once at start-up (RF lazily on first use or when enabled); CPU, `torch.no_grad()`, `model.eval()`; batch ready flows every 100 ms; measure latency instead of claiming it.

## 7. Backend API and message schema

One FastAPI process serves the UI, a WebSocket stream and REST endpoints. Capture runs as root in a separate process and sends flow records over a local queue (`multiprocessing.Queue` or localhost ZeroMQ). The web server does not run as root.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Static UI (`demo/web/index.html`) |
| GET | `/present` | Presentation: exported slides plus the demo in an iframe as the live slide, `?live_after=6` (`demo/present.py`, section 8) |
| GET | `/present/slides/{name}` | One exported slide PNG |
| WS | `/ws` | Pushes `flow_update` and `stats` messages |
| GET | `/api/status` | Mode, interface, model versions, uptime, flows seen |
| POST | `/api/mode` | `{"mode": "live" \| "pcap" \| "dataset", "source": "..."}` |
| POST | `/api/config` | `{"tau": 0.5, "show_rf": true}` |
| GET | `/api/metrics` | Offline results from `models/manifest.json` / verified numbers |
| GET | `/api/flow/{id}` | Full PPI arrays of one flow for the detail chart |

**`flow_update` message** (values are placeholders):

```json
{
  "type": "flow_update",
  "flow_id": "f-000123",
  "first_seen": "2026-11-20T10:15:32.104Z",
  "server": "203.0.113.10:443",
  "reference_sni": "www.youtube.com",
  "reference_label": "youtube",
  "n_payload_packets": 30,
  "state": "classified",
  "cnn": {"top3": [["youtube", 0.91], ["google-www", 0.04], ["google-ads", 0.02]],
          "category": "Streaming media", "uncertain": false, "latency_ms": 6.2},
  "rf": null,
  "match": true
}
```

- `state`: `collecting` → `classified` → `ended`. RF fills `rf` on `ended` when enabled.
- `reference_label` = SNI mapped to a training class via the dataset's service→domain list, or `null`. `match` is `null` when `reference_label` is `null`.

**`stats` message (every 1 s):** `flows_seen` (TLS flows, i.e. with a ClientHello, since the mode started), `open_tls_flows` (those not ended yet), `open_flows` (all TCP flows in the flow table, also without a ClientHello; can exceed `flows_seen`), flows classified, matched / comparable, running accuracy, count per predicted category, `mean_latency_ms` (mean wall time per inference batch, each batch counted once; not divided by the batch size) and `latency_batches` (number of batches).

## 8. Web UI

One page, readable on a projector: large type, light theme, few colours. Plain HTML + vanilla JS + Chart.js 4.4.1 (vendored, works offline). No build step.

| Area | Content |
| --- | --- |
| Header bar | Title, mode badge (LIVE / PCAP / DATASET), interface, model version, pause button, τ slider, RF on/off |
| KPI row | TLS flows seen (of them open; TCP flows tracked, with the number without a ClientHello; definitions in the tooltip) · classified · running accuracy vs SNI (with n, e.g. "41 / 52 = 79%") · batch latency (CPU): running mean, plus the offline batched time per 1,000 flows from `results/verified_numbers.json` |
| Live flow table | Newest first, max 50 rows: time, server IP:port (DATASET: "n/a (dataset)"), SNI (reference, greyed), packets so far, CNN prediction + category, confidence bar, batch latency (ms), top-3 on hover, RF prediction (when ended), match ✓ / ✗ / –. Collecting rows show "17 / 30 packets". Fixed column widths: long SNI / server text is cut with an ellipsis, full text in the tooltip |
| Flow detail (on row click) | PPI chart: x = packet index 1–30, bar = payload size, above axis = client → server, below = server → client, line = IPT on second axis; top-3 probabilities as horizontal bars |
| Category chart | Flows per predicted category in the last 5 minutes |
| Offline results panel | Test macro-F1 and accuracy of RF, MLP, CNN, test period, number of classes — read from files, not typed into HTML |

Behaviour: new rows fade in; rows update in place; uncertain = grey italics with "?"; mismatches show predicted and reference side by side; toggle to hide flows whose SNI matches no training class; WebSocket drop → banner + reconnect every 2 s.

**Presentation page (`/present`, Dec 31).** Slide PNGs from `scripts/export_slides.py` on a 16:9 stage, with one live slide: a header and the demo UI in a same-origin iframe, loaded as `/?theme=light` (`?theme=light|dark` wins over the OS setting; plain `/` follows it). The iframe is loaded once and hidden with `visibility`, so its size, its WebSocket and the running mode are kept between slides. One key handler listens in both windows; it ignores keys while an input or select has the focus. Entering the live slide never starts, switches or restarts a mode.

## 9. Demo modes and fallbacks

| Mode | Input | Use | Scoring |
| --- | --- | --- | --- |
| LIVE | Packets sniffed on the laptop interface | Main demo | Against SNI reference label |
| PCAP | Rehearsal pcap replayed at real speed (or 2×) | Fallback | Against SNI reference label |
| DATASET | CESNET-TLS22 test flows (W-2021-41) streamed from PPI arrays | Model on its own distribution | Against true dataset label |

Fallback order: LIVE → PCAP (`demo/data/rehearsal.pcap`) → DATASET; one click, no restart. Other failures: no network → phone hotspot or PCAP; capture permission error → start script prints the fix; few TLS flows → prepared site list in private windows.

## 10. Pre-demo validation

1. Offline parity test passes (done) and live pcap-vs-tshark parity test passes.
2. Leakage test: a `FlowRecord` with and without a fake SNI/IP/port gives an identical model input.
3. Rehearsal capture: browse 10–15 sites from the training class list for 10 minutes; save `rehearsal.pcap` (headers only).
4. Live accuracy: replay in PCAP mode; record top-1 and top-3 accuracy vs SNI label, share with no matching class, share uncertain → `demo/VALIDATION.md`.
5. Pick the demo site list from classes the model recognises in our traffic, and say so openly.
6. Dry run of the 5-minute script on the presentation laptop, on battery, QUIC disabled.

If live accuracy is far below the offline test accuracy of the demo model (`results/predictions/cnn_seed1_metrics.json` → `test_accuracy`, shown by `/api/metrics` → `demo_model.test_accuracy`), that is a finding (domain shift), not a failure. Do not tune τ or the site list without reporting it.

## 11. Privacy, ethics and known limitations

- Capture only on the presenter's own laptop and traffic; no promiscuous mode on shared networks.
- Metadata only; never store payload. Kernel snaplen = 2048 (`demo/config.yaml` → `capture.snaplen`, M3): one snaplen applies to every packet and must cover a ~1.8 kB ClientHello; every other packet is cut to its headers in memory at once, and `demo.capture record` writes only headers + ClientHello.
- No personal accounts on screen; clean browser profile.
- Delete live session data when the demo stops, unless recording is on.

Limitations to state: domain shift (CESNET backbone 2021 vs our network 2026); closed set; TLS over TCP only (QUIC disabled); SNI reference is noisy (one service, many domains; shared CDNs); ECH hides SNI (reference missing, model unaffected).

## 12. Repository layout, dependencies and setup

```
TLS/
├── src/            # existing preprocessing and model code (reuse)
├── artifacts/      # scaler.joblib, feature_order.json, label_map.json, ppi_config.json, sni_domains.json
├── models/         # cnn.pt (= cnn_seed1.pt), mlp.pt, rf.joblib (not in git), manifest.json
└── demo/
    ├── capture.py      # dumpcap (only privileged process) -> pipe -> metadata JSON lines
    ├── flows.py        # FlowTable, FlowRecord, timeouts, client side
    ├── tls_sni.py      # ClientHello SNI parser (reference only)
    ├── features.py     # FlowRecord -> CNN tensor / RF vector via src/
    ├── inference.py    # model loading (RF lazy), batching, top-3, threshold
    ├── sources.py      # LiveSource, PcapSource, DatasetSource
    ├── sni_map.py      # SNI -> training class (reference label)
    ├── server.py       # FastAPI app, /ws, REST
    ├── ws_clients.py   # one bounded queue + sender task per WebSocket client; slow clients are closed
    ├── config.yaml     # interface, tau, timeouts, N packets, ports, rf_enabled
    ├── present.py      # /present: slide list and page
    ├── web/            # index.html, app.js, style.css; present.html, present.js, present.css
    ├── pipeline.py     # clock-driven core (FlowTable + inference), testable without a server
    ├── eval_pcap.py    # replays a pcap under all ipt_rounding modes (M3 task)
    ├── data/           # rehearsal.pcap (git-ignored)
    ├── tests/          # 14 test files; tests/fixtures/ (own traffic) is git-ignored
    ├── run_demo.sh     # permission check + start capture + start server
    ├── VALIDATION.template.md  # tracked: structure and commands, all own-traffic values TBD
    └── VALIDATION.md   # git-ignored (own-traffic results)
```

Dependencies: `requirements-demo.txt` with exact `==` versions (fastapi, starlette, uvicorn, websockets); reuse pinned torch, scikit-learn, numpy, pandas, `cesnet-datazoo==0.2.0`. Chart.js 4.4.1 vendored in `demo/web/vendor/`. Capture needs Wireshark (`dumpcap`; `tshark` for the parity test).

Setup: install requirements; macOS ChmodBPF (or sudo for capture); disable QUIC; `./demo/run_demo.sh --iface en0`; open `http://localhost:8000`.

## 13. Five-minute demo script

| Time | What | Says or shows |
| --- | --- | --- |
| 0:00–0:45 | Offline results panel | Task, chronological split (train W-2021-40 Mon–Sat → validation Sun 2021-10-10 → test W-2021-41), models and test macro-F1 |
| 0:45–1:15 | Start LIVE | "The model sees only packet sizes, directions and timing. The SNI column is only our answer key." |
| 1:15–3:00 | Browse 4–5 prepared sites | Rows fill to 30 packets and get predictions; click a row to show the PPI chart |
| 3:00–3:30 | A wrong or uncertain row | Closed set, SNI noise, domain shift with a real example |
| 3:30–4:15 | Switch to DATASET | Running accuracy approaches the offline score; contrast with live |
| 4:15–5:00 | KPI row + VALIDATION.md | Rehearsal live accuracy, latency, limits; questions |

Keep a second tab with PCAP mode ready.

## 14. Acceptance checklist

Checked Dec 22 (M5). `[x]` done, `[ ]` open. Test names are in `demo/tests/`; the test run is in docs/status.md "Demo M5".

- [x] UI shows service names, not codes. — `test_inference.py::test_output_format_and_uncertain_rule`, `test_server.py::test_rest_and_websocket`; names from `artifacts/label_map.json`.
- [x] Offline parity test passes (fixture). — `test_dataset_parity.py` (`test_records_cnn_input_equals_stored_tensor`, `test_packet_path_reproduces_stored_tensor_all_ipt_modes`).
- [x] Live pcap-vs-tshark parity test passes. — `test_pcap_parity.py::test_own_traffic_fixture_matches_tshark`; report §9 "Offline parity". Needs the git-ignored own-traffic fixture; SKIPs in a fresh clone.
- [x] Leakage test passes: changing SNI, IP or port does not change the model input. — `test_leakage.py` (`test_changing_sni_ip_port_does_not_change_model_input`, `test_capture_path_sni_ip_port_do_not_reach_model_input`).
- [x] Flow tests pass: client side, zero-payload skipping, timeouts, bidirectional merge. — `test_flows.py` (`test_client_side_*`, `test_bidirectional_merge_and_zero_payload_skipping`, `test_idle_timeout`, `test_active_timeout`).
- [x] LIVE mode, QUIC disabled: CNN prediction at 30 payload packets, or a provisional one after `quiet_trigger_s` of silence; timed by hand. — Measured by hand on 2026-12-22 (user), from opening a site to the first prediction: 4–5 s for the first site after server start (cold), 1–2 s afterwards. The first case is either the cold first inference or the 5 s quiet trigger for flows under 30 payload packets; not separated by the timing. A separate check the same day (3 fresh processes) put the cold first inference at 1.0–26.8 ms, which is too short to explain seconds. Timed before the start-up warm-up inference (`CnnPredictor.warm_up`) was added. Also in `demo/VALIDATION.md` section 7. (Reworded Dec 22 to match the design; before: "a prediction within 2 s of opening a site", which a short flow that stays open cannot meet with `quiet_trigger_s` = 5 s.)
- [x] PCAP and DATASET modes work and switch without a restart. — `test_modes.py` (`test_mode_switching_live_pcap_dataset_pcap`, `test_pcap_source_matches_direct_packets_at_every_speed`); commit 3fd8dac.
- [x] RF can be switched off; app starts fast with RF off. — Superseded by the M4 scope decision (section 0): the RF is never loaded. `test_modes.py::test_rf_not_in_live_path_and_not_loaded` (also prints the start-up time).
- [x] Mean inference latency per flow is measured and shown. — Shown as batch latency: each flow's value is the wall time of its whole batch, not a per-flow share. `test_pipeline.py::test_batch_latency_per_flow_and_running_mean`, `test_server.py::test_rest_and_websocket`; M5.
- [x] Offline results panel reads its numbers from files. — `test_server.py::test_rest_and_websocket` (macro-F1, class count and offline latency compared with `results/verified_numbers.json`).
- [x] Live accuracy from rehearsal is in `VALIDATION.md`. — `demo/VALIDATION.md` section 4 (git-ignored); aggregates in report §9; commit 05ffd5a. Structure: `demo/VALIDATION.template.md`.
- [x] No payload written to disk; web server not root. — `test_capture.py::test_trimmed_file_has_no_payload_and_parses_identically`, `test_pcap_parity.py::test_fixture_holds_headers_and_client_hello_only` (recordings keep headers and, for the SNI, the ClientHello; LIVE writes no traffic). Root: `demo/server.py` `main()`, `demo/capture.py` `main()` and `demo/run_demo.sh` refuse to run as root (by code reading, no automated test).
- [x] `run_demo.sh` checks capture permission and prints the fix. — `test_capture.py::test_permission_diagnosis_prints_exact_fix` (the text printed by `demo.capture check`, which `run_demo.sh` calls first and exits 2 on failure).
- [ ] Full 5-minute script runs once on the presentation laptop. — **Open (manual):** rehearsal on the presentation laptop and network, on battery, QUIC disabled (section 10 step 6).

## 15. Milestones

- **M0** Artifacts and models — **done** (regenerated from the chronological build on Dec 11; section 0).
- **M1** `demo/flows.py` + `demo/features.py` + leakage test, using DatasetSource only; reuse the offline parity fixture — **done**.
  - **Additions (Nov 7, timeouts updated Dec 11):** idle and active timeouts from the stored data (section 4: 300 s / 319 s, `results/demo_ppi_facts.json`); quiet trigger: a flow with < 30 payload packets that is quiet for `quiet_trigger_s` (5 s) gets a provisional CNN prediction, re-predicted after more packets, final on FIN/RST/timeout or at 30 packets; UI label "provisional (n<30)".
- **M2** `demo/inference.py` + `demo/server.py` + web UI in DATASET mode (table, KPI row, detail chart, category chart, offline results panel) — **done**.
  - **Deviations (Nov 7):** (a) PPI detail chart = two stacked charts sharing the packet axis (size × direction; IPT as log1p(ms)) instead of one dual-axis chart; (b) Chart.js 4.4.1 vendored in `demo/web/vendor/` (sha256 in its README) instead of loaded from a CDN, so the UI works offline; (c) DATASET mode streams a seeded random order of all 200,000 stored test flows (tensor inverted exactly) through the same FlowTable path as live; (d) `demo/pipeline.py` added (clock-driven core, testable without a server); (e) basic WebSocket reconnect banner already in M2; (f) dependencies pinned in `requirements-demo.txt` (fastapi 0.115.12, starlette 0.46.2, uvicorn 0.34.2, websockets 15.0.1).
  - **Dec 11:** the offline results panel (`/api/metrics`) reads only existing keys: `results/verified_numbers.json` (metrics, `inference_cpu_1k`), the demo model's tag from `models/cnn.pt` and its metrics from `results/predictions/<tag>_metrics.json`.
- **M3** `demo/capture.py` + `tls_sni.py` + `sni_map.py` + LIVE mode; `run_demo.sh` with permission check; live pcap-vs-tshark parity test — **code done; manual live tests open.**
  - **Deviations (Nov 11):** (a) capture = Wireshark `dumpcap` instead of scapy (section 4); no new Python dependency. (b) Kernel snaplen = 2048, not 128 (section 11). (c) ClientHello reassembled over up to 8 TCP segments; the SNI is set on the segment that completes it (FlowTable accepts a later SNI). (d) `sni_map`: patterns from servicemap.csv → `artifacts/sni_domains.json` (`scripts/build_sni_map.py`); exact match first, else most specific wildcard; `*.d` also matches `d` (config, our choice); servicemap tags that are not training classes give no reference label. (e) `demo/eval_pcap.py` prepared for the IPT rounding task (replays a pcap under all three modes, writes `results/demo_ipt_rounding.json`). (f) Parity test matches tshark streams to demo flows by 5-tuple + first payload time; a demo flow ended by FIN/RST must equal a prefix of tshark's list (packets after RST form a new demo flow).
  - **Open (manual):** record the own-traffic parity pcap and run `test_pcap_parity.py`; record the rehearsal pcap; **IPT rounding task:** replay it under `ipt_rounding` = floor, round, floor_timestamps; compare live top-1/top-3 accuracy vs the SNI label; pick one and record it in `VALIDATION.md` as a choice made on our own traffic (the dataset build that converted ipfixprobe's microsecond timestamps to ms is not published). `ipt_rounding: floor` is provisional until then.
- **M4** PcapSource, mode switching, uncertain threshold, ~~lazy RF second opinion~~, reconnect banner — **done, reduced scope (Dec 18, branch demo-m4).**
  - **Done:** `PcapSource` (demo/sources.py) replays a pcap through the live parsing path (pcapio → capture Extractor → Packet → FlowTable) at 1×, 2× or max speed (`pcap.file`, `pcap.speed`, `pcap.max_packets_per_tick` in demo/config.yaml; missing file → mode shown unavailable). `POST /api/mode` switches live / pcap / dataset without restart: the old source is stopped (LIVE: SIGTERM to `demo.capture live`, which now stops dumpcap in a SIGTERM handler; child reaped, reader threads joined), a new flow table and pipeline start (KPIs reset), every UI gets a new snapshot. Header: three mode buttons (active highlighted, unavailable greyed out with the reason), PCAP speed selector, τ slider (0.0–0.9, `POST /api/config {"tau": x}`); rows with top-1 < τ grey/italic with "?" and top-3 on hover; τ shown in the KPI row; footer: τ is a display rule, not a calibrated reject option. Tests: demo/tests/test_modes.py.
  - **Dropped:** the RF second opinion (section 0: flow-end only, ~1.2 GB, offline macro-F1 clearly below the CNN). The reconnect banner already existed since M2.
- **M5** Latency display, `VALIDATION.md` template, README section for the demo — **done (Dec 22, branch demo-m5).**
  - **Done:** batch latency (ms) per flow in the table and as a running mean in the KPI row, "Batch latency (CPU)", with the offline batched time per 1,000 flows next to it (`results/verified_numbers.json` → `inference_cpu_1k`); `demo/VALIDATION.template.md`; README "Live demo"; acceptance checklist with evidence (section 14).
  - **Open (manual):** the two unchecked items in section 14.

Stop after each milestone, show the files and test output, and wait for review.

## References

- Luxemburk, J., Čejka, T., [Fine-grained TLS services classification with reject option](https://ar5iv.labs.arxiv.org/html/2202.11984) (arXiv 2202.11984).
- [CESNET-TLS22 dataset on Zenodo](https://zenodo.org/record/7730771).
- [cesnet-datazoo feature documentation](https://cesnet.github.io/cesnet-datazoo/features).