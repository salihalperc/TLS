# TLS Service Classification - Live Web Demo Design Document

Nov 5, 2026 (status updated Nov 7, 2026) · Salih Alper Çetin

## 0. Status and adjustments (read first)

- **M0 is done.** `artifacts/` (exact original scaler, feature_order, label_map with real service names, ppi_config) and `models/` (cnn.pt with weights, rf.joblib, manifest.json with hashes) exist and are tested in `tests/test_artifacts.py`.
- **Offline parity is proven** for the CNN input: tensors rebuilt from raw datazoo PPI arrays match the stored ones exactly (max abs diff 0.0), and the saved CNN reproduces the saved predictions 100%. Fixture: `results/fixtures/parity_500.npz`. Transform: `artifacts/ppi_config.json` (log1p(ms), ±1 direction, size/1500, first 30 payload packets, zero padding, no clipping).
- **Not yet proven:** live packets → PPI arrays. This must be tested against tshark (section 5).
- **Model choices for the demo:** CNN is the main model. **MLP is not shown.** RF is an optional "second opinion" at flow end, **loaded lazily** (`models/rf.joblib` is 1.17 GB) and switchable off in config. The offline results panel may still list all three models' test scores from the manifest/report.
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
| P5 | CPU inference time per flow measured | Done (CNN ~158.8 ms / 1,000 flows; RF ~26.2 ms / 1,000 flows) |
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

- Library: scapy `AsyncSniffer` (or `pyshark` as a fallback). BPF filter: `tcp port 443`.
- Interface: set by config (`en0` on macOS Wi-Fi). Capture needs root (`sudo`) or BPF read permission (on macOS, Wireshark's ChmodBPF helper).
- Per packet, keep only: timestamp, src/dst IP and port, TCP flags, TCP payload length, and, for the first client packet with payload, the raw bytes needed to parse the SNI. Drop everything else at once.
- Before the demo, disable QUIC in the browser (Chrome: `chrome://flags/#enable-quic` → Disabled; Firefox: `network.http.http3.enable = false`). Otherwise most Google and YouTube traffic goes over UDP 443 and never reaches the model.

**Flow assembly**

- Flow key: the 5-tuple sorted so both directions map to the same flow.
- Client = the side that sent the SYN. If the SYN was missed, the side with the ephemeral (higher) port is the client.
- A flow is **ready to classify** when it has 30 packets with TCP payload, or when it ends early.
- A flow **ends** on FIN/RST from both sides, after 30 s of inactivity, or after 300 s active (the export limit the CESNET paper reports).
- Keep a flow only if it has a TLS ClientHello, is bidirectional, and has at least 3 packets (the dataset's inclusion rule).
- Limit memory: at most 2,000 live flows; evict the oldest idle flow when full.

**SNI parsing (reference label only)**

- Parse the SNI from the ClientHello (scapy's TLS layer, or a small hand parser of the `server_name` extension).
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

**Flow statistics (RF input, 11 features)**: BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION (whole flow, available only at flow end), PPI_LEN, PPI_DURATION, PPI_ROUNDTRIPS (after 30 payload packets), and 3 derived (BYTES/PACKETS, BYTES_REV/PACKETS_REV, log1p(BYTES_REV/(BYTES+1)) as in the corrected `src/preprocess.py`). Note: 8.7% of matched dataset flows differ in BYTES/PACKETS/DURATION; RF is only a second opinion.

**Consequence.** The CNN can predict after 30 payload packets, usually within a second. The RF can only predict when the flow ends; the UI shows it as a later second opinion.

**Parity tests**

1. Offline (done): rebuilt CESNET tensors match stored tensors (max abs diff < 1e-6), fixture-based.
2. **Live (to do):** capture ~20 of our own flows to a pcap; build PPI with the demo's assembler and compare sizes, directions and IPT (ms) with what tshark reports for the same packets (zero-payload packets skipped, payload length = `tcp.len`). Put this in `demo/tests/test_pcap_parity.py` with a small committed pcap fixture (headers only).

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

**`stats` message (every 1 s):** flows seen, flows classified, matched / comparable, running accuracy, count per predicted category, mean latency.

## 8. Web UI

One page, readable on a projector: large type, light theme, few colours. Plain HTML + vanilla JS + Chart.js from a pinned CDN version. No build step.

| Area | Content |
| --- | --- |
| Header bar | Title, mode badge (LIVE / PCAP / DATASET), interface, model version, pause button, τ slider, RF on/off |
| KPI row | Flows seen · classified · running accuracy vs SNI (with n, e.g. "41 / 52 = 79%") · mean latency |
| Live flow table | Newest first, max 50 rows: time, server IP:port, SNI (reference, greyed), packets so far, CNN prediction + category, confidence bar, top-3 on hover, RF prediction (when ended), match ✓ / ✗ / –. Collecting rows show "17 / 30 packets" |
| Flow detail (on row click) | PPI chart: x = packet index 1–30, bar = payload size, above axis = client → server, below = server → client, line = IPT on second axis; top-3 probabilities as horizontal bars |
| Category chart | Flows per predicted category in the last 5 minutes |
| Offline results panel | Test macro-F1 and accuracy of RF, MLP, CNN, test period, number of classes — read from files, not typed into HTML |

Behaviour: new rows fade in; rows update in place; uncertain = grey italics with "?"; mismatches show predicted and reference side by side; toggle to hide flows whose SNI matches no training class; WebSocket drop → banner + reconnect every 2 s.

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

If live accuracy is far below the offline 0.89, that is a finding (domain shift), not a failure. Do not tune τ or the site list without reporting it.

## 11. Privacy, ethics and known limitations

- Capture only on the presenter's own laptop and traffic; no promiscuous mode on shared networks.
- Metadata only; never store payload; trim pcaps to headers (snaplen 128 plus ClientHello).
- No personal accounts on screen; clean browser profile.
- Delete live session data when the demo stops, unless recording is on.

Limitations to state: domain shift (CESNET backbone 2021 vs our network 2026); closed set; TLS over TCP only (QUIC disabled); SNI reference is noisy (one service, many domains; shared CDNs); ECH hides SNI (reference missing, model unaffected).

## 12. Repository layout, dependencies and setup

```
TLS/
├── src/            # existing preprocessing and model code (reuse)
├── artifacts/      # scaler.joblib, feature_order.json, label_map.json, ppi_config.json
├── models/         # cnn.pt, rf.joblib (1.17 GB, not in git), manifest.json
└── demo/
    ├── capture.py      # sniffer process (root) -> queue
    ├── flows.py        # FlowTable, FlowRecord, timeouts, client side
    ├── tls_sni.py      # ClientHello SNI parser (reference only)
    ├── features.py     # FlowRecord -> CNN tensor / RF vector via src/
    ├── inference.py    # model loading (RF lazy), batching, top-3, threshold
    ├── sources.py      # LiveSource, PcapSource, DatasetSource
    ├── sni_map.py      # SNI -> training class (reference label)
    ├── server.py       # FastAPI app, /ws, REST
    ├── config.yaml     # interface, tau, timeouts, N packets, ports, rf_enabled
    ├── web/            # index.html, app.js, style.css
    ├── data/           # rehearsal.pcap (git-ignored), small fixtures
    ├── tests/          # test_flows.py, test_leakage.py, test_pcap_parity.py
    ├── run_demo.sh     # permission check + start capture + start server
    └── VALIDATION.md
```

Dependencies: `requirements-demo.txt` with exact `==` versions (scapy, fastapi, uvicorn[standard], pyyaml, pyzmq if used); reuse pinned torch, scikit-learn, numpy, pandas, `cesnet-datazoo==0.2.0`. Chart.js from cdnjs/jsDelivr at a fixed version.

Setup: install requirements; macOS ChmodBPF (or sudo for capture); disable QUIC; `./demo/run_demo.sh --iface en0`; open `http://localhost:8000`.

## 13. Five-minute demo script

| Time | What | Says or shows |
| --- | --- | --- |
| 0:00–0:45 | Offline results panel | Task, time split (W-2021-40 → W-2021-41), models and test macro-F1 |
| 0:45–1:15 | Start LIVE | "The model sees only packet sizes, directions and timing. The SNI column is only our answer key." |
| 1:15–3:00 | Browse 4–5 prepared sites | Rows fill to 30 packets and get predictions; click a row to show the PPI chart |
| 3:00–3:30 | A wrong or uncertain row | Closed set, SNI noise, domain shift with a real example |
| 3:30–4:15 | Switch to DATASET | Running accuracy approaches the offline score; contrast with live |
| 4:15–5:00 | KPI row + VALIDATION.md | Rehearsal live accuracy, latency, limits; questions |

Keep a second tab with PCAP mode ready.

## 14. Acceptance checklist

- [ ] UI shows service names, not codes.
- [ ] Offline parity test passes (fixture).
- [ ] Live pcap-vs-tshark parity test passes.
- [ ] Leakage test passes: changing SNI, IP or port does not change the model input.
- [ ] Flow tests pass: client side, zero-payload skipping, timeouts, bidirectional merge.
- [ ] LIVE mode shows a prediction within 2 s of opening a site, with QUIC disabled.
- [ ] PCAP and DATASET modes work and switch without a restart.
- [ ] RF can be switched off; app starts fast with RF off.
- [ ] Mean inference latency per flow is measured and shown.
- [ ] Offline results panel reads its numbers from files.
- [ ] Live accuracy from rehearsal is in `VALIDATION.md`.
- [ ] No payload written to disk; web server not root.
- [ ] `run_demo.sh` checks capture permission and prints the fix.
- [ ] Full 5-minute script runs once on the presentation laptop.

## 15. Milestones

- **M0** Artifacts and models — **done**.
- **M1** `demo/flows.py` + `demo/features.py` + leakage test, using DatasetSource only; reuse the offline parity fixture.
- **M1 additions (Nov 7):** idle timeout 285 s (max in-PPI gap in stored data, `results/demo_ppi_facts.json`; 30 s would split flows); quiet trigger: a flow with < 30 payload packets that is quiet for `quiet_trigger_s` (5 s) gets a provisional CNN prediction, re-predicted after more packets, final on FIN/RST/timeout or at 30 packets; UI label "provisional (n<30)".
- **M2 deviations (Nov 7):** (a) PPI detail chart = two stacked charts sharing the packet axis (size × direction; IPT as log1p(ms)) instead of one dual-axis chart; (b) Chart.js 4.4.1 vendored in `demo/web/vendor/` (sha256 in its README) instead of loaded from a CDN, so the UI works offline; (c) DATASET mode streams a seeded random order of all 200,000 stored test flows (tensor inverted exactly) through the same FlowTable path as live; (d) `demo/pipeline.py` added (clock-driven core, testable without a server); (e) basic WebSocket reconnect banner already in M2; (f) dependencies pinned in `requirements-demo.txt` (fastapi 0.115.12, starlette 0.46.2, uvicorn 0.34.2, websockets 15.0.1).
- **M3 deviations (Nov 11):** (a) capture = Wireshark `dumpcap` (BPF filter `tcp port 443`, no promiscuous mode, pcap on a pipe) instead of scapy; dumpcap is the only privileged process (ChmodBPF group access, or `sudo -n dumpcap` with `run_demo.sh --sudo-capture`); `python -m demo.capture live` (normal user) parses the pipe and emits metadata-only JSON lines; the server starts it as a child (LiveSource); no new Python dependency. (b) Kernel snaplen = 2048, not 128: a snaplen applies to every packet and must cover a ~1.8 kB ClientHello (en0 has TSO); every other packet is cut to its headers in memory at once, bytes after the ClientHello end too; `demo.capture record` writes only headers + ClientHello (`orig_len` kept). (c) ClientHello reassembled over up to 8 TCP segments; the SNI is set on the segment that completes it (FlowTable accepts a later SNI). (d) `sni_map`: patterns from servicemap.csv → `artifacts/sni_domains.json` (`scripts/build_sni_map.py`); exact match first, else most specific wildcard; `*.d` also matches `d` (config, our choice); servicemap tags that are not training classes give no reference label. (e) `demo/eval_pcap.py` prepared for the IPT rounding task (replays a pcap under all three modes, writes `results/demo_ipt_rounding.json`); not run yet, `ipt_rounding: floor` stays provisional. (f) Parity test matches tshark streams to demo flows by 5-tuple + first payload time; a demo flow ended by FIN/RST must equal a prefix of tshark's list (packets after RST form a new demo flow).
- **M2** `demo/inference.py` + `demo/server.py` + web UI in DATASET mode (table, KPI row, detail chart, category chart, offline results panel).
- **M3** `demo/capture.py` + `tls_sni.py` + `sni_map.py` + LIVE mode; separate root capture process; `run_demo.sh` with permission check; live pcap-vs-tshark parity test. **IPT rounding task:** replay the rehearsal pcap under `ipt_rounding` = floor, round, floor_timestamps; compare live top-1/top-3 accuracy vs the SNI label; pick one and record it in `VALIDATION.md` as a choice made on our own traffic (the dataset build that converted ipfixprobe's microsecond timestamps to ms is not published).
- **M4** PcapSource, mode switching, uncertain threshold, lazy RF second opinion, reconnect banner.
- **M5** Latency display, `VALIDATION.md` template, README section for the demo.

Stop after each milestone, show the files and test output, and wait for review.

## References

- Luxemburk, J., Čejka, T., [Fine-grained TLS services classification with reject option](https://ar5iv.labs.arxiv.org/html/2202.11984) (arXiv 2202.11984).
- [CESNET-TLS22 dataset on Zenodo](https://zenodo.org/record/7730771).
- [cesnet-datazoo feature documentation](https://cesnet.github.io/cesnet-datazoo/features).