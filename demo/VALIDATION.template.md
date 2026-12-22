# Demo live validation (template)

Copy this file to `demo/VALIDATION.md` (git-ignored) and replace every TBD with values from **your own** capture:

```bash
cp demo/VALIDATION.template.md demo/VALIDATION.md
```

Do not fill in this tracked file, and do not commit the pcaps, the two result JSONs or the filled-in copy: they hold
your IP addresses and visited domains. Capture only your own traffic on your own machine.

**Live numbers are a domain-shift finding, not report metrics.** If the IPT mode choice (section 3) and the live
accuracy (section 4) come from the same pcap, say so.

## 0. How to reproduce

Setup, capture permission and disabling QUIC: README "Live demo". Then, from the repository root:

```bash
# parity fixture: 60 s of browsing (headers + ClientHello only)
venv/bin/python -m demo.capture record --iface en0 --duration 60 --out demo/tests/fixtures/live_parity.pcap
venv/bin/python demo/tests/test_pcap_parity.py                                  # section 2
# rehearsal: 10 min, 10-15 sites that are training classes (artifacts/label_map.json)
venv/bin/python -m demo.capture record --iface en0 --duration 600 --out demo/data/rehearsal.pcap
venv/bin/python -m demo.eval_pcap demo/data/rehearsal.pcap                      # sections 1, 3
venv/bin/python scripts/diagnose_live_pcap.py demo/data/rehearsal.pcap          # sections 1, 4, 5
```

| short name | file (git-ignored) | written by |
|---|---|---|
| **R** | `results/demo_ipt_rounding.json` | `demo/eval_pcap.py` |
| **D** | `results/demo_live_diagnosis.json` | `scripts/diagnose_live_pcap.py` (inference only, `floor` mode; needs `results/processed/train_data.npz` and at least one comparable flow) |

*Comparable flow* = its SNI maps to a training class (`demo/sni_map.py`). Cells give correct flows and the share of n.

Model TBD (D `model`), τ = TBD (D `tau`), code state: commit TBD (`git rev-parse --short HEAD`).

## 1. Rehearsal setup

| item | value | source |
|---|---|---|
| date, time, duration | TBD | pcap timestamps |
| interface, filter, snaplen | TBD | `demo/config.yaml` → `capture` |
| QUIC disabled (browser, how) | TBD | noted by hand |
| sites browsed | TBD | noted by hand |
| TCP packets | TBD | R `capture_counts.tcp_packets` |
| TCP 5-tuples | TBD | printed by `demo.capture record` |
| ClientHello / with SNI | TBD / TBD | R `capture_counts.client_hello`, `.sni_found` |
| ClientHello with the ECH extension | TBD | R `capture_counts.ech` |
| flows classified (final prediction) | TBD, of which TBD with < 30 payload packets | R `modes.floor.flows_classified`, `.flows_short_lt_n` |
| flows with a reference label (comparable) | TBD; TBD without a matching class | R `modes.floor.comparable`, `.flows_without_matching_class` |

ECH: are the SNIs on these flows ordinary host names (GREASE ECH, reference label valid) or a provider's public name
(real ECH, reference label not valid)? TBD (D `ech_sni_counts`)

Most common reference labels among the comparable flows: TBD (D `per_reference_label`)

## 2. Live parity (own traffic)

`demo/tests/test_pcap_parity.py`: TBD / 3 pass, TBD skipped (a SKIP is not a pass; it means the fixture or tshark is
missing). Fixture: TBD tshark streams, TBD packets compared, TBD streams without a SYN, TBD SNIs checked, TBD frames
(printed by the test).

## 3. ipt_rounding decision

Rule, fixed **before** looking at the scores: TBD (ours: keep `floor` unless another mode is clearly better)

| mode | flows | comparable | top-1 | top-3 | CNN inputs differing from floor |
|---|---|---|---|---|---|
| floor | TBD | TBD | TBD | TBD | TBD |
| round | TBD | TBD | TBD | TBD | TBD |
| floor_timestamps | TBD | TBD | TBD | TBD | TBD |

Source: R `modes.<mode>`: `flows_classified`, `comparable`, `top1_correct`, `top3_correct`,
`cnn_inputs_differ_from_floor`. Decision (`demo/config.yaml` → `flows.ipt_rounding`): TBD

## 4. Live accuracy (floor, comparable flows)

| subset | n | top-1 | top-3 | source in D |
|---|---|---|---|---|
| all comparable | TBD | TBD (TBD %) | TBD (TBD %) | `accuracy.all_comparable` |
| without ECH | TBD | TBD (TBD %) | TBD (TBD %) | `accuracy.non_ech` |
| ECH only | TBD | TBD (TBD %) | TBD (TBD %) | `accuracy.ech_only` |
| 30 payload packets | TBD | TBD (TBD %) | TBD (TBD %) | `accuracy.ppi_len_30` |
| fewer than 30 | TBD | TBD (TBD %) | TBD (TBD %) | `accuracy.ppi_len_lt_30` |
| top-1 probability ≥ τ | TBD | TBD (TBD %) | TBD (TBD %) | `tau_split_and_grammarly.top1_prob_ge_tau` |
| top-1 probability < τ | TBD | TBD (TBD %) | TBD (TBD %) | `tau_split_and_grammarly.top1_prob_lt_tau` |

- Category level (top-1 service mapped to its category): TBD / TBD correct (D `category_level`)
- Share of all classified flows below τ: TBD (R `modes.floor.share_uncertain`)
- Does the τ split separate right from wrong predictions? TBD
- Most frequent wrong top-1 class: TBD, for TBD of TBD flows with another reference, median top-1 probability TBD
  (D `tau_split_and_grammarly.most_frequent_wrong_top1`)
- Most frequent wrong pairs (reference → predicted): TBD (D `ref_to_pred_pairs`)
- Offline test accuracy of the same model, for contrast: `results/predictions/cnn_seed1_metrics.json` →
  `test_accuracy`

## 5. Diagnosis

The counterfactuals are **diagnostics, not evaluations**: live inputs are altered toward the training data and the same
flows are re-scored.

| check | result | source in D |
|---|---|---|
| ClientHello size: live first client packets equal to the train median; > 1,000 B | TBD / TBD of TBD flows | `first_client_size_live` |
| Counterfactual: first client size → train median | top-1 TBD, top-3 TBD (baseline TBD / TBD) | `counterfactual_first_client_size` |
| MSS announced by clients (SYN) / servers (SYN-ACK) | TBD / TBD | `syn_mss` |
| Full-size packets: share of live PPI packets ≥ 1,380 B; most common per-flow maximum | TBD; TBD | `live_sizes` |
| Train full-size packets: share at 1460 / 1448 / 1380 | TBD | `counterfactual_fullsize_remap.train_full_size_concentration` |
| Counterfactual: live full-size values → 1448; → 1460 | top-1 TBD, top-3 TBD; top-1 TBD, top-3 TBD | `counterfactual_fullsize_remap.to_1448`, `.to_1460` |
| PPI length, client share of packets, live vs train | TBD | `distributions` |
| PPI definition differences: retransmissions, 1-byte payloads, sizes > 1,448 B | TBD | `ppi_anomalies_comparable` |

The full-size counterfactual remaps the sizes in `LIVE_FULL_SIZES` in `scripts/diagnose_live_pcap.py`, which were
chosen for our network. Compare them with your `live_sizes.per_flow_max_counts` and adapt the constant if they differ.

## 6. Conclusion

- Which shifts are present, and how much does each counterfactual explain? TBD
- What this pcap cannot separate (service changes since 2021, network, client mix, flow lengths): TBD
- Sites chosen for the presentation, and why (say so openly): TBD
