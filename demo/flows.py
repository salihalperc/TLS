"""
demo/flows.py
Flow assembly for the live demo (docs/demo_design.md, sections 4-5).

Packet     -> one captured packet, metadata only (no payload bytes are kept here).
FlowRecord -> the ONLY object the feature builder sees (rule F0): PPI lists and flow counters,
              no IP, no port, no SNI, no label.
FlowMeta   -> everything else about a flow (addresses, reference SNI, reference / true label, state).
              Never passed to demo/features.py.
FlowTable  -> bidirectional 5-tuple merge, client side, zero-payload skipping, timeouts, inclusion rule,
              memory limit, quiet trigger. Emits FlowEvent(kind, flow):
                "provisional": < n_packets payload packets and quiet for quiet_trigger_s; flow stays open and is
                               re-predicted after the next quiet period if more payload packets arrived
                "ready":       FINAL prediction: at n_packets payload packets, or at flow end (FIN/RST/timeout) if shorter
                "ended":       flow removed from the table
              FlowTable.expire(now) must be called regularly (the pipeline ticks it), not only on packets.

PPI definition follows artifacts/ppi_config.json: first n_packets packets of the bidirectional flow that carry
TCP payload, in arrival order; ipt = whole ms since the previous kept packet (first = 0; quantisation set by
ipt_rounding, see FlowTable); direction +1 client->server,
-1 server->client; size = TCP payload length in bytes. The log1p / scaling transforms are NOT applied here;
they live in src/preprocess.py and are called via demo/features.py (rule F1).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml

Endpoint = Tuple[str, int]


@dataclass(frozen=True)
class Packet:
    ts: float                 # seconds
    src: str
    sport: int
    dst: str
    dport: int
    payload_len: int          # TCP payload length (tshark tcp.len)
    ip_len: int = 0           # IP total length; used only for BYTES / BYTES_REV (definition not yet verified)
    syn: bool = False
    ack: bool = False
    fin: bool = False
    rst: bool = False
    is_client_hello: bool = False         # set by demo/capture.py on the first segment of a TLS ClientHello
    client_hello_sni: Optional[str] = None  # reference only; copied to FlowMeta, never to FlowRecord. Set on the
                                            # segment that completes the ClientHello (later one if it is split)


@dataclass
class FlowRecord:
    """Model input container. Allowed fields are fixed and checked by demo/tests/test_leakage.py."""
    ipt_ms: List[float] = field(default_factory=list)
    directions: List[int] = field(default_factory=list)
    sizes: List[int] = field(default_factory=list)
    bytes: int = 0
    bytes_rev: int = 0
    packets: int = 0
    packets_rev: int = 0
    duration_s: float = 0.0
    # Dataset replay can supply the dataset's own values; for live flows they are derived from the PPI.
    ppi_duration_s: Optional[float] = None
    ppi_roundtrips: Optional[int] = None

    @property
    def ppi_len(self) -> int:
        return len(self.sizes)

    def ppi(self) -> List[List[float]]:
        """Raw PPI as [ipt_ms, directions, sizes], the format build_cnn_tensor expects (datazoo layout)."""
        return [list(self.ipt_ms), list(self.directions), list(self.sizes)]

    def get_ppi_duration_s(self) -> float:
        # sum of in-PPI gaps; equals PPI_DURATION on all 500 parity-fixture flows
        return self.ppi_duration_s if self.ppi_duration_s is not None else sum(self.ipt_ms) / 1000.0

    def get_ppi_roundtrips(self) -> int:
        # number of client->server packets directly followed by a server->client packet; this rule equals
        # PPI_ROUNDTRIPS on the 500 parity-fixture flows (demo/tests/test_dataset_parity.py), not checked beyond that
        if self.ppi_roundtrips is not None:
            return self.ppi_roundtrips
        d = self.directions
        return sum(1 for a, b in zip(d, d[1:]) if a == 1 and b == -1)


@dataclass
class FlowMeta:
    flow_id: str
    client: Endpoint
    server: Endpoint
    first_seen: float
    last_seen: float
    reference_sni: Optional[str] = None     # from ClientHello, reference label only
    reference_label: Optional[str] = None   # SNI -> training class (M3, demo/sni_map.py)
    true_label: Optional[str] = None        # DATASET mode: the dataset's own label
    has_client_hello: bool = False
    state: str = "collecting"               # collecting -> [provisional ->] classified -> ended
    end_reason: Optional[str] = None


@dataclass
class Flow:
    meta: FlowMeta
    record: FlowRecord
    n_packets_total: int = 0
    fin_client: bool = False
    fin_server: bool = False
    ready_emitted: bool = False              # final prediction emitted
    provisional_at_len: Optional[int] = None  # ppi_len at the last provisional prediction
    _last_payload_ts: Optional[int] = None   # microseconds
    first_payload_us: Optional[int] = None   # timestamp of the first PPI packet (used to match tshark streams)

    @property
    def is_bidirectional(self) -> bool:
        return self.record.packets > 0 and self.record.packets_rev > 0

    def passes_inclusion(self, min_packets: int) -> bool:
        """Dataset inclusion rule: TLS ClientHello seen, bidirectional, at least min_packets packets."""
        return self.meta.has_client_hello and self.is_bidirectional and self.n_packets_total >= min_packets


@dataclass(frozen=True)
class FlowEvent:
    kind: str   # "provisional", "ready" (final) or "ended"
    flow: Flow


# Stored CESNET IPTs are whole ms (results/demo_ppi_facts.json: 100 % of values equal float32(log1p(integer))).
# Which quantisation the exporter used is NOT known; integer data cannot distinguish these:
IPT_ROUNDING = {
    "floor": lambda a_us, b_us: (b_us - a_us) // 1000,                        # truncate the gap
    "round": lambda a_us, b_us: (b_us - a_us + 500) // 1000,                  # round the gap half-up
    "floor_timestamps": lambda a_us, b_us: b_us // 1000 - a_us // 1000,       # gap of ms-truncated timestamps
}


def flow_key(p: Packet) -> Tuple[str, Endpoint, Endpoint]:
    a, b = (p.src, p.sport), (p.dst, p.dport)
    return ("tcp",) + tuple(sorted([a, b]))


class FlowTable:
    def __init__(self, n_packets: int = 30, idle_timeout_s: float = 30.0, active_timeout_s: float = 300.0,
                 max_flows: int = 2000, min_packets: int = 3, ipt_rounding: str = "floor",
                 quiet_trigger_s: Optional[float] = 5.0):
        if ipt_rounding not in IPT_ROUNDING:
            raise ValueError(f"ipt_rounding must be one of {sorted(IPT_ROUNDING)}")
        self.ipt_rounding = ipt_rounding
        self.quiet_trigger_s = quiet_trigger_s   # None disables provisional predictions
        self.n_packets = n_packets
        self.idle_timeout_s = idle_timeout_s
        self.active_timeout_s = active_timeout_s
        self.max_flows = max_flows
        self.min_packets = min_packets
        self.flows: dict = {}
        self._ids = itertools.count(1)

    @classmethod
    def from_config(cls, path: str, **overrides) -> "FlowTable":
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["flows"]
        cfg.update(overrides)
        return cls(**cfg)

    # ------------------------------------------------------------------ packets
    def add_packet(self, p: Packet) -> List[FlowEvent]:
        events = self.expire(p.ts)
        key = flow_key(p)
        flow = self.flows.get(key)
        if flow is None:
            if len(self.flows) >= self.max_flows:
                events += self._evict_oldest_idle()
            flow = self._new_flow(p)
            self.flows[key] = flow

        m, r = flow.meta, flow.record
        from_client = (p.src, p.sport) == m.client
        flow.n_packets_total += 1
        m.last_seen = p.ts
        r.duration_s = m.last_seen - m.first_seen
        if from_client:
            r.packets += 1
            r.bytes += p.ip_len
        else:
            r.packets_rev += 1
            r.bytes_rev += p.ip_len

        if from_client and p.is_client_hello and not m.has_client_hello:
            m.has_client_hello = True
        if from_client and p.client_hello_sni and m.has_client_hello and m.reference_sni is None:
            m.reference_sni = p.client_hello_sni      # same packet, or a later segment of a split ClientHello

        if p.payload_len > 0 and r.ppi_len < self.n_packets:   # zero-payload packets (pure ACKs) are skipped
            t_us = int(round(p.ts * 1e6))   # pcap timestamps have us resolution; integers avoid float drift
            ipt = 0.0 if flow._last_payload_ts is None else float(IPT_ROUNDING[self.ipt_rounding](flow._last_payload_ts, t_us))
            r.ipt_ms.append(ipt)
            r.directions.append(1 if from_client else -1)
            r.sizes.append(int(p.payload_len))
            flow._last_payload_ts = t_us
            if flow.first_payload_us is None:
                flow.first_payload_us = t_us
            if r.ppi_len == self.n_packets and not flow.ready_emitted and flow.passes_inclusion(self.min_packets):
                flow.ready_emitted = True
                m.state = "classified"
                events.append(FlowEvent("ready", flow))

        if p.fin:
            if from_client:
                flow.fin_client = True
            else:
                flow.fin_server = True
        if p.rst:
            events += self._end(key, "rst")
        elif flow.fin_client and flow.fin_server:
            events += self._end(key, "fin")
        elif r.duration_s >= self.active_timeout_s:
            events += self._end(key, "active_timeout")
        return events

    def expire(self, now: float) -> List[FlowEvent]:
        events = []
        for key, f in list(self.flows.items()):
            if now - f.meta.last_seen > self.idle_timeout_s:
                events += self._end(key, "idle_timeout")
            elif now - f.meta.first_seen >= self.active_timeout_s:
                events += self._end(key, "active_timeout")
            elif (self.quiet_trigger_s is not None and not f.ready_emitted
                  and now - f.meta.last_seen >= self.quiet_trigger_s
                  and 0 < f.record.ppi_len < self.n_packets and f.provisional_at_len != f.record.ppi_len
                  and f.passes_inclusion(self.min_packets)):
                f.provisional_at_len = f.record.ppi_len
                f.meta.state = "provisional"
                events.append(FlowEvent("provisional", f))
        return events

    def flush(self) -> List[FlowEvent]:
        """End every open flow (source finished)."""
        events = []
        for key in list(self.flows):
            events += self._end(key, "flush")
        return events

    # ------------------------------------------------------------------ internals
    def _new_flow(self, p: Packet) -> Flow:
        a, b = (p.src, p.sport), (p.dst, p.dport)
        if p.syn and not p.ack:
            client, server = a, b                 # SYN sender is the client
        elif p.sport != p.dport:
            client, server = (a, b) if p.sport > p.dport else (b, a)   # SYN missed: higher (ephemeral) port
        else:
            client, server = a, b
        meta = FlowMeta(flow_id=f"f-{next(self._ids):06d}", client=client, server=server,
                        first_seen=p.ts, last_seen=p.ts)
        return Flow(meta=meta, record=FlowRecord())

    def _end(self, key, reason: str) -> List[FlowEvent]:
        flow = self.flows.pop(key)
        flow.meta.end_reason = reason
        events = []
        included = flow.passes_inclusion(self.min_packets)
        if included and not flow.ready_emitted:   # short flow: classify at its end, zero-padded
            flow.ready_emitted = True
            flow.meta.state = "classified"
            events.append(FlowEvent("ready", flow))
        flow.meta.state = "ended"
        events.append(FlowEvent("ended", flow))
        return events

    def _evict_oldest_idle(self) -> List[FlowEvent]:
        key = min(self.flows, key=lambda k: self.flows[k].meta.last_seen)
        return self._end(key, "evicted")
