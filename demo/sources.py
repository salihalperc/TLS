"""
demo/sources.py
Input sources for the demo pipeline: DatasetSource (M1/M2), LiveSource (M3), PcapSource (M4).

LiveSource runs `python -m demo.capture live` as a child process (normal user; only dumpcap is privileged, see
demo/capture.py) and reads its JSON lines (metadata-only Packets) on a thread. stream() never blocks: it yields
pipeline.IDLE when no packet is waiting, and ends when the capture process exits (error kept in .error).
Reference label = demo/sni_map.py lookup of FlowMeta.reference_sni (never a model input).

PcapSource replays a recorded pcap through the same parsing path as LiveSource (demo.pcapio.read_frames -> capture
Extractor -> Packet; LiveSource gets the same Packets as JSON lines from `demo.capture live`, an exact round trip,
demo/tests/test_capture.py). Packets keep their recorded timestamps; the server's replay clock sets the speed
(1x, 2x, ... or "max"), so the speed changes only when packets are processed, never which flows or inputs result.

DatasetSource streams CESNET-TLS22 test flows (W-2021-41) as packets, so DATASET mode runs through the same
FlowTable -> features -> inference path as live traffic. Two kinds:
- "fixture":     results/fixtures/parity_500.npz, the raw datazoo PPI + flow stats of 500 matched test flows
                 (scripts/check_preprocessing_parity.py). Used by the tests; record() gives exact dataset stats.
- "stored_test": all 200,000 stored test flows (results/processed/test_data.npz), PPI recovered by inverting the
                 tensor: ipt = rint(expm1(x)), direction as stored, size = rint(x * 1500). Exact, because every stored
                 ipt equals float32(log1p(integer)) (results/demo_ppi_facts.json); checked again in
                 demo/tests/test_sources.py. Streamed in a seeded random order. No flow statistics (the RF is not used live).
True labels: results/processed/test_data.npz y, named with artifacts/label_map.json.

Synthetic packets per flow: TCP handshake, the PPI payload packets (first client payload packet flagged as the
ClientHello), optional pure ACKs half-way through gaps, FIN/FIN. Addresses are synthetic (10.0.0.0/8 clients,
192.0.2.0/24 servers) and encode the stream position, so the true label can be looked up from FlowMeta.client;
they never reach the model (rule F0).
"""
from __future__ import annotations

import collections
import heapq
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
from typing import Iterator, List, Optional, Tuple

import numpy as np
import yaml

from demo.flows import FlowMeta, FlowRecord, Packet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")
CLIENT_PORT_BASE = 40000


def load_label_map() -> dict:
    with open(os.path.join(ROOT, "artifacts", "label_map.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _label_names() -> List[str]:
    lm = load_label_map()
    return [lm[str(i)]["service_name"] for i in range(len(lm))]


class DatasetSource:
    mode = "dataset"

    def __init__(self, kind: str = "fixture", limit: Optional[int] = None, seed: int = 0,
                 fixture: Optional[str] = None, labels_from: Optional[str] = None):
        with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["dataset"]
        labels_path = os.path.join(ROOT, labels_from or cfg["labels_from"])
        self.kind = kind
        self.stats = None
        if kind == "fixture":
            fx = np.load(os.path.join(ROOT, fixture or cfg["fixture"]))
            self.stored_test_index = fx["stored_test_index"]
            self.raw_ppi = fx["raw_ppi"]                 # (N, 3, 30): ipt ms, direction, size; zero-padded
            cols = [str(c) for c in fx["raw_flow_stat_cols"]]
            self.stats = {c: fx["raw_flow_stats"][:, i] for i, c in enumerate(cols)}
            y_all = np.load(labels_path)["y"]
        elif kind == "stored_test":
            d = np.load(labels_path)
            Xp, y_all = d["X_ppi"], d["y"]
            rows = np.random.default_rng(seed).permutation(len(y_all))
            if limit is not None:
                rows = rows[:limit]
            Xp = Xp[rows].astype(np.float64)
            self.raw_ppi = np.stack([np.rint(np.expm1(Xp[:, 0])), Xp[:, 1], np.rint(Xp[:, 2] * 1500)], axis=1)
            self.stored_test_index = rows
        else:
            raise ValueError(f"unknown DatasetSource kind {kind!r}")
        self.y = y_all[self.stored_test_index].astype(int)
        names = _label_names()
        self.label_names = [names[i] for i in self.y]
        self.n = len(self.y) if limit is None else min(limit, len(self.y))
        if self.n >= 1 << 24:
            raise ValueError("too many flows for the synthetic address scheme")

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------ dataset values
    def ppi_length(self, i: int) -> int:
        return int((self.raw_ppi[i, 1] != 0).sum())

    def record(self, i: int) -> FlowRecord:
        """FlowRecord straight from the dataset arrays (fixture only: needs the flow statistics)."""
        if self.stats is None:
            raise ValueError("record() needs flow statistics; only the 'fixture' kind has them")
        L = self.ppi_length(i)
        p, s = self.raw_ppi[i], self.stats
        return FlowRecord(
            ipt_ms=[float(v) for v in p[0, :L]], directions=[int(v) for v in p[1, :L]],
            sizes=[int(v) for v in p[2, :L]],
            bytes=int(s["BYTES"][i]), bytes_rev=int(s["BYTES_REV"][i]),
            packets=int(s["PACKETS"][i]), packets_rev=int(s["PACKETS_REV"][i]),
            duration_s=float(s["DURATION"][i]),
            ppi_duration_s=float(s["PPI_DURATION"][i]), ppi_roundtrips=int(s["PPI_ROUNDTRIPS"][i]),
        )

    def records(self) -> Iterator[Tuple[FlowMeta, FlowRecord]]:
        for i in range(self.n):
            meta = FlowMeta(flow_id=f"d-{int(self.stored_test_index[i]):06d}", client=("dataset", 0),
                            server=("dataset", 0), first_seen=0.0, last_seen=0.0,
                            true_label=self.label_names[i], has_client_hello=True)
            yield meta, self.record(i)

    # ------------------------------------------------------------------ synthetic addresses
    def endpoints(self, i: int) -> Tuple[Tuple[str, int], Tuple[str, int]]:
        client = (f"10.{(i >> 16) & 255}.{(i >> 8) & 255}.{i & 255}", CLIENT_PORT_BASE + i % 20000)
        server = (f"192.0.2.{i % 250 + 1}", 443)
        return client, server

    def index_of_client(self, client: Tuple[str, int]) -> int:
        _, b, c, d = (int(x) for x in client[0].split("."))
        return (b << 16) | (c << 8) | d

    def label_for(self, meta: FlowMeta) -> Optional[str]:
        """True dataset label of a flow assembled from this source's packets (DATASET mode reference)."""
        try:
            i = self.index_of_client(meta.client)
        except ValueError:
            return None
        return self.label_names[i] if 0 <= i < self.n else None

    # ------------------------------------------------------------------ packets
    def flow_packets(self, i: int, t0: float, ack_in_gaps: bool = True) -> List[Packet]:
        """Packets of flow i, first payload packet at t0. Payload packets sit on whole-ms offsets from t0."""
        (cip, cport), (sip, sport) = self.endpoints(i)
        c2s = dict(src=cip, sport=cport, dst=sip, dport=sport)
        s2c = dict(src=sip, sport=sport, dst=cip, dport=cport)
        pkts = [Packet(t0 - 0.002, **c2s, payload_len=0, ip_len=60, syn=True),          # handshake: zero payload,
                Packet(t0 - 0.001, **s2c, payload_len=0, ip_len=60, syn=True, ack=True),  # skipped by the PPI
                Packet(t0 - 0.0005, **c2s, payload_len=0, ip_len=52, ack=True)]
        L = self.ppi_length(i)
        dirs = self.raw_ppi[i, 1, :L]
        first_c2s = int(np.argmax(dirs > 0)) if (dirs > 0).any() else -1
        t = t0
        for k in range(L):
            ipt_ms, d, size = self.raw_ppi[i, :, k]
            t = t + ipt_ms / 1000.0 if k else t0
            if ack_in_gaps and k and ipt_ms > 0:   # a pure ACK half-way through the gap, from the opposite side
                pkts.append(Packet(t - ipt_ms / 2000.0, **(s2c if d > 0 else c2s), payload_len=0, ip_len=52, ack=True))
            pkts.append(Packet(t, **(c2s if d > 0 else s2c), payload_len=int(size), ip_len=int(size) + 52, ack=True,
                               is_client_hello=(k == first_c2s)))
        pkts += [Packet(t + 0.001, **c2s, payload_len=0, ip_len=52, fin=True, ack=True),
                 Packet(t + 0.002, **s2c, payload_len=0, ip_len=52, fin=True, ack=True)]
        return pkts

    def packets(self, start: float = 1000.0, stagger_s: float = 0.05, ack_in_gaps: bool = True) -> Iterator[Packet]:
        """All flows, flow i starting at start + i * stagger_s, as one time-ordered stream (materialised).
        ack_in_gaps adds a pure ACK half-way through each gap (tests skipping; it also halves the longest
        silence, which matters for the idle timeout)."""
        pkts: List[Packet] = []
        for i in range(self.n):
            pkts += self.flow_packets(i, start + i * stagger_s, ack_in_gaps)
        pkts.sort(key=lambda p: p.ts)
        return iter(pkts)

    def stream(self, start: float = 1000.0, interval_s: float = 0.5, ack_in_gaps: bool = True) -> Iterator[Packet]:
        """Lazy version of packets(): same order, but a flow's packets are only built shortly before it starts."""
        heap: list = []
        seq = itertools.count()
        nxt = 0
        while nxt < self.n or heap:
            # admit every flow whose first packet (t0 - 0.002) is not later than the earliest queued packet
            while nxt < self.n and (not heap or start + nxt * interval_s - 0.002 <= heap[0][0]):
                for p in self.flow_packets(nxt, start + nxt * interval_s, ack_in_gaps):
                    heapq.heappush(heap, (p.ts, next(seq), p))
                nxt += 1
            yield heapq.heappop(heap)[2]


class LiveSource:
    mode = "live"

    def __init__(self, iface: str, sudo: bool = False, cmd: Optional[List[str]] = None, max_queue: int = 200_000):
        from demo.sni_map import SniMap
        self.iface = iface
        self.sudo = sudo
        self.cmd = cmd or ([sys.executable, "-m", "demo.capture", "live", "--iface", iface] + (["--sudo"] if sudo else []))
        self.sni_map = SniMap()
        self.q: "queue.Queue" = queue.Queue(maxsize=max_queue)
        self.proc: Optional[subprocess.Popen] = None
        self.error: Optional[str] = None
        self.dropped = 0
        self.received = 0
        self._stderr_tail = collections.deque(maxlen=20)
        self._done = threading.Event()
        self.threads: List[threading.Thread] = []

    def start(self) -> "LiveSource":
        from demo.capture import packet_from_json
        self.proc = subprocess.Popen(self.cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     bufsize=1)

        def read_out():
            for line in self.proc.stdout:
                try:
                    self.q.put_nowait(packet_from_json(line))
                    self.received += 1
                except queue.Full:
                    self.dropped += 1
            rc = self.proc.wait()
            if rc != 0:
                tail = " | ".join(self._stderr_tail)
                self.error = f"capture process exited with code {rc}: {tail}"
            self._done.set()

        def read_err():
            for line in self.proc.stderr:
                line = line.rstrip()
                self._stderr_tail.append(line)
                print(line, file=sys.stderr, flush=True)    # capture status / permission fixes reach the terminal

        self.threads = [threading.Thread(target=read_out, daemon=True, name="capture-out"),
                        threading.Thread(target=read_err, daemon=True, name="capture-err")]
        for t in self.threads:
            t.start()
        return self

    def stream(self) -> Iterator:
        from demo.pipeline import IDLE
        while True:
            try:
                yield self.q.get_nowait()
            except queue.Empty:
                if self._done.is_set() and self.q.empty():
                    return
                yield IDLE

    def stop(self, timeout: float = 5.0) -> None:
        """SIGTERM to the capture child (it stops its dumpcap in a finally block, demo/capture.py cmd_live), reap it
        (no zombie), then join the reader threads (they end at EOF on the child's pipes)."""
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for t in self.threads:
            t.join(timeout=timeout)

    def label_for(self, meta: FlowMeta) -> Optional[str]:
        return self.sni_map.label(meta.reference_sni)


class PcapSource:
    mode = "pcap"

    def __init__(self, path: str):
        from demo.capture import Extractor, load_capture_config, packets_from_pcap
        from demo.sni_map import SniMap
        self.path = path
        cap = load_capture_config()
        self.extractor = Extractor(cap["max_client_hello_bytes"], cap["max_client_hello_segments"])
        self.packets: List[Packet] = packets_from_pcap(path, self.extractor)
        if not self.packets:
            raise ValueError(f"no TCP packets in {path}")
        self.sni_map = SniMap()
        self.pos = 0                 # packets handed to the pipeline so far
        self.error: Optional[str] = None

    @staticmethod
    def availability(path: Optional[str]) -> Tuple[bool, Optional[str]]:
        if not path:
            return False, "no pcap file configured (demo/config.yaml pcap.file)"
        if not os.path.isfile(path):
            return False, f"pcap missing: {os.path.relpath(path, ROOT)} (record one with demo.capture record)"
        return True, None

    @property
    def first_ts(self) -> float:
        return self.packets[0].ts

    @property
    def last_ts(self) -> float:
        return self.packets[-1].ts

    @property
    def received(self) -> int:
        return self.pos

    def horizon(self, n: int) -> float:
        """Timestamp of the packet n positions ahead of the replay cursor ("max" speed: process n packets a tick)."""
        return self.packets[min(self.pos + n, len(self.packets)) - 1].ts

    def stream(self) -> Iterator[Packet]:
        for p in self.packets:
            self.pos += 1
            yield p

    def label_for(self, meta: FlowMeta) -> Optional[str]:
        return self.sni_map.label(meta.reference_sni)
