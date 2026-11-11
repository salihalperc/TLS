"""demo/tests/test_pcap_parity.py: live parity (docs/demo_design.md section 5, test 2).
The demo's capture path (demo/pcapio.py -> demo/capture.py Extractor -> demo/flows.py FlowTable) must build the same
PPI as tshark reports for the same packets:
  sizes      = tshark tcp.len of the first 30 packets with tcp.len > 0 (zero-payload packets skipped)
  directions = +1 if sent by the client (the SYN sender; without a SYN in the capture: the higher port), else -1
  IPT (ms)   = gaps between those packets' frame.time_epoch, quantised by each ipt_rounding mode
               (floor / round / floor_timestamps; the mode itself stays provisional, see config.yaml)
  SNI        = tshark tls.handshake.extensions_server_name (reference only)
tshark streams are matched to our flows by 5-tuple + first payload timestamp. If our flow ended earlier (FIN from both
sides or RST, as the design's flow-end rule says) it must equal a prefix of tshark's list; such flows are counted.

Inputs:
  1. synthetic pcap (demo/tests/_pcapgen.py: split ClientHello, IPv6, VLAN, RST, retransmission, sub-ms gaps)
  2. demo/tests/fixtures/live_parity.pcap, our own traffic recorded with
     `venv/bin/python -m demo.capture record --iface en0 --duration 60 --out demo/tests/fixtures/live_parity.pcap`
     (headers + ClientHello only; this test also checks that). SKIPPED, not passed, while the file is missing.
tshark: config capture.tshark, $TSHARK, PATH or /Applications/Wireshark.app/Contents/MacOS/tshark; SKIP if absent.
Run: venv/bin/python demo/tests/test_pcap_parity.py
"""
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pcapgen as G  # noqa: E402
from _runner import ROOT, run  # noqa: E402
from demo.capture import Extractor, find_tool, load_capture_config, packets_from_pcap  # noqa: E402
from demo.flows import IPT_ROUNDING, FlowTable  # noqa: E402
from demo.pcapio import read_frames  # noqa: E402

CFG = os.path.join(ROOT, "demo", "config.yaml")
FIXTURE = os.path.join(ROOT, "demo", "tests", "fixtures", "live_parity.pcap")
N = 30
FIELDS = ["tcp.stream", "frame.time_epoch", "ip.src", "ipv6.src", "tcp.srcport", "ip.dst", "ipv6.dst", "tcp.dstport",
          "tcp.len", "tcp.flags.syn", "tcp.flags.ack", "tls.handshake.extensions_server_name"]


def _tshark():
    t = find_tool("tshark", load_capture_config().get("tshark"))
    if not t:
        raise unittest.SkipTest("tshark not found (install Wireshark; it ships tshark)")
    return t


def tshark_streams(path):
    """Reference PPI per tshark tcp.stream, computed from tshark fields only."""
    cmd = [_tshark(), "-r", path, "-n", "-T", "fields", "-E", "separator=/t", "-E", "occurrence=f"]
    for f in FIELDS:
        cmd += ["-e", f]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    streams = {}
    for line in out.splitlines():
        c = dict(zip(FIELDS, line.split("\t")))
        if not c.get("tcp.stream"):
            continue
        s = streams.setdefault(int(c["tcp.stream"]), {"pk": [], "syn_from": None, "sni": None, "eps": None})
        src = (c["ip.src"] or c["ipv6.src"], int(c["tcp.srcport"]))
        dst = (c["ip.dst"] or c["ipv6.dst"], int(c["tcp.dstport"]))
        s["eps"] = s["eps"] or (src, dst)
        ts_us = int(Decimal(c["frame.time_epoch"]) * 1_000_000)
        syn, ack = c["tcp.flags.syn"] in ("1", "True"), c["tcp.flags.ack"] in ("1", "True")
        if syn and not ack and s["syn_from"] is None:
            s["syn_from"] = src
        if c.get("tls.handshake.extensions_server_name") and s["sni"] is None:
            s["sni"] = c["tls.handshake.extensions_server_name"].lower().rstrip(".")
        if int(c["tcp.len"] or 0) > 0:
            s["pk"].append((ts_us, src, int(c["tcp.len"])))
    for s in streams.values():
        a, b = s["eps"]
        s["client"] = s["syn_from"] or (a if a[1] > b[1] else b)
        s["key"] = tuple(sorted([a, b]))
    return streams


def demo_flows(path, mode):
    t = FlowTable.from_config(CFG, ipt_rounding=mode, quiet_trigger_s=None)
    out = []
    for p in packets_from_pcap(path):
        out += [e.flow for e in t.add_packet(p) if e.kind == "ended"]
    out += [e.flow for e in t.flush() if e.kind == "ended"]
    return out


def compare(path, min_streams=1):
    streams = {k: s for k, s in tshark_streams(path).items() if s["pk"]}
    assert len(streams) >= min_streams, f"only {len(streams)} TCP streams with payload in {path}"
    report = {"streams": len(streams), "packets_compared": 0, "ended_early_fin_rst": 0, "no_syn_in_capture": 0,
              "sni_checked": 0, "post_end_fragments": 0}
    for mode in IPT_ROUNDING:
        flows = demo_flows(path, mode)
        ours = {(tuple(sorted([f.meta.client, f.meta.server])), f.first_payload_us): f for f in flows if f.record.ppi_len}
        matched = set()
        for sid, s in streams.items():
            ref = s["pk"][:N]
            f = ours.get((s["key"], ref[0][0]))
            assert f is not None, f"{mode}: tshark stream {sid} {s['key']} has no demo flow starting at {ref[0][0]}"
            matched.add(id(f))
            r, L = f.record, f.record.ppi_len
            sizes = [n for _, _, n in ref]
            dirs = [1 if src == s["client"] else -1 for _, src, _ in ref]
            ipt = [0.0] + [float(IPT_ROUNDING[mode](a[0], b[0])) for a, b in zip(ref, ref[1:])]
            where = f"stream {sid} ({mode})"
            assert f.meta.client == s["client"], f"{where}: client {f.meta.client} vs tshark {s['client']}"
            assert r.sizes == sizes[:L], f"{where}: sizes\n ours   {r.sizes}\n tshark {sizes[:L]}"
            assert r.directions == dirs[:L], f"{where}: directions\n ours   {r.directions}\n tshark {dirs[:L]}"
            assert r.ipt_ms == ipt[:L], f"{where}: ipt_ms\n ours   {r.ipt_ms}\n tshark {ipt[:L]}"
            if L < len(ref):
                assert f.meta.end_reason in ("fin", "rst"), f"{where}: {L} < {len(ref)} packets, end {f.meta.end_reason}"
            if mode == "floor":
                report["packets_compared"] += L
                report["ended_early_fin_rst"] += int(L < len(ref))
                report["no_syn_in_capture"] += int(s["syn_from"] is None)
                if s["sni"] or f.meta.reference_sni:
                    assert f.meta.reference_sni == s["sni"], f"{where}: SNI {f.meta.reference_sni!r} vs {s['sni']!r}"
                    report["sni_checked"] += 1
        # demo flows tshark does not start: only packets after our flow ended (FIN/RST) on the same 5-tuple
        ended = {}
        for f in flows:
            ended.setdefault(tuple(sorted([f.meta.client, f.meta.server])), []).append(f)
        for f in flows:
            if f.record.ppi_len and id(f) not in matched:
                key = tuple(sorted([f.meta.client, f.meta.server]))
                prev = [g for g in ended[key] if g is not f and g.meta.last_seen <= f.meta.first_seen]
                assert prev and prev[-1].meta.end_reason in ("fin", "rst"), f"{mode}: unmatched demo flow {key}"
                report["post_end_fragments"] += int(mode == "floor")
    return report


def test_synthetic_pcap_matches_tshark():
    _tshark()
    d = tempfile.mkdtemp(prefix="tls_demo_parity_")
    raw, trimmed = os.path.join(d, "raw.pcap"), os.path.join(d, "trimmed.pcap")
    G.write_pcap(raw, G.scenario()[0])
    from demo.capture import trim_frames
    with open(raw, "rb") as f, open(trimmed, "wb") as out:
        trim_frames(read_frames(f), out, snaplen=2048)
    for path in (raw, trimmed):
        rep = compare(path, min_streams=4)
        print(f"    {os.path.basename(path)}: {rep}")
        assert rep["sni_checked"] == 3 and rep["no_syn_in_capture"] == 1 and rep["ended_early_fin_rst"] == 1


def test_own_traffic_fixture_matches_tshark():
    if not os.path.exists(FIXTURE):
        raise unittest.SkipTest(f"{os.path.relpath(FIXTURE, ROOT)} missing; record it with: venv/bin/python -m "
                                "demo.capture record --iface en0 --duration 60 --out demo/tests/fixtures/live_parity.pcap")
    rep = compare(FIXTURE, min_streams=10)
    print(f"    {os.path.relpath(FIXTURE, ROOT)}: {rep}")


def test_fixture_holds_headers_and_client_hello_only():
    if not os.path.exists(FIXTURE):
        raise unittest.SkipTest("fixture missing (see test_own_traffic_fixture_matches_tshark)")
    ex = Extractor()
    n = 0
    with open(FIXTURE, "rb") as f:
        for fr in read_frames(f):
            r = ex.feed(fr)
            assert r is not None, "fixture holds a frame that is not a decodable TCP packet"
            assert len(fr.data) <= r[1], f"frame at {fr.ts_us} keeps {len(fr.data) - r[1]} payload bytes beyond the rule"
            n += 1
    print(f"    {n} frames, all trimmed to headers + ClientHello; {dict(ex.counts)}")


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
