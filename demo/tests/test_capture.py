"""demo/tests/test_capture.py: capture path without a network (demo/pcapio.py, demo/capture.py, LiveSource):
header decoding, ClientHello reassembly, trimming (no payload except the ClientHello reaches the file), pcapng,
packets -> FlowTable PPI against hand-computed values, permission diagnosis, LiveSource -> Pipeline.
Synthetic frames only (demo/tests/_pcapgen.py). Run: venv/bin/python demo/tests/test_capture.py"""
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pcapgen as G  # noqa: E402
from _runner import ROOT, run  # noqa: E402
from demo.capture import (Extractor, decode, diagnose, dumpcap_cmd, load_capture_config, packet_from_json,  # noqa: E402
                          packet_to_json, packets_from_frames, packets_from_pcap, trim_frames)
from demo.flows import IPT_ROUNDING, FlowTable  # noqa: E402
from demo.pcapio import Frame, read_frames  # noqa: E402

CFG = os.path.join(ROOT, "demo", "config.yaml")
TMP = tempfile.mkdtemp(prefix="tls_demo_capture_")


def _frames():
    return [Frame(ts, 1, d, len(d)) for ts, d in G.scenario()[0]]


def _flows(packets, mode="floor"):
    t = FlowTable.from_config(CFG, ipt_rounding=mode, quiet_trigger_s=None)
    ended = []
    for p in packets:
        ended += [e.flow for e in t.add_packet(p) if e.kind == "ended"]
    ended += [e.flow for e in t.flush() if e.kind == "ended"]
    return ended


def test_decode_ipv4_ipv6_vlan_and_lengths():
    for kw in ({}, {"v6": True}, {"vlan": True}):
        src, dst = ("2001:db8::1", "2001:db8::2") if kw.get("v6") else ("10.0.0.1", "10.0.0.2")
        d = G.tcp_frame(src, 50000, dst, 443, 7, "PA", b"x" * 123, **kw)
        h = decode(Frame(0, 1, d, len(d)))
        assert (h.src, h.sport, h.dst, h.dport, h.payload_len, h.seq) == (src, 50000, dst, 443, 123, 7), kw
        assert d[h.payload_off:] == b"x" * 123
        cut = Frame(0, 1, d[:h.payload_off], len(d))          # truncated capture: length still from IP header
        assert decode(cut).payload_len == 123
        assert decode(Frame(0, 1, d[:20], len(d))) is None     # cut inside the headers


def test_extractor_reassembles_split_hello_and_trims():
    ex = Extractor()
    res = [(fr, ex.feed(fr)) for fr in _frames()]
    hello_pk = [(fr, p, k) for fr, (p, k) in res if p.is_client_hello]
    sni_pk = [p for _, (p, _) in res if p.client_hello_sni]
    assert len(hello_pk) == 3, len(hello_pk)                  # A (split), B, D
    assert sorted(p.client_hello_sni for p in sni_pk) == ["cdn.example.org", "github.com", "www.youtube.com"]
    a_first = next(p for _, p, _ in hello_pk if p.sport == 51000)
    assert a_first.client_hello_sni is None                   # SNI only after segment 2
    for fr, (p, keep) in res:
        kept = fr.data[:keep]
        assert G.CANARY not in kept, "non-ClientHello payload kept"
        if p.payload_len and not p.is_client_hello and not p.client_hello_sni:
            assert keep == len(fr.data) - p.payload_len           # headers only
    assert ex.counts["sni_found"] == 3 and not ex.pending, dict(ex.counts)


def test_trimmed_file_has_no_payload_and_parses_identically():
    raw, trimmed = os.path.join(TMP, "raw.pcap"), os.path.join(TMP, "trimmed.pcap")
    G.write_pcap(raw, G.scenario()[0])
    with open(raw, "rb") as f, open(trimmed, "wb") as out:
        n = trim_frames(read_frames(f), out, snaplen=2048)
    blob = open(trimmed, "rb").read()
    assert G.CANARY not in blob and b"www.youtube.com" in blob and n == len(G.scenario()[0])
    print(f"    raw {os.path.getsize(raw)} B -> trimmed {len(blob)} B, {n} frames")
    pa, pb = packets_from_pcap(raw), packets_from_pcap(trimmed)
    assert pa == pb                                            # same metadata and SNI from the trimmed file
    with open(trimmed, "rb") as f:                             # trimming is idempotent: the file is already minimal
        again = io.BytesIO()
        trim_frames(read_frames(f), again, snaplen=2048)
    assert again.getvalue() == blob


def test_pcapng_and_pcap_give_same_packets():
    a, b = os.path.join(TMP, "s.pcap"), os.path.join(TMP, "s.pcapng")
    G.write_pcap(a, G.scenario()[0])
    G.write_pcapng(b, G.scenario()[0], tsresol_ns=True)
    assert packets_from_pcap(a) == packets_from_pcap(b)


def test_ppi_from_capture_matches_hand_computed():
    frames, exp = G.scenario()
    flows = {}
    for mode in IPT_ROUNDING:
        for f in _flows(packets_from_frames(_frames()), mode):
            if f.record.ppi_len:
                flows.setdefault((f.meta.client, f.first_payload_us), {})[mode] = f
    # hand-computed expectation straight from the generator: payload frames per 5-tuple in time order
    by_flow = {}
    for ts, d in frames:
        h = decode(Frame(ts, 1, d, len(d)))
        if h.payload_len:
            key = tuple(sorted([(h.src, h.sport), (h.dst, h.dport)]))
            by_flow.setdefault(key, []).append((ts, (h.src, h.sport), h.payload_len))
    for name, e in exp.items():
        pk = next(v for k, v in by_flow.items() if e["client"] in k)
        if name == "B":
            pk = pk[:-1]                                       # last packet came after the RST: a separate flow
        pk = pk[:30]
        got = flows[(e["client"], pk[0][0])]
        for mode, f in got.items():
            r = f.record
            assert r.sizes == [s for _, _, s in pk], (name, mode)
            assert r.directions == [1 if src == e["client"] else -1 for _, src, _ in pk], name
            want = [0.0] + [float(IPT_ROUNDING[mode](a[0], b[0])) for a, b in zip(pk, pk[1:])]
            assert r.ipt_ms == want, (name, mode, r.ipt_ms[:5], want[:5])
            assert f.meta.reference_sni == e["sni"], (name, f.meta.reference_sni)
            assert f.meta.has_client_hello == (e["sni"] is not None)
    a = flows[(exp["A"]["client"], next(v for k, v in by_flow.items() if exp["A"]["client"] in k)[0][0])]
    differ = sum(x != y for x, y in zip(a["floor"].record.ipt_ms, a["round"].record.ipt_ms))
    print(f"    flow A: floor vs round differ in {differ} of 30 IPTs; floor vs floor_timestamps differ in "
          f"{sum(x != y for x, y in zip(a['floor'].record.ipt_ms, a['floor_timestamps'].record.ipt_ms))}")
    assert differ > 0


def test_json_lines_roundtrip_is_exact():
    for p in packets_from_frames(_frames()):
        q = packet_from_json(packet_to_json(p))
        assert q == p and int(round(q.ts * 1e6)) == int(round(p.ts * 1e6))


def test_dumpcap_command():
    cfg = load_capture_config()
    cmd = dumpcap_cmd("/x/dumpcap", "en0", cfg)
    assert cmd[:3] == ["/x/dumpcap", "-i", "en0"] and cmd[cmd.index("-f") + 1] == "tcp port 443"
    assert "-p" in cmd and cmd[cmd.index("-F") + 1] == "pcap" and "-P" not in cmd and cmd[-2:] == ["-w", "-"]  # no promisc, pcap
    assert dumpcap_cmd("/x/dumpcap", "en0", cfg, sudo=True)[:2] == ["sudo", "-n"]


def test_permission_diagnosis_prints_exact_fix():
    base = {"platform": "darwin", "dumpcap": "/x/dumpcap", "iface": "en0", "sudo": False, "open_ok": False,
            "open_err": "You don't have permission to capture on that device (/dev/bpf0: Permission denied)",
            "chmodbpf_installed": True, "group_exists": True, "user_in_group_db": True, "process_has_group": True,
            "bpf_group_rw": True}
    assert diagnose(dict(base, open_ok=True)) == []
    assert "brew install --cask wireshark" in " ".join(diagnose(dict(base, dumpcap=None)))
    cases = {"Install ChmodBPF.pkg": dict(chmodbpf_installed=False),
             "dseditgroup -o edit -a": dict(user_in_group_db=False),
             "log out and back in": dict(process_has_group=False),
             "chgrp access_bpf /dev/bpf*": dict(bpf_group_rw=False)}
    for needle, over in cases.items():
        msg = "\n".join(diagnose(dict(base, **over)))
        assert needle in msg and "--sudo-capture" in msg, (needle, msg)
    other = "\n".join(diagnose(dict(base, open_err="BIOCSETIF: en9: Device not configured")))
    assert "dumpcap -D" in other and "permission" in other


def test_live_source_feeds_pipeline():
    """LiveSource with a stand-in capture process (JSON lines of the synthetic scenario) -> Pipeline messages."""
    from demo.inference import CnnPredictor
    from demo.pipeline import Pipeline
    from demo.sources import LiveSource
    lines = os.path.join(TMP, "packets.jsonl")
    with open(lines, "w") as f:
        for p in packets_from_frames(_frames()):
            f.write(packet_to_json(p) + "\n")
    src = LiveSource("en0", cmd=[sys.executable, "-c", f"import sys; sys.stdout.write(open({lines!r}).read())"]).start()
    pl = Pipeline(src, CnnPredictor(), FlowTable.from_config(CFG), src.stream())
    msgs, now = [], G.T0 / 1e6
    import time
    deadline = time.monotonic() + 30
    while not pl.exhausted and time.monotonic() < deadline:   # the child needs wall time to deliver its lines
        now += 0.05
        msgs += pl.advance(now)
        time.sleep(0.005)
    assert pl.exhausted and src.error is None, src.error
    last = {m["flow_id"]: m for m in msgs}
    by_sni = {m["reference_sni"]: m for m in last.values()}
    assert set(by_sni) == {"www.youtube.com", "github.com", "cdn.example.org"}, set(by_sni)   # C has no ClientHello
    assert by_sni["www.youtube.com"]["reference_label"] == "youtube"
    assert by_sni["github.com"]["reference_label"] == "github" and by_sni["cdn.example.org"]["reference_label"] is None
    assert by_sni["www.youtube.com"]["cnn"]["final"] and by_sni["www.youtube.com"]["n_payload_packets"] == 30
    assert all(m["reference_kind"] == "sni" for m in last.values())
    st = pl.stats()
    assert st["comparable"] == 2 and st["flows_classified"] == 3, st


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
