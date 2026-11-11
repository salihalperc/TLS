"""demo/tests/test_leakage.py: rule F0. The model input must not depend on SNI, IP addresses or ports.
Run: venv/bin/python demo/tests/test_leakage.py"""
import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import run  # noqa: E402
from demo import features  # noqa: E402
from demo.flows import FlowRecord, FlowTable, Packet  # noqa: E402

ALLOWED = {"ipt_ms", "directions", "sizes", "bytes", "bytes_rev", "packets", "packets_rev", "duration_s",
           "ppi_duration_s", "ppi_roundtrips"}


def _flow(cip, cport, sip, sport, sni):
    t = FlowTable()
    c = dict(src=cip, sport=cport, dst=sip, dport=sport)
    s = dict(src=sip, sport=sport, dst=cip, dport=cport)
    pk = [Packet(0.0, **c, payload_len=0, ip_len=60, syn=True),
          Packet(0.01, **s, payload_len=0, ip_len=60, syn=True, ack=True),
          Packet(0.02, **c, payload_len=0, ip_len=52, ack=True),
          Packet(0.03, **c, payload_len=517, ip_len=569, ack=True, is_client_hello=True, client_hello_sni=sni)]
    pk += [Packet(0.03 + 0.007 * k, **(s if k % 3 else c), payload_len=90 + 37 * k, ip_len=142 + 37 * k, ack=True)
           for k in range(1, 35)]
    pk += [Packet(0.5, **c, payload_len=0, ip_len=52, fin=True), Packet(0.51, **s, payload_len=0, ip_len=52, fin=True)]
    ev = []
    for p in pk:
        ev += t.add_packet(p)
    return [e.flow for e in ev if e.kind == "ended"][0]


def test_flowrecord_has_only_allowed_fields():
    names = {f.name for f in dataclasses.fields(FlowRecord)}
    assert names == ALLOWED, names ^ ALLOWED
    for bad in ("sni", "ip", "port", "label", "server", "client", "app"):
        assert not any(bad in n.split("_") for n in names), bad


def test_changing_sni_ip_port_does_not_change_model_input():
    a = _flow("10.0.0.2", 51000, "192.0.2.9", 443, "www.youtube.com")
    b = _flow("10.9.9.9", 62000, "198.51.100.7", 8443, "fake.example")
    c = _flow("10.0.0.2", 51000, "192.0.2.9", 443, None)
    assert a.meta.reference_sni == "www.youtube.com" and b.meta.reference_sni == "fake.example"
    assert a.meta.server != b.meta.server
    for fn in (features.cnn_input, features.rf_input):
        xa, xb, xc = fn([a.record]), fn([b.record]), fn([c.record])
        assert np.array_equal(xa, xb) and np.array_equal(xa, xc), fn.__name__
    assert features.cnn_input([a.record])[0, 1].tolist().count(0.0) == 0   # 30 real packets, no padding


def test_feature_builder_rejects_non_records():
    f = _flow("10.0.0.2", 51000, "192.0.2.9", 443, "x.example")
    for obj in (f, f.meta):
        for fn in (features.cnn_input, features.rf_input):
            try:
                fn([obj])
            except TypeError:
                continue
            raise AssertionError(f"{fn.__name__} accepted {type(obj).__name__}")


def test_capture_path_sni_ip_port_do_not_reach_model_input():
    """Same packets through the real capture path (pcap -> demo/capture.py -> FlowTable) with a different SNI,
    client/server IPs and ports: identical CNN and RF inputs; the SNI is only in FlowMeta. The SNIs have equal
    length and both flows are IPv4, because SNI length and IP header size change real packet sizes (metadata the
    model legitimately sees), not because of leakage."""
    import tempfile
    import _pcapgen as G
    from demo.capture import packets_from_pcap

    def build(path, client, server, sni, v6):
        fb = G.FlowBuilder(client, server, G.T0, v6=v6).handshake().hello(G.client_hello(sni, pad_to=600))
        for k in range(35):
            fb.pkt(900 + 13 * k, k % 3 == 0, "PA", b"z" * (60 + 31 * k))
        fb.pkt(100, True, "FA").pkt(100, False, "FA")
        G.write_pcap(path, fb.frames)
        t = FlowTable()
        ev = []
        for p in packets_from_pcap(path):
            ev += t.add_packet(p)
        ev += t.flush()
        return next(e.flow for e in ev if e.kind == "ended" and e.flow.record.ppi_len)

    d = tempfile.mkdtemp(prefix="tls_demo_leak_")
    a = build(os.path.join(d, "a.pcap"), ("192.0.2.2", 50000), ("198.51.100.1", 443), "www.youtube.com", False)
    b = build(os.path.join(d, "b.pcap"), ("10.9.9.9", 61000), ("198.51.100.7", 8443), "fake.example.xy", False)
    assert (a.meta.reference_sni, b.meta.reference_sni) == ("www.youtube.com", "fake.example.xy")
    assert a.meta.server != b.meta.server and a.meta.client != b.meta.client
    assert a.record == b.record     # dataclass equality over the allowed fields only
    for fn in (features.cnn_input, features.rf_input):
        assert np.array_equal(fn([a.record]), fn([b.record])), fn.__name__


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
