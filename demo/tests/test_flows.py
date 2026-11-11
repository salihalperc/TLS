"""demo/tests/test_flows.py: client side, bidirectional merge, zero-payload skipping, ready/end events, timeouts,
inclusion rule, eviction. Synthetic packets only.
Run: venv/bin/python demo/tests/test_flows.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, run  # noqa: E402
from demo.flows import FlowTable, Packet  # noqa: E402

C, S = ("10.0.0.2", 51000), ("192.0.2.9", 443)


def c2s(t, n=0, **kw):
    return Packet(t, C[0], C[1], S[0], S[1], payload_len=n, ip_len=n + 52, **kw)


def s2c(t, n=0, **kw):
    return Packet(t, S[0], S[1], C[0], C[1], payload_len=n, ip_len=n + 52, **kw)


def handshake(t=0.0):
    return [c2s(t, syn=True), s2c(t + 0.01, syn=True, ack=True), c2s(t + 0.02, ack=True)]


def feed(table, pkts):
    ev = []
    for p in pkts:
        ev += table.add_packet(p)
    return ev


def test_config_matches_artifacts():
    t = FlowTable.from_config(os.path.join(ROOT, "demo", "config.yaml"))
    seq_len = json.load(open(os.path.join(ROOT, "artifacts", "ppi_config.json")))["seq_len"]
    assert t.n_packets == seq_len == 30


def test_client_side_from_syn():
    t = FlowTable()
    feed(t, handshake())
    (f,) = t.flows.values()
    assert f.meta.client == C and f.meta.server == S


def test_client_side_without_syn_uses_higher_port():
    t = FlowTable()
    feed(t, [s2c(0.0, 100, ack=True)])     # first packet seen is from the server
    (f,) = t.flows.values()
    assert f.meta.client == C and f.record.directions == [-1]


def test_bidirectional_merge_and_zero_payload_skipping():
    t = FlowTable()
    feed(t, handshake() + [
        c2s(0.100, 517, ack=True, is_client_hello=True, client_hello_sni="example.org"),
        s2c(0.110, 0, ack=True),            # pure ACK: skipped
        s2c(0.150, 1400, ack=True),
        c2s(0.160, 0, ack=True),            # pure ACK: skipped
        c2s(0.175, 80, ack=True),
    ])
    assert len(t.flows) == 1
    (f,) = t.flows.values()
    r = f.record
    assert r.sizes == [517, 1400, 80] and r.directions == [1, -1, 1]
    assert [round(x, 6) for x in r.ipt_ms] == [0.0, 50.0, 25.0]   # gaps between payload packets only
    assert r.packets == 5 and r.packets_rev == 3 and f.n_packets_total == 8
    assert f.meta.reference_sni == "example.org"


def test_ready_at_n_payload_packets_once():
    t = FlowTable()
    pk = handshake() + [c2s(0.1, 500, is_client_hello=True)]
    pk += [(s2c if k % 2 else c2s)(0.1 + 0.01 * k, 100 + k) for k in range(1, 40)]
    ev = feed(t, pk)
    ready = [e for e in ev if e.kind == "ready"]
    assert len(ready) == 1 and ready[0].flow.record.ppi_len == 30
    f = ready[0].flow
    assert f.record.ppi_len == 30 and f.n_packets_total == 3 + 40   # later packets still counted


def test_short_flow_ready_at_fin_fin():
    t = FlowTable()
    ev = feed(t, handshake() + [c2s(0.1, 300, is_client_hello=True), s2c(0.2, 1200),
                                c2s(0.3, fin=True, ack=True), s2c(0.31, fin=True, ack=True)])
    assert [e.kind for e in ev] == ["ready", "ended"]
    assert ev[1].flow.meta.end_reason == "fin" and ev[0].flow.record.ppi_len == 2 and not t.flows


def test_rst_ends_flow():
    t = FlowTable()
    ev = feed(t, handshake() + [c2s(0.1, 300, is_client_hello=True), s2c(0.2, 1200), s2c(0.3, rst=True)])
    assert ev[-1].kind == "ended" and ev[-1].flow.meta.end_reason == "rst"


def test_idle_timeout():
    t = FlowTable(idle_timeout_s=30, quiet_trigger_s=None)
    feed(t, handshake() + [c2s(0.1, 300, is_client_hello=True), s2c(0.2, 1200)])
    assert t.expire(20.0) == []
    ev = t.expire(30.21)
    assert [e.kind for e in ev] == ["ready", "ended"] and ev[1].flow.meta.end_reason == "idle_timeout"


def test_active_timeout():
    t = FlowTable(idle_timeout_s=30, active_timeout_s=300)
    pk = handshake() + [c2s(0.1, 300, is_client_hello=True)]
    pk += [(s2c if k % 2 else c2s)(0.1 + 20.0 * k, 0) for k in range(1, 16)]   # keep-alives every 20 s
    ev = feed(t, pk)
    ended = [e for e in ev if e.kind == "ended"]
    assert ended and ended[0].flow.meta.end_reason == "active_timeout"


def test_inclusion_rule():
    # no ClientHello -> never classified
    t = FlowTable()
    ev = feed(t, handshake() + [c2s(0.1, 300), s2c(0.2, 1200), c2s(0.3, fin=True), s2c(0.4, fin=True)])
    assert [e.kind for e in ev] == ["ended"]
    # unidirectional -> never classified
    t = FlowTable()
    ev = feed(t, [c2s(0.0, syn=True), c2s(0.1, 300, is_client_hello=True), c2s(0.2, 300)])
    ev += t.flush()
    assert [e.kind for e in ev] == ["ended"]
    # fewer than 3 packets -> never classified
    t = FlowTable()
    ev = feed(t, [c2s(0.1, 300, is_client_hello=True), s2c(0.2, 1200)]) + t.flush()
    assert [e.kind for e in ev] == ["ended"]


def _ipts(mode, base):
    t = FlowTable(ipt_rounding=mode)
    gaps_us = [0, 400, 600, 1000, 1499, 1500, 2700, 50000]          # payload packet offsets (us), increasing
    ts = [base + sum(gaps_us[:k + 1]) / 1e6 for k in range(len(gaps_us))]
    feed(t, [c2s(ts[0], 300, is_client_hello=True)] + [(s2c if k % 2 else c2s)(x, 100) for k, x in enumerate(ts[1:], 1)])
    (f,) = t.flows.values()
    return f.record.ipt_ms


def test_ipt_quantised_to_whole_ms():
    # gaps (us): 400, 600, 1000, 1499, 1500, 2700, 50000
    exp = {"floor": [0, 0, 0, 1, 1, 1, 2, 50], "round": [0, 0, 1, 1, 1, 2, 3, 50]}
    for mode, e in exp.items():
        for base in (0.0, 1_762_500_000.123456):    # small and epoch-sized timestamps: float drift must not matter
            assert _ipts(mode, base) == [float(x) for x in e], (mode, base, _ipts(mode, base))
    # gap of ms-truncated timestamps depends on where the packets fall inside the ms
    assert _ipts("floor_timestamps", 0.0) == [0, 0, 1, 1, 1, 1, 3, 50]   # offsets 0,.4,1,2,3.499,4.999,7.699,57.699 ms
    assert all(float(x).is_integer() for x in _ipts("floor_timestamps", 1_762_500_000.123456))


def test_unknown_ipt_rounding_rejected():
    try:
        FlowTable(ipt_rounding="ceil")
    except ValueError:
        return
    raise AssertionError("accepted unknown ipt_rounding")


def _short(t, t0=0.0):
    return feed(t, [c2s(t0, syn=True), s2c(t0 + 0.01, syn=True, ack=True), c2s(t0 + 0.02, ack=True),
                    c2s(t0 + 0.1, 300, is_client_hello=True), s2c(t0 + 0.2, 1200)])


def kinds(ev):
    return [e.kind for e in ev]


def test_quiet_trigger_provisional_then_repredict_then_final_on_fin():
    t = FlowTable(quiet_trigger_s=5.0)
    assert _short(t) == []
    assert t.expire(5.19) == []                         # quiet 4.99 s: nothing yet
    ev = t.expire(5.2)
    assert kinds(ev) == ["provisional"] and ev[0].flow.record.ppi_len == 2
    f = ev[0].flow
    assert f.meta.state == "provisional" and len(t.flows) == 1    # flow stays open
    assert t.expire(9.0) == []                          # still quiet, no new payload: no repeat
    assert feed(t, [s2c(9.5, 0, ack=True)]) == [] and t.expire(15.0) == []   # pure ACK does not change the input
    assert feed(t, [c2s(16.0, 90), s2c(16.1, 800)]) == []
    ev = t.expire(21.1)
    assert kinds(ev) == ["provisional"] and ev[0].flow.record.ppi_len == 4   # re-predicted with more packets
    ev = feed(t, [c2s(22.0, fin=True, ack=True), s2c(22.1, fin=True, ack=True)])
    assert kinds(ev) == ["ready", "ended"] and ev[0].flow is f and f.record.ppi_len == 4
    assert f.meta.end_reason == "fin" and f.meta.state == "ended"


def test_quiet_trigger_final_on_rst():
    t = FlowTable(quiet_trigger_s=5.0)
    _short(t)
    assert kinds(t.expire(6.0)) == ["provisional"]
    ev = feed(t, [s2c(7.0, rst=True)])
    assert kinds(ev) == ["ready", "ended"] and ev[1].flow.meta.end_reason == "rst"


def test_quiet_trigger_then_reaching_n_packets_is_final():
    t = FlowTable(quiet_trigger_s=5.0)
    _short(t)
    assert kinds(t.expire(6.0)) == ["provisional"]
    ev = feed(t, [(s2c if k % 2 else c2s)(7.0 + 0.01 * k, 100) for k in range(28)])
    assert kinds(ev) == ["ready"] and ev[0].flow.record.ppi_len == 30 and ev[0].flow.meta.state == "classified"
    assert t.expire(20.0) == []                         # final already: no provisional any more


def test_quiet_trigger_respects_inclusion_and_can_be_disabled():
    t = FlowTable(quiet_trigger_s=5.0)
    feed(t, [c2s(0.0, syn=True), s2c(0.01, syn=True, ack=True), c2s(0.1, 300), s2c(0.2, 1200)])   # no ClientHello
    assert t.expire(6.0) == []
    t = FlowTable(quiet_trigger_s=None)
    _short(t)
    assert t.expire(20.0) == []


def test_eviction_when_full():
    t = FlowTable(max_flows=3)
    for i in range(4):
        t.add_packet(Packet(float(i), "10.0.0.2", 50000 + i, "192.0.2.9", 443, payload_len=0, syn=True))
    assert len(t.flows) == 3
    assert all(f.meta.client[1] != 50000 for f in t.flows.values())   # oldest idle one evicted


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
