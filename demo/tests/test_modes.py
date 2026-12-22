"""demo/tests/test_modes.py: M4 - PcapSource, run-time mode switching, tau display threshold, RF out of the live path.
All inputs are synthetic (demo/tests/_pcapgen.py: RFC 5737 / RFC 3849 documentation addresses, no real traffic).
LIVE mode runs the real `demo.capture live` child against a FAKE dumpcap (env DUMPCAP): a small script that answers
the `-L` permission probe, writes a pcap header, records its PID and waits; so the test can check that leaving LIVE
mode leaves no dumpcap, no capture child and no reader thread behind. No network, no BPF.
Run: venv/bin/python demo/tests/test_modes.py"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pcapgen as G  # noqa: E402
from _runner import ROOT, run  # noqa: E402
import numpy as np  # noqa: E402

from demo import features  # noqa: E402
from demo.capture import packets_from_frames  # noqa: E402
from demo.flows import FlowTable  # noqa: E402
from demo.pcapio import Frame  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from demo.sources import PcapSource  # noqa: E402

CFG = os.path.join(ROOT, "demo", "config.yaml")
TMP = tempfile.mkdtemp(prefix="tls_demo_m4_")
_c = {}


def synthetic_pcap() -> str:
    """The parity scenario twice, the second copy 2 s later on other client ports, as one classic pcap."""
    if "pcap" in _c:
        return _c["pcap"]
    frames, _ = G.scenario()
    later = []
    for ts, d in frames:
        b = bytearray(d)
        off = 14 + (4 if d[12:14] == b"\x81\x00" else 0)
        ip_hl = 40 if (b[off] >> 4) == 6 else (b[off] & 0xF) * 4
        tcp = off + ip_hl
        sp, dp = int.from_bytes(b[tcp:tcp + 2], "big"), int.from_bytes(b[tcp + 2:tcp + 4], "big")
        if sp != 443:
            b[tcp:tcp + 2] = (sp + 1).to_bytes(2, "big")
        if dp != 443:
            b[tcp + 2:tcp + 4] = (dp + 1).to_bytes(2, "big")
        later.append((ts + 2_000_000, bytes(b)))
    path = os.path.join(TMP, "synthetic.pcap")
    G.write_pcap(path, sorted(frames + later, key=lambda x: x[0]))
    _c["pcap"] = path
    return path


def _key(f):
    return (f.meta.client, f.meta.server, f.first_payload_us)


class _NoPredict:
    """Stand-in predictor: the test compares model INPUTS; inference is covered by test_inference/test_pipeline."""
    tau = 0.5

    def predict(self, records):
        class P:
            top1, top3, category, latency_ms = "x", [("x", 1.0)], None, 0.0

            def to_dict(self):
                return {"top3": [["x", 1.0]]}
        return [P() for _ in records]


def replay(path, speed, tick=0.1, max_packets=3):
    """Drive Pipeline with the server's replay clock (demo/server.py DemoState.sim_now); returns final flows, ticks."""
    src = PcapSource(path)
    pl = Pipeline(src, _NoPredict(), FlowTable.from_config(CFG), src.stream())
    start = src.first_ts - 0.001
    finals, now, ticks = {}, start, 0
    while not pl.exhausted:
        ticks += 1
        now = max(now, src.horizon(max_packets)) if speed is None else start + ticks * tick * speed
        pl.advance(now)
        for fid, v in pl.views.items():
            if v["cnn"] and v["cnn"].get("final"):
                finals[_key(pl.flows[fid])] = pl.flows[fid].record
        assert ticks < 100_000
    return finals, ticks


def test_pcap_source_matches_direct_packets_at_every_speed():
    path = synthetic_pcap()
    frames = []
    from demo.pcapio import read_frames
    with open(path, "rb") as f:
        frames = list(read_frames(f))
    t = FlowTable.from_config(CFG, quiet_trigger_s=None)
    direct = {}
    for p in packets_from_frames(frames):
        direct.update({_key(e.flow): e.flow.record for e in t.add_packet(p) if e.kind == "ready"})
    direct.update({_key(e.flow): e.flow.record for e in t.flush() if e.kind == "ready"})
    assert len(direct) >= 6, len(direct)
    Xd = {k: features.cnn_input([r]) for k, r in direct.items()}
    seen_ticks = {}
    for speed in (1.0, 2.0, None):
        finals, ticks = replay(path, speed)
        assert set(finals) == set(direct), (speed, set(finals) ^ set(direct))
        for k, r in finals.items():
            assert np.array_equal(features.cnn_input([r]), Xd[k]), (speed, k)
            assert (r.ipt_ms, r.directions, r.sizes) == (direct[k].ipt_ms, direct[k].directions, direct[k].sizes)
        seen_ticks[speed] = ticks
    assert seen_ticks[1.0] > seen_ticks[2.0] > 0, seen_ticks       # speed changes only timing
    print(f"    {len(direct)} final flows identical to direct feeding at 1x / 2x / max; ticks {seen_ticks}")


def test_pcap_availability():
    assert PcapSource.availability(synthetic_pcap()) == (True, None)
    ok, why = PcapSource.availability(os.path.join(TMP, "nope.pcap"))
    assert not ok and "pcap missing" in why
    assert PcapSource.availability(None)[0] is False


# ---------------------------------------------------------------------------------------------- fake dumpcap
FAKE_DUMPCAP = r'''#!{py}
import os, signal, struct, sys, time
if "-L" in sys.argv:                       # permission probe of demo/capture.py bpf_facts
    print("EN10MB (Ethernet)"); sys.exit(0)
with open({pidfile!r}, "a") as f:
    f.write(f"{{os.getpid()}}\n")
signal.signal(signal.SIGINT, lambda *a: sys.exit(0))       # demo/capture.py _stop sends SIGINT
sys.stdout.buffer.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 2048, 1)); sys.stdout.flush()
while True:
    time.sleep(0.05)
'''


def fake_dumpcap():
    if "dumpcap" not in _c:
        pidfile = os.path.join(TMP, "dumpcap.pids")
        exe = os.path.join(TMP, "dumpcap")
        with open(exe, "w") as f:
            f.write(FAKE_DUMPCAP.format(py=sys.executable, pidfile=pidfile))
        os.chmod(exe, 0o755)
        _c["dumpcap"] = (exe, pidfile)
    return _c["dumpcap"]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def _wait_pids(pidfile, n, timeout=15):
    t = time.time()
    while time.time() - t < timeout:
        if os.path.exists(pidfile):
            pids = [int(x) for x in open(pidfile).read().split()]
            if len(pids) >= n:
                return pids
        time.sleep(0.05)
    raise AssertionError(f"fake dumpcap did not start ({pidfile})")


def test_live_source_stop_terminates_capture_and_dumpcap():
    exe, pidfile = fake_dumpcap()
    os.environ["DUMPCAP"] = exe
    from demo.sources import LiveSource
    src = LiveSource("fake0").start()
    n0 = len(open(pidfile).read().split()) if os.path.exists(pidfile) else 0
    (pid,) = _wait_pids(pidfile, n0 + 1)[n0:]
    assert _alive(pid) and src.proc.poll() is None
    src.stop()
    assert src.proc.returncode is not None                         # capture child reaped
    t = time.time()
    while _alive(pid) and time.time() - t < 5:
        time.sleep(0.05)
    assert not _alive(pid), f"dumpcap {pid} left running"
    assert not any(th.is_alive() for th in src.threads)


def test_mode_switching_live_pcap_dataset_pcap():
    from fastapi.testclient import TestClient
    from demo.server import create_app
    exe, pidfile = fake_dumpcap()
    os.environ["DUMPCAP"] = exe
    before = {t.name for t in threading.enumerate()}
    app = create_app(mode="live", iface="fake0", kind="fixture", speed=50.0, pcap_path=synthetic_pcap(),
                     pcap_speed="max")
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["mode"] == "live" and all(st["modes"][m]["available"] for m in ("live", "pcap", "dataset")), st
        state = app.state.demo
        live_src = state.source
        n0 = len(open(pidfile).read().split()) if os.path.exists(pidfile) else 0
        (pid,) = _wait_pids(pidfile, n0 + 1)[n0:]

        seq = []
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "snapshot"
            for mode in ("pcap", "dataset", "pcap"):
                r = client.post("/api/mode", json={"mode": mode})
                assert r.status_code == 200, r.text
                st = r.json()
                assert st["mode"] == mode and st["flows_seen"] == 0 and st["source_exhausted"] is False, st
                while True:                                     # every UI gets a fresh snapshot
                    m = ws.receive_json()
                    if m["type"] == "snapshot":
                        assert m["status"]["mode"] == mode and m["flows"] == []
                        break
                seq.append(mode)
                if mode == "pcap":                              # let the replay produce flows, KPIs count again
                    t = time.time()
                    while client.get("/api/status").json()["flows_seen"] == 0 and time.time() - t < 10:
                        time.sleep(0.1)
                    assert client.get("/api/status").json()["flows_seen"] > 0
        assert seq == ["pcap", "dataset", "pcap"]
        assert live_src.proc.returncode is not None, "capture child not reaped"
        t = time.time()
        while _alive(pid) and time.time() - t < 5:
            time.sleep(0.05)
        assert not _alive(pid), f"dumpcap {pid} left running after leaving LIVE"
        assert not any(th.is_alive() for th in live_src.threads)
        st = client.get("/api/status").json()
        assert st["mode_switches"] == 3 and st["pcap"]["packets_total"] > 0
        assert client.post("/api/mode", json={"mode": "bogus"}).status_code == 400
    leftover = {t.name for t in threading.enumerate()} - before
    assert not {n for n in leftover if n.startswith("capture")}, leftover
    print(f"    live -> {' -> '.join(seq)}: capture child rc {live_src.proc.returncode}, dumpcap {pid} gone, "
          f"no capture threads")


def test_unavailable_pcap_and_tau_config():
    from fastapi.testclient import TestClient
    from demo.server import create_app
    app = create_app(kind="fixture", speed=20.0, pcap_path=os.path.join(TMP, "missing.pcap"),
                     live_check=lambda: (False, "no capture permission (test)"))
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["mode"] == "dataset"
        assert st["modes"]["pcap"] == {"available": False, "reason": st["modes"]["pcap"]["reason"]}
        assert "pcap missing" in st["modes"]["pcap"]["reason"]
        assert st["modes"]["live"] == {"available": False, "reason": "no capture permission (test)"}
        r = client.post("/api/mode", json={"mode": "pcap"})
        assert r.status_code == 409 and "pcap missing" in r.json()["detail"]
        assert client.post("/api/mode", json={"mode": "live"}).status_code == 409
        assert client.get("/api/status").json()["mode"] == "dataset"       # failed switch leaves the mode running

        assert st["tau"] == 0.5 and st["tau_max"] == 0.9
        assert client.post("/api/config", json={"tau": 0.7}).json()["tau"] == 0.7
        assert app.state.demo.predictor.tau == 0.7
        for bad in (0.95, -0.1, "x"):
            assert client.post("/api/config", json={"tau": bad}).status_code == 400
        assert client.post("/api/config", json={}).status_code == 400
        assert client.get("/api/status").json()["tau"] == 0.7


def test_rf_not_in_live_path_and_not_loaded():
    """No RF field in status / flow_update, no RF model or sklearn ensemble module loaded at start-up (fresh
    interpreter, so earlier tests cannot mask it). Also prints the start-up time of the app (DATASET, stored_test)."""
    code = r'''
import json, sys, time
t0 = time.perf_counter()
from fastapi.testclient import TestClient
from demo.server import create_app
app = create_app(autostart=False)
with TestClient(app) as c:
    st = c.get("/api/status").json()
    t1 = time.perf_counter()
    with c.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
    m = c.get("/api/metrics").json()
print(json.dumps({"startup_s": t1 - t0, "status_keys": sorted(st), "snapshot_flow_keys": [],
                  "sklearn_ensemble": "sklearn.ensemble" in sys.modules,
                  "models": [x["name"] for x in m["models"]]}))
'''
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any(k.startswith("rf") for k in r["status_keys"]), r["status_keys"]
    assert r["sklearn_ensemble"] is False
    assert any("Random forest" in n for n in r["models"]) and any("ablation" in n for n in r["models"])
    src = "".join(open(os.path.join(ROOT, "demo", f)).read() for f in os.listdir(os.path.join(ROOT, "demo"))
                  if f.endswith(".py"))
    assert "rf.joblib" not in src
    print(f"    app start-up to first /api/status (fresh interpreter, imports included): {r['startup_s']:.2f} s")


def test_flow_counters_tls_seen_open_and_tracked():
    """Scenario twice, read half-way: 3 of the 4 connections have a ClientHello; C has none, and packets after a
    FIN/RST open new table entries without one. So tracked TCP flows can exceed the TLS flows seen."""
    src = PcapSource(synthetic_pcap())
    pl = Pipeline(src, _NoPredict(), FlowTable.from_config(CFG), src.stream())
    msgs = pl.advance(src.last_ts - 0.001)               # last packet pending: the table is not flushed yet
    st = pl.stats()
    tls = {m["flow_id"] for m in msgs}
    in_table = [f.meta.has_client_hello for f in pl.table.flows.values()]
    assert st["flows_seen"] == len(tls) == 6, st
    assert st["open_flows"] == len(in_table) and st["open_tls_flows"] == sum(in_table) <= st["flows_seen"]
    assert st["open_flows"] - st["open_tls_flows"] >= 4, st        # 2 x C and 2 x late data after B's RST
    assert all(m["server"].endswith(":443") for m in msgs)
    pl.advance(src.last_ts + 1)
    st = pl.stats()
    assert st["flows_seen"] == 6 and st["open_flows"] == st["open_tls_flows"] == 0, st


def test_flow_updates_have_no_rf_field():
    src = PcapSource(synthetic_pcap())
    pl = Pipeline(src, _NoPredict(), FlowTable.from_config(CFG), src.stream())
    msgs = pl.advance(src.last_ts + 1)
    assert msgs and all("rf" not in m for m in msgs)


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
