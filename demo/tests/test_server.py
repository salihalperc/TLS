"""demo/tests/test_server.py: FastAPI app in DATASET mode (fixture source, fast replay): REST endpoints, offline
metrics read from results/verified_numbers.json, WebSocket snapshot + live updates.
Run: venv/bin/python demo/tests/test_server.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, run  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from demo.server import create_app  # noqa: E402


def test_rest_and_websocket():
    app = create_app(kind="fixture", speed=20.0)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/vendor/chart.umd.min.js").status_code == 200
        st = client.get("/api/status").json()
        assert st["mode"] == "dataset" and st["source"] == "fixture" and st["n_packets"] == 30

        m = client.get("/api/metrics").json()
        v = json.load(open(os.path.join(ROOT, "results/verified_numbers.json")))
        cnn = next(x for x in m["models"] if x["shown_live"])
        assert cnn["test_macro_f1"]["mean"] == v["metrics"]["cnn"]["test_macro_f1"]["mean"]
        assert m["num_classes"] == v["splits"]["num_classes"] and m["test_period"] == "W-2021-41"
        # latency display: labels in the page, offline value and protocol from the file
        assert m["offline_cpu_ms_per_1k_flows"] == v["inference_cpu_1k"]["cnn"]["median_ms"]
        assert m["offline_cpu_protocol"] == v["inference_cpu_1k"]["protocol"]
        page = client.get("/").text
        assert "Batch latency (CPU)" in page and "Latency (ms)" in page

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            seen = {"flow_update": 0, "stats": 0}
            final = None
            for _ in range(3000):
                msg = ws.receive_json()
                seen[msg["type"]] = seen.get(msg["type"], 0) + 1
                if msg["type"] == "flow_update" and msg["cnn"] and msg["cnn"]["final"]:
                    final = msg
                if final and seen["stats"] >= 1:
                    break
            assert final is not None and seen["stats"] >= 1, seen
            assert final["cnn"]["latency_ms"] > 0 and final["cnn"]["batch_size"] >= 1
        d = client.get(f"/api/flow/{final['flow_id']}").json()
        assert d["flow_id"] == final["flow_id"] and len(d["ppi"]["sizes"]) == d["n_payload_packets"]
        assert client.get("/api/flow/does-not-exist").status_code == 404

        assert client.post("/api/pause", json={"paused": True}).json()["paused"] is True
        assert client.post("/api/pause", json={"paused": False}).json()["paused"] is False
        print(f"    ws: {seen}; first final flow {final['flow_id']} -> {final['cnn']['top3'][0][0]} "
              f"(ref {final['reference_label']})")


def test_warm_up_runs_once_and_is_not_counted():
    """One log line at server start, none on a mode switch; the warm-up never reaches the flow counters."""
    import logging
    lines = []
    h = logging.Handler()
    h.emit = lambda r: lines.append(r.getMessage())
    lg = logging.getLogger("uvicorn.error")
    level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        app = create_app(kind="fixture", autostart=False)
        with TestClient(app) as client:
            st = app.state.demo.pipeline.stats()
            assert st["latency_batches"] == st["flows_classified"] == st["provisional_predictions"] == 0, st
            assert client.post("/api/mode", json={"mode": "dataset"}).status_code == 200
    finally:
        lg.removeHandler(h)
        lg.setLevel(level)
    warm = [x for x in lines if "warm-up" in x]
    assert len(warm) == 1 and warm[0].endswith(" ms"), lines
    print(f"    {warm[0]}")


def test_live_mode_with_stand_in_capture():
    """LIVE mode wiring: server -> LiveSource child process -> pipeline -> WebSocket. The child replays synthetic
    packets as JSON lines (no network, no BPF); timestamps are shifted to now so the live clock processes them."""
    import tempfile
    import time
    import _pcapgen as G
    from demo.capture import packet_to_json, packets_from_frames
    from demo.pcapio import Frame
    pk = list(packets_from_frames(Frame(ts, 1, d, len(d)) for ts, d in G.scenario()[0]))
    shift = time.time() - pk[0].ts
    path = os.path.join(tempfile.mkdtemp(prefix="tls_demo_srv_"), "p.jsonl")
    with open(path, "w") as f:
        for p in pk:
            f.write(packet_to_json(type(p)(**dict(p.__dict__, ts=p.ts + shift))) + "\n")
    cmd = [sys.executable, "-c", f"import sys,time; time.sleep(1); sys.stdout.write(open({path!r}).read())"]
    app = create_app(mode="live", iface="en0", live_cmd=cmd)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["mode"] == "live" and st["interface"] == "en0" and st["bpf_filter"] == "tcp port 443"
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "snapshot"
            snis = set()
            for _ in range(2000):
                m = ws.receive_json()
                if m["type"] == "flow_update":
                    snis.add((m["reference_sni"], m["reference_label"], m["reference_kind"]))
                if {"www.youtube.com", "github.com"} <= {s for s, _, _ in snis}:
                    break
        assert ("www.youtube.com", "youtube", "sni") in snis and ("github.com", "github", "sni") in snis, snis
        assert client.get("/api/status").json()["source_error"] is None


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
