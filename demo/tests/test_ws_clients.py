"""demo/tests/test_ws_clients.py: a WebSocket client that does not read must not hold up the demo.
Unit tests of the per-client queue, then the real server (uvicorn, DATASET mode, 50x so that the socket buffers fill
within seconds) with one client that never reads and one normal client for 32 s.
Run: venv/bin/python demo/tests/test_ws_clients.py"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, run  # noqa: E402
from demo.ws_clients import SlowClient, WsClient  # noqa: E402

LISTEN_S = 32


class FakeWs:
    def __init__(self, block=False):
        self.sent, self.block = [], block

    async def send_json(self, m):
        if self.block:
            await asyncio.Event().wait()
        self.sent.append(m)


def _msg(i):
    return {"type": "flow_update", "i": i}


def test_full_queue_drops_oldest_then_resyncs_with_snapshot():
    async def go():
        ws = FakeWs()
        c = WsClient(ws, lambda: {"type": "snapshot"}, queue_max=5, send_timeout_s=1)
        for i in range(8):
            c.push(_msg(i))
        assert [m["i"] for m in c.queue] == [3, 4, 5, 6, 7] and c.dropped == 3
        t = asyncio.create_task(c.send_loop())
        await asyncio.sleep(0.05)
        assert [m.get("i", m["type"]) for m in ws.sent] == [3, 4, 5, 6, 7, "snapshot"], ws.sent
        c.push(_msg(8))                         # no further drops: no further snapshot
        await asyncio.sleep(0.05)
        assert ws.sent[-1] == _msg(8) and len(ws.sent) == 7
        c.push(_msg(9))
        c.push({"type": "snapshot"})            # mode switch: queued older messages are obsolete
        assert [m["type"] for m in c.queue] == ["snapshot"]
        t.cancel()
    asyncio.run(go())


def test_blocked_send_raises_slow_client_after_timeout():
    async def go():
        c = WsClient(FakeWs(block=True), dict, queue_max=5, send_timeout_s=0.2)
        c.push(_msg(0))
        t0 = time.monotonic()
        try:
            await c.send_loop()
        except SlowClient:
            assert 0.15 < time.monotonic() - t0 < 1.5
        else:
            raise AssertionError("no SlowClient")
    asyncio.run(go())


def stalled_client(port):
    """Opens /ws and never reads (small receive buffer)."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.connect(("127.0.0.1", port))
    s.sendall(f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
              "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    return s


def test_stalled_client_is_dropped_and_normal_client_keeps_updating():
    import websockets
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "demo.server", "--port", str(port), "--speed", "50"], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def status():
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            return json.load(r)

    async def normal():
        stats, new_flows, dropped_at = [], 0, None
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as w:
            t0 = time.monotonic()
            while time.monotonic() - t0 < LISTEN_S:
                m = json.loads(await asyncio.wait_for(w.recv(), 5))
                if m["type"] == "stats":
                    t = time.monotonic() - t0
                    stats.append((t, m["flows_seen"]))
                    if dropped_at is None and m["status"]["ws_clients_dropped"]:
                        dropped_at = t
                elif m["type"] == "flow_update" and dropped_at is not None:
                    new_flows += 1
        return stats, new_flows, dropped_at

    slow = None
    try:
        for _ in range(120):
            try:
                status()
                break
            except OSError:
                time.sleep(0.25)
        slow = stalled_client(port)
        stats, new_flows, dropped_at = asyncio.run(normal())
        gaps = [b[0] - a[0] for a, b in zip(stats, stats[1:])]
        print(f"    normal client: {len(stats)} stats in {LISTEN_S} s, largest gap {max(gaps):.2f} s, flows seen "
              f"{stats[0][1]} -> {stats[-1][1]}; stalled client dropped at {dropped_at and round(dropped_at, 1)} s, "
              f"{new_flows} flow updates after that")
        assert dropped_at is not None, "stalled client was not dropped"
        assert stats[-1][0] >= 30 and max(gaps) < 2.0, gaps      # stats_every_s = 1; a freeze is at least 2 s
        assert all(b[1] > a[1] for a, b in zip(stats, stats[1:])) and new_flows > 0
        assert status()["ws_clients_dropped"] == 1
    finally:
        if slow:
            slow.close()
        srv.terminate()
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
            raise AssertionError("server did not stop within 20 s")


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
