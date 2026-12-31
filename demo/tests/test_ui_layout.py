"""demo/tests/test_ui_layout.py: the page in headless Chrome, all three modes at 1280, 1440 and 2560 px, with a flow
whose SNI has 70 characters (LIVE, PCAP) or whose label has 70 characters (DATASET has no SNI). Measures that every
flow table column lies inside the visible table area, that long text is cut with the full text in the tooltip, and
that the flow counters agree. Saves the screenshots to demo/screenshots/ (git-ignored).
All traffic is synthetic (documentation addresses); LIVE uses a stand-in capture child: no network, no BPF.
SKIPs without Google Chrome (or $CHROME). Run: venv/bin/python demo/tests/test_ui_layout.py"""
import base64
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pcapgen as G  # noqa: E402
from _runner import ROOT, run  # noqa: E402

OUT = os.path.join(ROOT, "demo", "screenshots")
WIDTHS = (1280, 1440, 2560)
LONG_SNI = "rr5---sn-synthetic-layout-test-0123456789-abcdefghijkl.googlevideo.com"
LONG_LABEL = "synthetic-layout-test-label-" + "x" * 42
assert len(LONG_SNI) == len(LONG_LABEL) == 70


def find_chrome():
    for p in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium")):
        if p and os.path.exists(p):
            return p
    raise unittest.SkipTest("Google Chrome not found (set $CHROME)")


def layout_frames():
    """Six TLS flows (one with the 70-character SNI on a long IPv6 address) and eight without a ClientHello."""
    flows = []
    hosts = [("www.youtube.com", "198.51.100.11"), ("github.com", "198.51.100.12"),
             (LONG_SNI, "2001:db8:1234:5678:9abc:def0:1234:5678"), ("unknown.example.org", "198.51.100.14"),
             ("www.google.com", "198.51.100.15"), (LONG_SNI, "198.51.100.216")]
    for i, (sni, ip) in enumerate(hosts):
        v6 = ":" in ip
        f = G.FlowBuilder(("2001:db8::20" if v6 else "192.0.2.20", 51000 + i), (ip, 443), G.T0 + i * 100_000,
                          v6=v6).handshake().hello(G.client_hello(sni))
        for k in range(12 if i == 3 else 34):
            f.pkt(900 + 211 * k, k % 5 == 0, "PA", bytes(120 + (397 * (k + i)) % 1280))
        flows.append(f)
    for i in range(8):
        f = G.FlowBuilder(("192.0.2.20", 53000 + i), ("198.51.100.30", 443), G.T0 + 50_000 * i)
        flows.append(f.pkt(100, False, "PA", bytes(200)).pkt(100, True, "A"))
    late = G.FlowBuilder(("192.0.2.20", 54000), ("198.51.100.31", 443), G.T0 + 250_000_000)   # keeps the replay going
    flows.append(late.pkt(0, True, "A"))
    return sorted((fr for f in flows for fr in f.frames), key=lambda x: x[0])


def live_command(tmp, frames):
    """Stand-in for `demo.capture live`: the same packets as JSON lines, moved to the current time."""
    from demo.capture import packet_to_json, packets_from_frames
    from demo.pcapio import Frame
    pk = list(packets_from_frames(Frame(ts, 1, d, len(d)) for ts, d in frames[:-1]))
    path = os.path.join(tmp, "live.jsonl")
    with open(path, "w") as f:
        for p in pk:
            f.write(packet_to_json(p) + "\n")
    code = (f"import json,sys,time\nrows=[json.loads(x) for x in open({path!r})]\n"
            "d=time.time()-rows[0]['ts']\n"
            "for r in rows:\n r['ts']+=d; print(json.dumps(r))\n"
            "sys.stdout.flush(); time.sleep(600)")
    return [sys.executable, "-c", code]


@contextlib.contextmanager
def server(tmp):
    import uvicorn
    from demo.server import create_app
    frames = layout_frames()
    pcap = os.path.join(tmp, "synthetic.pcap")
    G.write_pcap(pcap, frames)
    app = create_app(kind="fixture", speed=10.0, pcap_path=pcap, pcap_speed=1, iface="synthetic0",
                     live_cmd=live_command(tmp, frames))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                                        timeout_graceful_shutdown=2))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    t = time.time()
    while not srv.started:
        assert th.is_alive() and time.time() - t < 60, "server did not start"
        time.sleep(0.05)
    try:
        yield app, f"http://127.0.0.1:{port}/"
    finally:
        srv.should_exit = True
        th.join(15)


class Page:
    """One headless Chrome tab over the DevTools protocol."""

    def __init__(self, exe, tmp):
        from websockets.sync.client import connect
        prof = os.path.join(tmp, "chrome")
        self.proc = subprocess.Popen([exe, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={prof}",
                                      "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                                      "--hide-scrollbars", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            pf, t = os.path.join(prof, "DevToolsActivePort"), time.time()
            while not (os.path.exists(pf) and len(open(pf).read().split()) == 2):
                assert self.proc.poll() is None and time.time() - t < 30, "Chrome did not start"
                time.sleep(0.05)
            port, path = open(pf).read().split()
            self.ws = connect(f"ws://127.0.0.1:{port}{path}", max_size=None)
            self.n, self.session = 0, None
            target = self.cmd("Target.createTarget", url="about:blank")["targetId"]
            self.session = self.cmd("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        except BaseException:
            self.close()
            raise

    def cmd(self, method, **params):
        self.n += 1
        m = {"id": self.n, "method": method, "params": params}
        if self.session:
            m["sessionId"] = self.session
        self.ws.send(json.dumps(m))
        while True:
            r = json.loads(self.ws.recv(timeout=30))
            if r.get("id") == self.n:
                assert "error" not in r, (method, r)
                return r["result"]

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        assert "exceptionDetails" not in r, r
        return r["result"].get("value")

    def wait(self, expr, timeout=30):
        t = time.time()
        while not self.js(expr):
            assert time.time() - t < timeout, f"timeout: {expr}"
            time.sleep(0.1)

    def screenshot(self, path):
        d = self.cmd("Page.captureScreenshot", format="png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(d["data"]))

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


MEASURE = r"""(() => {
  const w = document.querySelector('.table-wrap').getBoundingClientRect(), t = document.getElementById('flows');
  const box = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.right]; };
  const long = [...t.tBodies[0].rows].filter((r) => r.cells[2].textContent.includes(LONG));
  const px = (id) => document.getElementById(id).textContent;
  return { wrap: [w.left, w.right], page: [document.documentElement.scrollWidth, innerWidth],
    heads: [...t.tHead.rows[0].cells].map((c) => [c.textContent.trim(), ...box(c)]),
    rows: [...t.tBodies[0].rows].map((r) => [...r.cells].map((c) => [...box(c), c.scrollWidth - c.clientWidth])),
    long: long.map((r) => { const s = r.querySelector('.ref-sni') || r.cells[2];
      return { cut: s.scrollWidth > s.clientWidth, ellipsis: getComputedStyle(s).textOverflow, title: r.cells[2].title,
               pred: r.cells[4].textContent, conf: r.cells[5].textContent, server: r.cells[1].textContent,
               server_title: r.cells[1].title }; }),
    servers: [...t.tBodies[0].rows].map((r) => r.cells[1].textContent),
    kpi: { seen: px('k-seen'), open: px('k-open'), tracked: px('k-tracked') } };
})()"""


def check(m, mode, width):
    where = f"{mode} {width}px"
    assert m["page"][0] <= m["page"][1], f"{where}: page scrolls sideways {m['page']}"
    left, right = m["wrap"]
    assert [h[0] for h in m["heads"]][3:6] == ["Packets", "CNN prediction", "Confidence"], m["heads"]
    for name, a, b in m["heads"]:
        assert left - 1 <= a and b <= right + 1 and b - a >= 40, f"{where}: column {name} at {a}-{b}, view {m['wrap']}"
    for r in m["rows"]:
        for i, (a, b, over) in enumerate(r):
            assert left - 1 <= a and b <= right + 1, f"{where}: cell {i} outside the view"
            assert i in (1, 2) or over <= 0, f"{where}: content of cell {i} overflows by {over} px"
    text = LONG_LABEL if mode == "dataset" else LONG_SNI
    assert m["long"], f"{where}: long row missing"
    for x in m["long"]:
        assert text in x["title"] and x["server_title"] == x["server"] and x["ellipsis"] == "ellipsis", x
        assert width == 2560 or x["cut"], x
        assert "%" in x["conf"] and "collecting" not in x["pred"], x
    dataset = {s == "n/a (dataset)" for s in m["servers"]}
    assert dataset == {mode == "dataset"}, m["servers"]
    seen, open_ = int(m["kpi"]["seen"]), int(m["kpi"]["open"].split()[0])
    assert open_ <= seen, m["kpi"]
    if mode != "dataset":
        assert m["kpi"] == {"seen": "6", "open": "6 of them still open",
                            "tracked": "TCP flows tracked: 14 (8 without ClientHello)"}, m["kpi"]


def test_columns_visible_in_all_modes_and_widths():
    exe = find_chrome()
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tls_demo_ui_", ignore_cleanup_errors=True) as tmp, \
            server(tmp) as (app, url), contextlib.closing(Page(exe, tmp)) as page:
        page.cmd("Page.enable")
        page.cmd("Page.navigate", url=url)
        page.wait("document.readyState === 'complete' && document.getElementById('mode-why') !== null"
                  " && !!document.querySelector('.off-table')")
        for mode in ("live", "pcap", "dataset"):
            page.js(f"postJson('/api/mode', {{mode: {mode!r}}}).then(() => true)")
            text = LONG_SNI
            if mode == "dataset":                       # stand-in label for one replayed flow, in this process only
                text = app.state.demo.source.label_names[14] = LONG_LABEL
            page.wait(f"document.getElementById('mode').textContent === {mode.upper()!r}")
            page.wait(f"[...document.getElementById('flows').tBodies[0].rows].some((r) => "
                      f"r.cells[2].textContent.includes({text!r}) && r.cells[5].textContent.includes('%'))")
            if mode != "dataset":
                page.wait("document.getElementById('k-seen').textContent === '6' && [...document.getElementById('flows')"
                          ".tBodies[0].rows].every((r) => r.cells[5].textContent.includes('%'))"
                          " && document.getElementById('k-prov').textContent.startsWith('1 ')")
            else:
                page.wait("Number(document.getElementById('k-seen').textContent) >= 10")      # counters: once a second
            page.js("fetch('/api/pause', {method: 'POST', headers: {'Content-Type': 'application/json'},"
                    " body: '{\"paused\": true}'}).then(() => true)")
            for width in WIDTHS:
                page.cmd("Emulation.setDeviceMetricsOverride", width=width, height=1100, deviceScaleFactor=1,
                         mobile=False)
                time.sleep(0.5)                         # charts resize
                m = page.js(MEASURE.replace("LONG)", json.dumps(text) + ")"))
                page.screenshot(os.path.join(OUT, f"{mode}_{width}.png"))     # saved before the checks, to look at
                check(m, mode, width)
                w = {h[0]: round(h[2] - h[1]) for h in m["heads"]}
                print(f"    {mode} {width} px: view {m['wrap'][1] - m['wrap'][0]:.0f} px, columns {w}")
    print(f"    screenshots: {OUT}")


def test_theme_param_wins_over_os_setting():
    """/ follows the OS setting, /?theme=... overrides it, and /present loads the demo in the light theme."""
    exe = find_chrome()
    light, dark = "#f4f3f0", "#111110"                   # --surface-0 in style.css
    with tempfile.TemporaryDirectory(prefix="tls_demo_ui_", ignore_cleanup_errors=True) as tmp, \
            server(tmp) as (_, url), contextlib.closing(Page(exe, tmp)) as page:
        page.cmd("Page.enable")
        for os_theme, path, want in (("dark", "", dark), ("light", "", light), ("dark", "?theme=light", light),
                                     ("light", "?theme=dark", dark), ("dark", "?theme=other", dark),
                                     ("dark", "present", light)):
            page.cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": os_theme}])
            page.cmd("Page.navigate", url=url + path)
            win = "document.getElementById('demo').contentWindow" if path == "present" else "window"
            page.wait(f"location.href === {url + path!r} && document.readyState === 'complete'"
                      f" && !!{win}.document.querySelector('.off-table')")
            got = page.js(f"{win}.getComputedStyle({win}.document.documentElement)"
                          ".getPropertyValue('--surface-0').trim()")
            assert got == want, (os_theme, path, got)


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
