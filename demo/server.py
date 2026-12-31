"""
demo/server.py
FastAPI app: static UI, WebSocket /ws, REST /api/* (docs/demo_design.md section 7).
Modes: DATASET (M2), LIVE (M3), PCAP (M4); switched at run time with POST /api/mode, no restart.

Run:   venv/bin/python -m demo.server            (DATASET; then open http://127.0.0.1:8000)
       venv/bin/python -m demo.server --kind fixture --speed 2
       venv/bin/python -m demo.server --mode pcap [--pcap F.pcap] [--pcap-speed 2|max]
       ./demo/run_demo.sh --iface en0            (LIVE: permission check first, then this server with --mode live)
Refuses to run as root. In LIVE mode the server starts `python -m demo.capture live` as a child (normal user);
only dumpcap touches BPF (ChmodBPF permission, or `sudo -n dumpcap` with --sudo-capture).

Presentation: GET /present[?live_after=6] shows the exported slides with the demo as one more slide (demo/present.py).

REST: GET /api/status[?refresh=true] (refresh re-checks which modes are available), GET /api/metrics,
GET /api/flow/{id}, POST /api/pause {"paused": bool}, POST /api/mode {"mode": "live"|"pcap"|"dataset",
"speed": optional}, POST /api/config {"tau": 0.0..tau_max}.
A mode switch stops the current source (LIVE: SIGTERM to the capture child, which stops dumpcap; the child is reaped
and its reader threads joined), starts a new flow table and pipeline (running KPIs reset) and sends every UI a new
snapshot. tau is a display rule (uncertain = top-1 probability < tau), not a calibrated reject option.
The RF is not used live (M4 scope decision, docs/demo_design.md section 0); the offline panel lists it.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import time
from typing import Callable, Optional, Set, Tuple

import yaml
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from demo import present
from demo.flows import FlowTable
from demo.inference import CnnPredictor
from demo.pipeline import Pipeline
from demo.sources import DatasetSource, LiveSource, PcapSource
from demo.ws_clients import SlowClient, WsClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")
WEB = os.path.join(ROOT, "demo", "web")
SLIDES = os.path.join(ROOT, "docs", "presentation", "slides")
log = logging.getLogger("uvicorn.error")


def offline_metrics() -> dict:
    """Offline results panel: read from results/verified_numbers.json and config.yaml, never typed in."""
    with open(os.path.join(ROOT, "results", "verified_numbers.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)["data"]
    m = v["metrics"]

    def seeds(d, key):
        x = d[key]
        return {"mean": x["mean"], "std": x["std_ddof1"], "n_seeds": x["n_seeds"]}

    return {
        "source": "results/verified_numbers.json",
        "num_classes": v["splits"]["num_classes"],
        "train_period": data_cfg["train_period_name"],
        "val_period": data_cfg["val_period_name"],
        "test_period": data_cfg["test_period_name"],
        "test_flows": v["splits"]["test"],
        "models": [
            {"name": "1D-CNN (PPI)", "shown_live": True,
             "test_macro_f1": seeds(m["cnn"], "test_macro_f1"), "test_accuracy": seeds(m["cnn"], "test_accuracy")},
            {"name": "Random forest (flow stats)", "shown_live": False,
             "test_macro_f1": {"mean": m["rf"]["test_macro_f1"], "std": None, "n_seeds": m["rf"]["n_runs"]},
             "test_accuracy": {"mean": m["rf"]["test_accuracy"], "std": None, "n_seeds": m["rf"]["n_runs"]}},
            {"name": "MLP (flow stats)", "shown_live": False,
             "test_macro_f1": seeds(m["mlp"], "test_macro_f1"), "test_accuracy": seeds(m["mlp"], "test_accuracy")},
            {"name": "MLP ablation (flow stats, CNN training settings; not the main-table MLP)", "shown_live": False,
             "ablation": True,
             "test_macro_f1": seeds(m["mlp_cnnsettings"], "test_macro_f1"),
             "test_accuracy": seeds(m["mlp_cnnsettings"], "test_accuracy")},
        ],
        "demo_model": demo_model(),
        "offline_cpu_ms_per_1k_flows": v["inference_cpu_1k"]["cnn"]["median_ms"],
        "offline_cpu_protocol": v["inference_cpu_1k"]["protocol"],
    }


def demo_model() -> dict:
    """The live model (demo/config.yaml inference.model): tag/seed from its saved config, test metrics from the
    metrics file its training run wrote (results/predictions/<tag>_metrics.json)."""
    import torch
    with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
        model_path = yaml.safe_load(f)["inference"]["model"]
    cfg = torch.load(os.path.join(ROOT, model_path), map_location="cpu")["config"]
    with open(os.path.join(ROOT, "results", "predictions", f"{cfg['tag']}_metrics.json"), "r", encoding="utf-8") as f:
        mj = json.load(f)
    return {"path": model_path, "tag": cfg["tag"], "seed": cfg["seed"], "test_macro_f1": mj["test_macro_f1"],
            "test_accuracy": mj["test_accuracy"], "source": f"results/predictions/{cfg['tag']}_metrics.json"}


MODES = ("live", "pcap", "dataset")


class ModeUnavailable(Exception):
    pass


def parse_speed(v) -> Optional[float]:
    """Replay speed factor; None = "max" (as fast as possible, max_packets_per_tick packets a tick)."""
    if v is None or (isinstance(v, str) and v.strip().lower() == "max"):
        return None
    v = float(v)
    if not v > 0:
        raise ValueError("speed must be > 0 or 'max'")
    return v


def live_availability(cfg: dict, iface: str, sudo: bool) -> Tuple[bool, Optional[str]]:
    """Capture permission check of demo/capture.py (dumpcap -L on the interface); reason = first line of the fix."""
    from demo.capture import bpf_facts, diagnose, find_tool
    try:
        probs = diagnose(bpf_facts(find_tool("dumpcap", cfg["capture"].get("dumpcap")), iface, sudo))
    except Exception as e:                       # dumpcap hangs or fails oddly: unavailable, never a crash
        return False, f"capture check failed: {e}"
    return (not probs), (probs[0] if probs else None)


class DemoState:
    def __init__(self, cfg: dict, kind: Optional[str] = None, speed: Optional[float] = None, mode: str = "dataset",
                 iface: Optional[str] = None, sudo_capture: bool = False, live_cmd=None,
                 pcap_path: Optional[str] = None, pcap_speed=None, live_check: Optional[Callable] = None):
        rp = cfg["dataset"]["replay"]
        pc = cfg.get("pcap", {})
        self.cfg = cfg
        self.kind = kind or rp["kind"]
        self.dataset_speed = float(speed if speed is not None else rp["speed"])
        self.iface = iface or cfg["capture"]["iface"]
        self.sudo_capture = sudo_capture
        self.live_cmd = live_cmd
        p = pcap_path or pc.get("file")
        self.pcap_path = (p if os.path.isabs(p) else os.path.join(ROOT, p)) if p else None
        self.pcap_speed = parse_speed(pcap_speed if pcap_speed is not None else pc.get("speed", 1.0))
        self.max_packets_per_tick = int(pc.get("max_packets_per_tick", 5000))
        self.tau_max = float(cfg["inference"].get("tau_max", 0.9))
        if live_check is None:
            live_check = (lambda: (True, None)) if live_cmd else (lambda: live_availability(cfg, self.iface, sudo_capture))
        self._live_check = live_check
        self.predictor = CnnPredictor(cfg["inference"]["model"], tau=cfg["inference"]["tau"],
                                      threads=cfg["inference"]["threads"])
        log.info("CNN warm-up inference: %.1f ms", self.predictor.warm_up())   # once, before any source starts
        self.clients: Set[WsClient] = set()
        self.clients_dropped = 0        # closed because a send timed out (server.ws_send_timeout_s)
        self.started = time.time()
        self.mode: Optional[str] = None
        self.source = None
        self.pipeline: Optional[Pipeline] = None
        self.switches = 0
        self.availability = {}
        self.refresh_availability()
        self.start_mode(mode)

    # ------------------------------------------------------------------ modes
    def refresh_availability(self, only: Optional[str] = None) -> dict:
        checks = {
            "live": self._live_check,
            "pcap": lambda: PcapSource.availability(self.pcap_path),
            "dataset": lambda: (True, None) if os.path.isfile(os.path.join(ROOT, self.cfg["dataset"]["labels_from"]))
            else (False, f"missing {self.cfg['dataset']['labels_from']}"),
        }
        for m, fn in checks.items():
            if only is None or m == only:
                ok, reason = fn()
                self.availability[m] = {"available": bool(ok), "reason": reason}
        return self.availability

    def _new_source(self, mode: str):
        """Build (not start) the source and its packet stream factory; raises before the old source is touched."""
        rp = self.cfg["dataset"]["replay"]
        if mode == "dataset":
            return DatasetSource(kind=self.kind, seed=rp["seed"])
        if mode == "pcap":
            return PcapSource(self.pcap_path)
        return LiveSource(self.iface, sudo=self.sudo_capture, cmd=self.live_cmd)

    def start_mode(self, mode: str, speed=None) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; one of {MODES}")
        av = self.refresh_availability(only=mode)[mode]
        if not av["available"]:
            raise ModeUnavailable(av["reason"])
        if speed is not None:
            if mode == "pcap":
                self.pcap_speed = parse_speed(speed)
            elif mode == "dataset":
                self.dataset_speed = float(parse_speed(speed) or self.dataset_speed)
        new = self._new_source(mode)          # may raise: the running mode is then left untouched
        self.stop_source()
        rp = self.cfg["dataset"]["replay"]
        self.table = FlowTable.from_config(DEMO_CONFIG)
        if mode == "live":
            self.source = new.start()
            self.speed = 1.0
            self.sim_start = time.time()
            stream = self.source.stream()
        elif mode == "pcap":
            self.source = new
            self.speed = self.pcap_speed
            self.sim_start = self.source.first_ts - 0.001
            stream = self.source.stream()
        else:
            self.source = new
            self.speed = self.dataset_speed
            # Replay clock starts on a whole second (epoch), so dataset payload packets land on whole ms and every
            # ipt_rounding mode reproduces the dataset ipt exactly.
            self.sim_start = float(int(time.time()))
            stream = self.source.stream(start=self.sim_start + 1.0, interval_s=rp["interval_s"],
                                        ack_in_gaps=rp["ack_in_gaps"])
        self.pipeline = Pipeline(self.source, self.predictor, self.table, stream,
                                 max_views=self.cfg["flows"]["max_flows"],
                                 category_window_s=self.cfg["server"]["category_window_s"])
        self.mode = mode
        self.paused = False
        self.wall_start = time.monotonic()
        self.paused_total = 0.0
        self._paused_at: Optional[float] = None
        self._paused_at_epoch: Optional[float] = None
        self._max_now = self.sim_start
        self.mode_started = time.time()
        self.switches += 1

    def stop_source(self) -> None:
        if self.source is not None and hasattr(self.source, "stop"):
            self.source.stop()

    # ------------------------------------------------------------------ clock
    def sim_now(self) -> float:
        if self.mode == "live":          # packet timestamps are wall-clock epoch seconds
            return self._paused_at_epoch if self.paused else time.time()
        if self.mode == "pcap" and self.speed is None:          # "max": a fixed number of packets per tick
            if not self.paused:
                self._max_now = max(self._max_now, self.source.horizon(self.max_packets_per_tick))
            return self._max_now
        wall = (self._paused_at if self.paused else time.monotonic()) - self.wall_start - self.paused_total
        return self.sim_start + wall * self.speed

    def set_paused(self, paused: bool) -> None:
        if paused and not self.paused:
            self._paused_at = time.monotonic()
            self._paused_at_epoch = time.time()
        elif not paused and self.paused:
            self.paused_total += time.monotonic() - self._paused_at
            self._paused_at = None
        self.paused = paused

    def set_tau(self, tau) -> None:
        tau = float(tau)
        if not 0.0 <= tau <= self.tau_max:
            raise ValueError(f"tau must be in [0, {self.tau_max}]")
        self.predictor.tau = tau

    def status(self) -> dict:
        live, pcap = self.mode == "live", self.mode == "pcap"
        src = {"live": "capture", "pcap": os.path.basename(self.pcap_path or ""), "dataset": self.kind}[self.mode]
        st = {"mode": self.mode, "source": src, "interface": self.iface if live else None,
              "bpf_filter": self.cfg["capture"]["bpf_filter"] if live else None,
              "source_error": getattr(self.source, "error", None),
              "packets_received": getattr(self.source, "received", None), "model": self.predictor.model_tag,
              "tau": self.predictor.tau, "tau_max": self.tau_max,
              "speed": "max" if self.speed is None else self.speed, "paused": self.paused,
              "uptime_s": round(time.time() - self.started, 1),
              "mode_uptime_s": round(time.time() - self.mode_started, 1), "mode_switches": self.switches - 1,
              "flows_seen": self.pipeline.n_seen,
              "n_packets": self.table.n_packets, "quiet_trigger_s": self.table.quiet_trigger_s,
              "ipt_rounding": self.table.ipt_rounding, "source_exhausted": self.pipeline.exhausted,
              "modes": self.availability,
              "ws_clients": len(self.clients), "ws_clients_dropped": self.clients_dropped}
        if pcap:
            st["pcap"] = {"file": os.path.relpath(self.pcap_path, ROOT), "packets_total": len(self.source.packets),
                          "packets_replayed": self.source.pos,
                          "replay_time_s": round(max(0.0, min(self.pipeline.now or self.sim_start, self.source.last_ts)
                                                - self.source.first_ts), 1),
                          "duration_s": round(self.source.last_ts - self.source.first_ts, 1)}
        return st

    def snapshot(self) -> dict:
        return {"type": "snapshot", "status": self.status(),
                "flows": self.pipeline.recent(self.cfg["server"]["max_rows"]), "stats": self.pipeline.stats()}

    def new_client(self, ws: WebSocket) -> WsClient:
        sc = self.cfg["server"]
        c = WsClient(ws, self.snapshot, queue_max=sc["ws_queue_max"], send_timeout_s=sc["ws_send_timeout_s"])
        c.push(self.snapshot())
        self.clients.add(c)
        return c

    async def broadcast(self, msgs) -> None:
        """Queue msgs for every client; never waits for a client (demo/ws_clients.py)."""
        step, switches = max(1, self.cfg["server"]["ws_queue_max"] // 2), self.switches
        for i in range(0, len(msgs), step):
            if i:
                await asyncio.sleep(0)          # a burst larger than the queue: let the sender tasks run in between
                if self.switches != switches:   # mode switched meanwhile: the rest belongs to the old source
                    return
            for c in list(self.clients):
                for m in msgs[i:i + step]:
                    c.push(m)

    async def run(self) -> None:
        tick, every = self.cfg["server"]["tick_s"], self.cfg["server"]["stats_every_s"]
        last_stats = 0.0
        while True:
            if not self.paused:
                msgs = self.pipeline.advance(self.sim_now())
                if time.monotonic() - last_stats >= every:
                    msgs.append(dict(self.pipeline.stats(), status=self.status()))
                    last_stats = time.monotonic()
                await self.broadcast(msgs)
            await asyncio.sleep(tick)


def create_app(config_path: str = DEMO_CONFIG, kind: Optional[str] = None, speed: Optional[float] = None,
               autostart: bool = True, mode: str = "dataset", iface: Optional[str] = None,
               sudo_capture: bool = False, live_cmd=None, pcap_path: Optional[str] = None, pcap_speed=None,
               live_check: Optional[Callable] = None, slides_dir: str = SLIDES) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        state = DemoState(cfg, kind=kind, speed=speed, mode=mode, iface=iface, sudo_capture=sudo_capture,
                          live_cmd=live_cmd, pcap_path=pcap_path, pcap_speed=pcap_speed, live_check=live_check)
        app.state.demo = state
        task = asyncio.create_task(state.run()) if autostart else None
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        state.stop_source()

    app = FastAPI(title="TLS service classification demo", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    @app.get("/present", response_class=HTMLResponse)
    def present_page(live_after: int = Query(6, ge=0)):
        return present.render(os.path.join(WEB, "present.html"), slides_dir, live_after)

    @app.get("/present/slides/{name}")
    def slide(name: str):
        if name not in present.list_slides(slides_dir):
            raise HTTPException(404, f"unknown slide {name}")
        return FileResponse(os.path.join(slides_dir, name))

    @app.get("/api/status")
    async def status(refresh: bool = False):
        if refresh:
            app.state.demo.refresh_availability()
        return app.state.demo.status()

    @app.get("/api/metrics")
    def metrics():
        return offline_metrics()

    @app.get("/api/flow/{flow_id}")
    async def flow(flow_id: str):
        d = app.state.demo.pipeline.flow_detail(flow_id)
        if d is None:
            raise HTTPException(404, f"unknown or expired flow {flow_id}")
        return d

    @app.post("/api/pause")
    async def pause(body: dict = Body(...)):
        app.state.demo.set_paused(bool(body.get("paused", True)))
        return app.state.demo.status()

    # async handlers run on the event loop thread, between ticks of DemoState.run(): a switch never races a tick
    @app.post("/api/mode")
    async def set_mode(body: dict = Body(...)):
        state = app.state.demo
        mode = body.get("mode")
        if mode not in MODES:
            raise HTTPException(400, f"mode must be one of {list(MODES)}")
        try:
            state.start_mode(mode, speed=body.get("speed"))
        except ModeUnavailable as e:
            raise HTTPException(409, f"{mode} unavailable: {e}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        await state.broadcast([state.snapshot()])
        return state.status()

    @app.post("/api/config")
    async def set_config(body: dict = Body(...)):
        state = app.state.demo
        if "tau" not in body:
            raise HTTPException(400, "expected {\"tau\": number}")
        try:
            state.set_tau(body["tau"])
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e))
        st = state.status()
        await state.broadcast([{"type": "config", "tau": st["tau"], "status": st}])
        return st

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        state = app.state.demo
        await websocket.accept()
        client = state.new_client(websocket)

        async def receive():
            while True:
                await websocket.receive_text()   # client messages are ignored; notices the disconnect

        tasks = [asyncio.create_task(client.send_loop()), asyncio.create_task(receive())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            state.clients.discard(client)
            for t in tasks:
                t.cancel()
            await asyncio.wait(tasks)       # not gather(): if this handler is cancelled here, the original cancellation passes
        results = [None if t.cancelled() else t.exception() for t in tasks]
        slow = next((r for r in results if isinstance(r, SlowClient)), None)
        if slow:
            state.clients_dropped += 1
            log.warning("WebSocket client %s dropped: %s", websocket.client, slow)
            with contextlib.suppress(Exception):
                await websocket.close(code=1013, reason="client too slow")   # bounded by the library's close timeout
            return
        for r in results:       # a bug must not disappear silently; disconnects are normal
            if r is not None and not isinstance(r, (WebSocketDisconnect, OSError)):
                log.warning("WebSocket client %s ended: %r", websocket.client, r)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(MODES), default="dataset")
    ap.add_argument("--iface", default=None, help="LIVE: capture interface (default: config capture.iface)")
    ap.add_argument("--sudo-capture", action="store_true", help="LIVE: run dumpcap via `sudo -n` (sudo -v first)")
    ap.add_argument("--kind", choices=["stored_test", "fixture"], default=None)
    ap.add_argument("--speed", type=float, default=None, help="DATASET replay speed")
    ap.add_argument("--pcap", default=None, help="PCAP: file to replay (default: config pcap.file)")
    ap.add_argument("--pcap-speed", default=None, help="PCAP: speed factor or 'max' (default: config pcap.speed)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SystemExit("Refusing to run the web server as root. Start it as a normal user; for LIVE mode use "
                         "./demo/run_demo.sh (add --sudo-capture if BPF permission is missing).")
    with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
        scfg = yaml.safe_load(f)["server"]
    import uvicorn
    uvicorn.run(create_app(kind=args.kind, speed=args.speed, mode=args.mode, iface=args.iface,
                           sudo_capture=args.sudo_capture, pcap_path=args.pcap, pcap_speed=args.pcap_speed),
                host=args.host or scfg["host"],
                port=args.port or scfg["port"], log_level="info")


if __name__ == "__main__":
    main()
