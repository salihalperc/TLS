"""
demo/server.py
FastAPI app: static UI, WebSocket /ws, REST /api/* (docs/demo_design.md section 7). Modes: DATASET (M2), LIVE (M3).

Run:   venv/bin/python -m demo.server            (DATASET; then open http://127.0.0.1:8000)
       venv/bin/python -m demo.server --kind fixture --speed 2
       ./demo/run_demo.sh --iface en0            (LIVE: permission check first, then this server with --mode live)
Refuses to run as root. In LIVE mode the server starts `python -m demo.capture live` as a child (normal user);
only dumpcap touches BPF (ChmodBPF permission, or `sudo -n dumpcap` with --sudo-capture). Mode switching without a
restart is M4.

REST (M2): GET /api/status, GET /api/metrics, GET /api/flow/{id}, POST /api/pause {"paused": bool}.
/api/mode and /api/config (tau, RF) follow in M4.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import time
from typing import Optional, Set

import yaml
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from demo.flows import FlowTable
from demo.inference import CnnPredictor
from demo.pipeline import Pipeline
from demo.sources import DatasetSource, LiveSource

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")
WEB = os.path.join(ROOT, "demo", "web")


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


class DemoState:
    def __init__(self, cfg: dict, kind: Optional[str] = None, speed: Optional[float] = None, mode: str = "dataset",
                 iface: Optional[str] = None, sudo_capture: bool = False, live_cmd=None):
        rp = cfg["dataset"]["replay"]
        self.cfg = cfg
        self.mode = mode
        self.kind = kind or rp["kind"]
        self.speed = float(speed if speed is not None else rp["speed"])
        self.predictor = CnnPredictor(cfg["inference"]["model"], tau=cfg["inference"]["tau"],
                                      threads=cfg["inference"]["threads"])
        self.table = FlowTable.from_config(DEMO_CONFIG)
        if mode == "live":
            self.iface = iface or cfg["capture"]["iface"]
            self.source = LiveSource(self.iface, sudo=sudo_capture, cmd=live_cmd).start()
            self.speed = 1.0
            self.sim_start = time.time()
            stream = self.source.stream()
        elif mode == "dataset":
            self.iface = None
            self.source = DatasetSource(kind=self.kind, seed=rp["seed"])
            # Replay clock starts on a whole second (epoch), so dataset payload packets land on whole ms and every
            # ipt_rounding mode reproduces the dataset ipt exactly.
            self.sim_start = float(int(time.time()))
            stream = self.source.stream(start=self.sim_start + 1.0, interval_s=rp["interval_s"],
                                        ack_in_gaps=rp["ack_in_gaps"])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        self.pipeline = Pipeline(self.source, self.predictor, self.table, stream,
                                 max_views=cfg["flows"]["max_flows"],
                                 category_window_s=cfg["server"]["category_window_s"])
        self.clients: Set[WebSocket] = set()
        self.paused = False
        self.wall_start = time.monotonic()
        self.paused_total = 0.0
        self._paused_at: Optional[float] = None
        self._paused_at_epoch: Optional[float] = None
        self.started = time.time()

    def sim_now(self) -> float:
        if self.mode == "live":          # packet timestamps are wall-clock epoch seconds
            return self._paused_at_epoch if self.paused else time.time()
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

    def status(self) -> dict:
        live = self.mode == "live"
        return {"mode": self.mode, "source": "capture" if live else self.kind, "interface": self.iface,
                "bpf_filter": self.cfg["capture"]["bpf_filter"] if live else None,
                "source_error": getattr(self.source, "error", None),
                "packets_received": getattr(self.source, "received", None), "model": self.predictor.model_tag,
                "tau": self.predictor.tau, "rf_enabled": False, "speed": self.speed, "paused": self.paused,
                "uptime_s": round(time.time() - self.started, 1), "flows_seen": self.pipeline.n_seen,
                "n_packets": self.table.n_packets, "quiet_trigger_s": self.table.quiet_trigger_s,
                "ipt_rounding": self.table.ipt_rounding, "source_exhausted": self.pipeline.exhausted}

    async def broadcast(self, msgs) -> None:
        if not msgs or not self.clients:
            return
        dead = []
        for ws in list(self.clients):
            try:
                for m in msgs:
                    await ws.send_json(m)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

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
               sudo_capture: bool = False, live_cmd=None) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        state = DemoState(cfg, kind=kind, speed=speed, mode=mode, iface=iface, sudo_capture=sudo_capture,
                          live_cmd=live_cmd)
        app.state.demo = state
        task = asyncio.create_task(state.run()) if autostart else None
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if hasattr(state.source, "stop"):
            state.source.stop()

    app = FastAPI(title="TLS service classification demo", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    @app.get("/api/status")
    def status():
        return app.state.demo.status()

    @app.get("/api/metrics")
    def metrics():
        return offline_metrics()

    @app.get("/api/flow/{flow_id}")
    def flow(flow_id: str):
        d = app.state.demo.pipeline.flow_detail(flow_id)
        if d is None:
            raise HTTPException(404, f"unknown or expired flow {flow_id}")
        return d

    @app.post("/api/pause")
    def pause(body: dict = Body(...)):
        app.state.demo.set_paused(bool(body.get("paused", True)))
        return app.state.demo.status()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        state = app.state.demo
        await websocket.accept()
        await websocket.send_json({"type": "snapshot", "status": state.status(),
                                   "flows": state.pipeline.recent(cfg["server"]["max_rows"]),
                                   "stats": state.pipeline.stats()})
        state.clients.add(websocket)
        try:
            while True:
                await websocket.receive_text()   # client messages are ignored; keeps the socket open
        except WebSocketDisconnect:
            pass
        finally:
            state.clients.discard(websocket)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["dataset", "live"], default="dataset")
    ap.add_argument("--iface", default=None, help="LIVE: capture interface (default: config capture.iface)")
    ap.add_argument("--sudo-capture", action="store_true", help="LIVE: run dumpcap via `sudo -n` (sudo -v first)")
    ap.add_argument("--kind", choices=["stored_test", "fixture"], default=None)
    ap.add_argument("--speed", type=float, default=None)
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
                           sudo_capture=args.sudo_capture), host=args.host or scfg["host"],
                port=args.port or scfg["port"], log_level="info")


if __name__ == "__main__":
    main()
