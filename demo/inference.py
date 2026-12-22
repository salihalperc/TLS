"""
demo/inference.py
CNN inference for the demo (docs/demo_design.md section 6): load once, CPU, eval(), no_grad(), batched.

predict(records) -> one Prediction per FlowRecord: top-3 services with softmax probabilities, category of the top-1
service (artifacts/label_map.json lookup, not a second model), uncertain = top-1 probability < tau (a display rule,
not a calibrated reject option), and the measured wall-clock time of the batch (feature building + forward pass).
The RF is not used live (M4 scope decision, docs/demo_design.md section 0).
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from demo import features   # puts src/ on sys.path
from demo.flows import FlowRecord
from demo.sources import load_label_map
from models import PacketCNN1D  # noqa: E402  (src/models.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Prediction:
    top3: List[Tuple[str, float]]
    category: Optional[str]
    uncertain: bool
    latency_ms: float        # wall time of the whole batch this flow was predicted in
    batch_size: int

    @property
    def top1(self) -> str:
        return self.top3[0][0]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["top3"] = [[n, round(p, 4)] for n, p in self.top3]
        d["latency_ms"] = round(self.latency_ms, 2)
        return d


class CnnPredictor:
    def __init__(self, model_path: str = "models/cnn.pt", tau: float = 0.5, threads: Optional[int] = None):
        if threads:
            torch.set_num_threads(threads)
        ck = torch.load(os.path.join(ROOT, model_path), map_location="cpu")
        cfg = ck["config"]
        self.net = PacketCNN1D(in_channels=cfg["in_channels"], num_classes=cfg["num_classes"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.model_tag = cfg.get("tag", os.path.basename(model_path))
        lm = load_label_map()
        if len(lm) != cfg["num_classes"]:
            raise ValueError(f"label_map has {len(lm)} classes, model has {cfg['num_classes']}")
        self.names = [lm[str(i)]["service_name"] for i in range(len(lm))]
        self.category_of = {lm[str(i)]["service_name"]: lm[str(i)].get("category_name") for i in range(len(lm))}
        self.tau = tau

    def warm_up(self) -> float:
        """One forward pass on a zero tensor, result discarded, so the first real flow does not pay the one-time
        set-up cost of torch. Returns the wall time in ms; not part of any latency shown in the UI."""
        t0 = time.perf_counter()
        with torch.no_grad():
            torch.softmax(self.net(torch.zeros(1, 3, features.SEQ_LEN)), dim=1).topk(3, dim=1)
        return (time.perf_counter() - t0) * 1000.0

    def predict(self, records: Sequence[FlowRecord]) -> List[Prediction]:
        if not records:
            return []
        t0 = time.perf_counter()
        X = torch.from_numpy(features.cnn_input(records))
        with torch.no_grad():
            probs = torch.softmax(self.net(X), dim=1)
        p3, i3 = probs.topk(3, dim=1)
        ms = (time.perf_counter() - t0) * 1000.0
        out = []
        for ps, ix in zip(p3.tolist(), i3.tolist()):
            top3 = [(self.names[i], float(p)) for p, i in zip(ps, ix)]
            out.append(Prediction(top3=top3, category=self.category_of[top3[0][0]], uncertain=top3[0][1] < self.tau,
                                  latency_ms=ms, batch_size=len(records)))
        return out
