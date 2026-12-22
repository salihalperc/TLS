"""
demo/pipeline.py
Source -> FlowTable -> CnnPredictor -> UI messages, driven by a clock (docs/demo_design.md sections 3, 6, 7).
No I/O and no asyncio here, so the whole path is testable with a simulated clock; demo/server.py calls advance()
every tick and broadcasts what it returns.

Message types:
  flow_update  per changed flow. state: collecting | provisional | classified | ended.
               cnn.final = False for a provisional prediction (< n_packets payload packets, quiet trigger);
               it becomes final at n_packets payload packets or at flow end (FIN/RST/timeout).
  stats        flows_seen = TLS flows (ClientHello captured) since the mode started; open_tls_flows = those of them not
               ended yet; open_flows = every TCP flow in the flow table, also those without a ClientHello (connection
               older than the capture, or late packets after FIN/RST), which are never shown or classified. So
               open_flows can exceed flows_seen; open_tls_flows cannot.
               The other counters are over FINAL predictions only: running top-1 / top-3 accuracy vs the reference label,
               per-category counts over the last category_window_s. mean_latency_ms is the exception: running mean of
               the batch latency over all inference batches (provisional predictions included), each batch counted
               once whatever its size; latency_batches = number of batches.
The reference label (DATASET mode: the dataset's true label) comes from source.label_for(FlowMeta); it never
passes through the feature builder.
The RF is not part of the live path (M4 scope decision, docs/demo_design.md section 0): no `rf` field.
"""
from __future__ import annotations

import collections
import datetime as dt
from typing import Dict, List, Optional

from demo.flows import Flow, FlowTable, flow_key

DATASET_SERVER = "n/a (dataset)"   # the dataset has no server addresses; the replay's are synthetic (demo/sources.py)
IDLE = object()   # a source stream yields IDLE when no packet is available yet (live capture); None = exhausted


class Pipeline:
    def __init__(self, source, predictor, table: FlowTable, stream, *, max_views: int = 2000,
                 category_window_s: float = 300.0):
        self.source = source
        self.predictor = predictor
        self.table = table
        self._stream = stream
        self._next = IDLE        # fetched lazily: a live stream must not be read before the first tick
        self.max_views = max_views
        self.category_window_s = category_window_s
        self.views: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
        self.flows: Dict[str, Flow] = {}
        self.final_log = collections.deque()           # (sim time, category) of final predictions
        self.n_seen = self.n_final = self.n_provisional_preds = 0
        self.n_comparable = self.n_match = self.n_top3 = 0
        self.latency_sum = 0.0
        self.n_latency = 0
        self.now: Optional[float] = None

    @property
    def exhausted(self) -> bool:
        return self._next is None and not self.table.flows

    # ------------------------------------------------------------------ main step
    def advance(self, now: float) -> List[dict]:
        self.now = now
        changed: Dict[str, Flow] = {}
        to_predict: Dict[str, tuple] = {}

        def handle(events):
            for e in events:
                fid = e.flow.meta.flow_id
                changed[fid] = e.flow
                if e.kind in ("provisional", "ready"):
                    to_predict[fid] = (e.flow, e.kind == "ready")

        while True:
            if self._next is IDLE:
                self._next = next(self._stream, None)
            if self._next is None or self._next is IDLE or self._next.ts > now:
                break
            p = self._next
            handle(self.table.add_packet(p))
            f = self.table.flows.get(flow_key(p))
            if f is not None:
                changed[f.meta.flow_id] = f
            self._next = IDLE
        handle(self.table.expire(now))
        if self._next is None:                 # source finished: end what is left
            handle(self.table.flush())

        items = list(to_predict.values())
        preds = self.predictor.predict([f.record for f, _ in items])
        if preds:                              # every flow of a batch carries the same batch wall time
            self.latency_sum += preds[0].latency_ms
            self.n_latency += 1
        for (f, final), pred in zip(items, preds):
            self._apply_prediction(f, final, pred)

        msgs = []
        for fid, f in changed.items():
            if not f.meta.has_client_hello:    # not a TLS flow (yet): not shown
                continue
            msgs.append(self._update_view(f))
        return msgs

    # ------------------------------------------------------------------ helpers
    def _apply_prediction(self, f: Flow, final: bool, pred) -> None:
        fid = f.meta.flow_id
        view = self._view(f)
        ref = view["reference_label"]
        view["cnn"] = dict(pred.to_dict(), final=final, n_payload_packets=f.record.ppi_len)
        view["match"] = None if ref is None else (pred.top1 == ref)
        if not final:
            self.n_provisional_preds += 1
            return
        self.n_final += 1
        self.final_log.append((self.now, pred.category or "unknown"))
        if ref is not None:
            self.n_comparable += 1
            self.n_match += int(pred.top1 == ref)
            self.n_top3 += int(ref in [n for n, _ in pred.top3])

    def _view(self, f: Flow) -> dict:
        fid = f.meta.flow_id
        v = self.views.get(fid)
        if v is not None and v["reference_sni"] is None and f.meta.reference_sni:
            v["reference_sni"] = f.meta.reference_sni           # SNI completed by a later ClientHello segment
            v["reference_label"] = self.source.label_for(f.meta)
        if v is None:
            self.n_seen += 1
            m = f.meta
            v = {"type": "flow_update", "flow_id": fid,
                 "first_seen": dt.datetime.fromtimestamp(m.first_seen, dt.timezone.utc).isoformat(timespec="milliseconds"),
                 "first_seen_s": m.first_seen,
                 "server": DATASET_SERVER if self.source.mode == "dataset" else f"{m.server[0]}:{m.server[1]}",
                 "reference_sni": m.reference_sni,
                 "reference_label": self.source.label_for(m),
                 "reference_kind": "dataset_label" if self.source.mode == "dataset" else "sni",
                 "cnn": None, "match": None}
            self.views[fid] = v
            self.flows[fid] = f
            while len(self.views) > self.max_views:
                old, _ = self.views.popitem(last=False)
                self.flows.pop(old, None)
        return v

    def _update_view(self, f: Flow) -> dict:
        v = self._view(f)
        v["n_payload_packets"] = f.record.ppi_len
        v["n_target"] = self.table.n_packets
        v["state"] = f.meta.state
        v["end_reason"] = f.meta.end_reason
        return dict(v)

    def flow_detail(self, fid: str) -> Optional[dict]:
        f = self.flows.get(fid)
        if f is None:
            return None
        r = f.record
        return dict(self.views[fid], n_payload_packets=r.ppi_len, state=f.meta.state,
                    ppi={"ipt_ms": r.ipt_ms, "directions": r.directions, "sizes": r.sizes})

    def recent(self, n: int) -> List[dict]:
        return [dict(v) for v in list(self.views.values())[-n:]]

    def stats(self) -> dict:
        while self.final_log and self.now is not None and self.final_log[0][0] < self.now - self.category_window_s:
            self.final_log.popleft()
        cats = collections.Counter(c for _, c in self.final_log)
        acc = self.n_match / self.n_comparable if self.n_comparable else None
        top3 = self.n_top3 / self.n_comparable if self.n_comparable else None
        return {"type": "stats", "flows_seen": self.n_seen, "flows_classified": self.n_final,
                "provisional_predictions": self.n_provisional_preds,
                "matched": self.n_match, "comparable": self.n_comparable, "running_accuracy": acc,
                "top3_matched": self.n_top3, "running_top3_accuracy": top3,
                "category_counts": dict(cats.most_common()), "category_window_s": self.category_window_s,
                "mean_latency_ms": (self.latency_sum / self.n_latency) if self.n_latency else None,
                "latency_batches": self.n_latency,
                "open_flows": len(self.table.flows),
                "open_tls_flows": sum(f.meta.has_client_hello for f in self.table.flows.values())}
