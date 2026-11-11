"""demo/tests/test_inference.py: CnnPredictor output format, labels, uncertain rule, and agreement with the saved
test predictions of the same checkpoint. Run: venv/bin/python demo/tests/test_inference.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, need, run  # noqa: E402
from demo.inference import CnnPredictor  # noqa: E402
from demo.sources import DatasetSource, load_label_map  # noqa: E402

_c = {}


def pred():
    if "p" not in _c:
        _c["p"] = CnnPredictor(tau=0.5)
    return _c["p"]


def test_fixture_predictions_match_saved_predictions():
    s = DatasetSource(kind="fixture")
    out = pred().predict([r for _, r in s.records()])
    need(os.path.join(ROOT, f"results/predictions/{pred().model_tag}_preds.npz"))
    saved = np.load(os.path.join(ROOT, f"results/predictions/{pred().model_tag}_preds.npz"))["y_test_pred"]
    names = [load_label_map()[str(i)]["service_name"] for i in saved[s.stored_test_index]]
    agree = float(np.mean([o.top1 == n for o, n in zip(out, names)]))
    print(f"    top-1 agreement with saved {pred().model_tag} predictions: {agree:.4f} (n={len(out)}); "
          f"batch latency {out[0].latency_ms:.1f} ms for {out[0].batch_size} flows")
    assert agree == 1.0


def test_output_format_and_uncertain_rule():
    s = DatasetSource(kind="fixture", limit=50)
    out = pred().predict([s.record(i) for i in range(len(s))])
    lm = load_label_map()
    cat = {v["service_name"]: v["category_name"] for v in lm.values()}
    for o in out:
        ps = [p for _, p in o.top3]
        assert len(o.top3) == 3 and ps == sorted(ps, reverse=True) and 0 < sum(ps) <= 1 + 1e-6
        assert o.category == cat[o.top1]
        assert o.uncertain == (ps[0] < 0.5)
        d = o.to_dict()
        assert set(d) == {"top3", "category", "uncertain", "latency_ms", "batch_size"}
    assert pred().predict([]) == []


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
