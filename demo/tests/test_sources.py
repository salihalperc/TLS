"""demo/tests/test_sources.py: DatasetSource kinds and the lazy packet stream.
Run: venv/bin/python demo/tests/test_sources.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, run  # noqa: E402
from demo import features  # noqa: E402
from demo.sources import DatasetSource  # noqa: E402
from preprocess import build_cnn_tensor  # noqa: E402


def test_stored_test_inversion_rebuilds_every_stored_tensor_exactly():
    s = DatasetSource(kind="stored_test", seed=0)
    Xp = np.load(os.path.join(ROOT, "results/processed/test_data.npz"))["X_ppi"][s.stored_test_index]
    X = build_cnn_tensor(list(s.raw_ppi), ppi_config_path=features.PPI_CONFIG_PATH)
    d = float(np.abs(X - Xp).max())
    print(f"    stored_test: n={len(s)}, max |rebuilt - stored X_ppi| = {d:.3g}")
    assert len(s) == 200000 and d == 0.0
    assert sorted(s.stored_test_index.tolist()) == list(range(200000))     # a permutation


def test_stream_equals_materialised_packets_and_is_time_ordered():
    s = DatasetSource(kind="fixture", limit=60)
    a = list(s.packets(start=1000.0, stagger_s=0.5))
    b = list(s.stream(start=1000.0, interval_s=0.5))
    assert len(a) == len(b) and all(x.ts <= y.ts for x, y in zip(b, b[1:]))
    assert sorted((p.ts, p.src, p.sport, p.payload_len) for p in a) == sorted((p.ts, p.src, p.sport, p.payload_len) for p in b)


def test_synthetic_addresses_roundtrip_to_labels():
    s = DatasetSource(kind="stored_test", limit=70000)
    for i in (0, 255, 256, 65535, 65536, 69999):
        client, _ = s.endpoints(i)
        assert s.index_of_client(client) == i


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
