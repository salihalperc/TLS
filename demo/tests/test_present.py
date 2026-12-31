"""demo/tests/test_present.py: the /present page: number and order of slides, position of the live slide, slide files,
message without exported slides. Keyboard, focus and iframe behaviour are checked by hand (README "Live demo").
Run: venv/bin/python demo/tests/test_present.py"""
import contextlib
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import run  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from demo.present import EXPORT_CMD  # noqa: E402
from demo.server import SLIDES, create_app  # noqa: E402

DECK_SLIDES = 7


@contextlib.contextmanager
def client(slides_dir):
    with TestClient(create_app(kind="fixture", autostart=False, slides_dir=slides_dir)) as c:
        yield c


@contextlib.contextmanager
def fake_slides(n):
    with tempfile.TemporaryDirectory(prefix="tls_demo_slides_") as d:
        for i in range(1, n + 1):
            with open(os.path.join(d, f"slide-{i:02d}.png"), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n" + bytes([i]))
        yield d


def kinds(c, query=""):
    r = c.get("/present" + query)
    assert r.status_code == 200, r.text
    return re.findall(r'<section class="slide[^"]*" data-kind="(\w+)"', r.text), r.text


def test_seven_slides_plus_live():
    with fake_slides(DECK_SLIDES) as d, client(d) as c:
        open(os.path.join(d, "notes.png"), "wb").close()          # not a slide
        k, page = kinds(c)
        assert k == ["image"] * 6 + ["live"] + ["image"], k
        assert page.count("<iframe") == 1 and "Live demo – 1D-CNN classifying TLS flows" in page
        srcs = re.findall(r'<img src="([^"]+)"', page)
        assert [os.path.basename(s.split("?")[0]) for s in srcs] == [f"slide-{i:02d}.png" for i in range(1, 8)]
        for i, s in enumerate(srcs, 1):
            r = c.get(s)
            assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[-1] == i
        for name in ("notes.png", "slide-99.png", "..%2Fdeck.pdf"):
            assert c.get(f"/present/slides/{name}").status_code == 404, name
        for asset in re.findall(r'(?:src|href)="(/static/[^"]+)"', page):
            assert c.get(asset).status_code == 200, asset
        assert "http://" not in page and "https://" not in page   # offline


def test_live_after_edge_cases():
    with fake_slides(DECK_SLIDES) as d, client(d) as c:
        for q, pos in ((0, 0), (1, 1), (7, 7), (99, 7)):          # 0 = first; past the end = last
            k, _ = kinds(c, f"?live_after={q}")
            assert len(k) == DECK_SLIDES + 1 and k.count("live") == 1 and k.index("live") == pos, (q, k)
        for bad in ("-1", "x", ""):
            assert c.get(f"/present?live_after={bad}").status_code == 422, bad


def test_slides_in_numeric_order():
    with fake_slides(2) as d, client(d) as c:
        os.rename(os.path.join(d, "slide-02.png"), os.path.join(d, "slide-100.png"))
        open(os.path.join(d, "slide-11.png"), "wb").close()
        assert re.findall(r"slides/slide-(\d+)", kinds(c)[1]) == ["01", "11", "100"]


def test_message_without_slides():
    with tempfile.TemporaryDirectory(prefix="tls_demo_slides_") as d:
        for folder in (d, os.path.join(d, "missing")):
            with client(folder) as c:
                k, page = kinds(c)
                assert k == ["missing", "live"] and EXPORT_CMD in page, k


def test_exported_deck():
    """The real export: one 1920x1080 PNG per deck page."""
    if not os.path.exists(os.path.join(SLIDES, "slide-01.png")):
        raise unittest.SkipTest(f"deck not exported yet; run: {EXPORT_CMD}")
    with client(SLIDES) as c:
        k, page = kinds(c)
        assert len(k) == DECK_SLIDES + 1 and k[6] == "live", k
        for s in re.findall(r'<img src="([^"]+)"', page):
            png = c.get(s).content
            size = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
            assert png[:8] == b"\x89PNG\r\n\x1a\n" and size == (1920, 1080), (s, size)


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
