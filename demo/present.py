"""
demo/present.py
The /present page: slide PNGs (scripts/export_slides.py) plus one live slide with the demo UI in an iframe.
The folder is read on every request, so a new export needs a page reload, not a server restart.
"""
from __future__ import annotations

import os
import re
from typing import List

SLIDE_NAME = re.compile(r"slide-(\d+)\.png")
EXPORT_CMD = "venv/bin/python scripts/export_slides.py"

LIVE = """<section class="slide live" data-kind="live">
  <header class="live-head">Live demo – 1D-CNN classifying TLS flows</header>
  <iframe id="demo" title="Live demo"></iframe>
</section>"""
MISSING = f"""<section class="slide missing" data-kind="missing">
  <p>No slides found in docs/presentation/slides/.</p>
  <p>Export the deck, then reload this page:</p>
  <p><code>{EXPORT_CMD}</code></p>
</section>"""


def list_slides(slides_dir: str) -> List[str]:
    """slide-NN.png file names in numeric order; [] if the folder is missing."""
    if not os.path.isdir(slides_dir):
        return []
    found = [m for m in map(SLIDE_NAME.fullmatch, os.listdir(slides_dir)) if m]
    return [m.group(0) for m in sorted(found, key=lambda m: int(m.group(1)))]


def render(template_path: str, slides_dir: str, live_after: int) -> str:
    """Page with the live slide after slide `live_after` (0 = first; more than there are slides = last)."""
    parts = []
    for i, name in enumerate(list_slides(slides_dir), 1):
        v = int(os.path.getmtime(os.path.join(slides_dir, name)))      # new export -> new URL, never a cached PNG
        parts.append(f'<section class="slide" data-kind="image"><img src="/present/slides/{name}?v={v}" '
                     f'alt="Slide {i}"></section>')
    parts = parts or [MISSING]
    parts.insert(min(live_after, len(parts)), LIVE)
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read().replace("<!-- SLIDES -->", "\n".join(parts))
