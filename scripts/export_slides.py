"""
scripts/export_slides.py
Converts docs/presentation/deck.pdf to docs/presentation/slides/slide-01.png, slide-02.png, ... (1920x1080) for the
/present page of the demo server (demo/present.py). The deck pages must be 16:9: every page is scaled to 1920x1080.

Uses poppler's pdftoppm (macOS: brew install poppler). Without it, PyMuPDF is used if it happens to be installed.
The old slide-*.png files are replaced only after the whole deck was converted.

Run: venv/bin/python scripts/export_slides.py [--pdf F.pdf] [--out DIR]
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDTH, HEIGHT = 1920, 1080


def with_pdftoppm(exe: str, pdf: str, tmp: str) -> None:
    subprocess.run([exe, "-png", "-scale-to-x", str(WIDTH), "-scale-to-y", str(HEIGHT), pdf,
                    os.path.join(tmp, "page")], check=True)


def with_pymupdf(pdf: str, tmp: str) -> None:
    try:
        import pymupdf  # optional, not in requirements-demo.txt
    except ImportError:
        raise SystemExit("pdftoppm not found and PyMuPDF is not installed. Install poppler:  brew install poppler")
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, 1):
            m = pymupdf.Matrix(WIDTH / page.rect.width, HEIGHT / page.rect.height)
            page.get_pixmap(matrix=m, alpha=False).save(os.path.join(tmp, f"page-{i}.png"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default=os.path.join(ROOT, "docs", "presentation", "deck.pdf"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "presentation", "slides"))
    args = ap.parse_args()
    if not os.path.isfile(args.pdf):
        raise SystemExit(f"deck not found: {args.pdf}")
    exe = shutil.which("pdftoppm")
    with tempfile.TemporaryDirectory(prefix="tls_slides_") as tmp:
        if exe:
            with_pdftoppm(exe, args.pdf, tmp)
        else:
            with_pymupdf(args.pdf, tmp)
        pages = sorted(glob.glob(os.path.join(tmp, "page-*.png")),
                       key=lambda p: int(re.search(r"(\d+)\.png$", p).group(1)))
        if not pages:
            raise SystemExit(f"no pages converted from {args.pdf}")
        os.makedirs(args.out, exist_ok=True)
        for old in glob.glob(os.path.join(args.out, "slide-*.png")):
            os.remove(old)
        total = 0
        for i, p in enumerate(pages, 1):
            total += os.path.getsize(p)
            shutil.move(p, os.path.join(args.out, f"slide-{i:02d}.png"))
    print(f"{len(pages)} slides, {total / 1e6:.2f} MB, {'pdftoppm' if exe else 'PyMuPDF'} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
