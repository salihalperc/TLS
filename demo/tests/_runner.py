"""Minimal test runner (pytest is not installed in venv/). Works under pytest too."""
import os
import sys
import time
import traceback
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def need(*paths: str) -> None:
    """Skip (never pass) a test whose input file is git-ignored and absent (README "Large files")."""
    missing = [os.path.relpath(p, ROOT) for p in paths if not os.path.exists(p)]
    if missing:
        raise unittest.SkipTest(f"missing (git-ignored, see README 'Large files'): {', '.join(missing)}")


def run(namespace: dict) -> int:
    tests = [(n, f) for n, f in namespace.items() if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f"PASS  {name}  ({time.time() - t:.2f} s)")
        except unittest.SkipTest as e:          # a skipped test is reported, never counted as passed
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed - skipped}/{len(tests)} passed" + (f", {skipped} skipped" if skipped else ""))
    return 1 if failed else 0
