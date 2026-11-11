"""
scripts/build_sni_map.py
Builds artifacts/sni_domains.json for demo/sni_map.py from the dataset's servicemap.csv (CESNET-TLS22, column
"Domains" per service "Tag"). The demo uses it ONLY for the reference label shown next to a prediction.

Run: venv/bin/python scripts/build_sni_map.py
"""
import json
import os
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_servicemap(dataset_dir: str) -> str:
    for root, _, files in os.walk(dataset_dir):
        if "servicemap.csv" in files:
            return os.path.join(root, "servicemap.csv")
    raise FileNotFoundError(f"servicemap.csv not found under {dataset_dir}")


def main() -> int:
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        dataset_dir = os.path.join(ROOT, yaml.safe_load(f)["data"]["dataset_dir"])
    path = find_servicemap(dataset_dir)
    df = pd.read_csv(path)
    with open(os.path.join(ROOT, "artifacts", "label_map.json"), "r", encoding="utf-8") as f:
        classes = {v["service_name"] for v in json.load(f).values()}
    patterns = {}
    for tag, doms in zip(df["Tag"], df["Domains"]):
        if pd.isna(tag) or pd.isna(doms):
            continue
        for d in str(doms).split(","):
            d = d.strip().lower().rstrip(".")
            if not d:
                continue
            if d in patterns and patterns[d] != tag:
                raise ValueError(f"pattern {d!r} listed for {patterns[d]!r} and {tag!r}")
            patterns[d] = str(tag)
    bad = [p for p in patterns if "*" in p and not p.startswith("*.") or p.count("*") > 1]
    if bad:
        raise ValueError(f"unsupported wildcard patterns: {bad}")
    tags = sorted(set(patterns.values()))
    out = {
        "source": os.path.relpath(path, ROOT),
        "built_by": "scripts/build_sni_map.py",
        "n_rows": int(len(df)),
        "n_patterns": len(patterns),
        "n_wildcard": sum(p.startswith("*.") for p in patterns),
        "n_tags": len(tags),
        "tags_not_training_classes": sorted(set(tags) - classes),
        "training_classes_without_domains": sorted(classes - set(tags)),
        "patterns": dict(sorted(patterns.items())),
    }
    dst = os.path.join(ROOT, "artifacts", "sni_domains.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{dst}: {out['n_patterns']} patterns ({out['n_wildcard']} wildcard) for {out['n_tags']} tags; "
          f"tags not training classes: {out['tags_not_training_classes']}; "
          f"classes without domains: {out['training_classes_without_domains']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
