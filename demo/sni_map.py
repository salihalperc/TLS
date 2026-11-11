"""
demo/sni_map.py
SNI -> training class, for the REFERENCE label only (docs/demo_design.md section 7). Never a model input.

Patterns come from the dataset's servicemap.csv via scripts/build_sni_map.py -> artifacts/sni_domains.json:
exact names ("www.google.com") and wildcards ("*.youtube.com"). Matching rules (our choice; CESNET's exact labelling
rule is not published):
  - names are compared lower-case, trailing dot removed
  - an exact pattern wins over any wildcard; otherwise the most specific (longest) wildcard wins
  - "*.d" matches every proper subdomain of d; it also matches d itself when wildcard_includes_apex is true
    (config sni_map.wildcard_includes_apex), e.g. "*.github.com" -> "github.com"
lookup() returns the servicemap tag; label() returns it only if the tag is one of the 183 training classes
(servicemap tags removed from training, e.g. by the <500-flow rule, give None = "no matching class").
"""
from __future__ import annotations

import json
import os
from typing import Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")


class SniMap:
    def __init__(self, domains_path: Optional[str] = None, wildcard_includes_apex: Optional[bool] = None):
        with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["sni_map"]
        with open(os.path.join(ROOT, domains_path or cfg["domains"]), "r", encoding="utf-8") as f:
            data = json.load(f)
        self.apex = cfg["wildcard_includes_apex"] if wildcard_includes_apex is None else wildcard_includes_apex
        self.exact = {p: t for p, t in data["patterns"].items() if not p.startswith("*.")}
        self.wild = {p[2:]: t for p, t in data["patterns"].items() if p.startswith("*.")}
        with open(os.path.join(ROOT, "artifacts", "label_map.json"), "r", encoding="utf-8") as f:
            self.classes = {v["service_name"] for v in json.load(f).values()}

    def lookup(self, sni: Optional[str]) -> Optional[str]:
        if not sni:
            return None
        name = sni.strip().lower().rstrip(".")
        if name in self.exact:
            return self.exact[name]
        labels = name.split(".")
        for i in range(len(labels)):              # longest suffix first = most specific wildcard
            suffix = ".".join(labels[i:])
            if suffix in self.wild and (i > 0 or self.apex):
                return self.wild[suffix]
        return None

    def label(self, sni: Optional[str]) -> Optional[str]:
        tag = self.lookup(sni)
        return tag if tag in self.classes else None
