"""demo/tests/test_tls_sni.py: ClientHello SNI parser (demo/tls_sni.py) and SNI -> training class map
(demo/sni_map.py, artifacts/sni_domains.json). Reference label only. Run: venv/bin/python demo/tests/test_tls_sni.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pcapgen import client_hello  # noqa: E402
from _runner import ROOT, run  # noqa: E402
from demo.sni_map import SniMap  # noqa: E402
from demo.tls_sni import client_hello_length, looks_like_client_hello, parse_client_hello  # noqa: E402


def test_single_record_hello():
    ch = client_hello("WWW.YouTube.com.")
    assert looks_like_client_hello(ch)
    info = parse_client_hello(ch)
    assert info.status == "ok" and info.sni == "www.youtube.com" and not info.ech
    assert client_hello_length(ch) == len(ch)


def test_split_hello_needs_all_segments():
    ch = client_hello("github.com", pad_to=1800)
    assert len(ch) > 1448
    assert parse_client_hello(ch[:1448]).status == "need_more"
    assert client_hello_length(ch[:1448]) is None
    assert parse_client_hello(ch).sni == "github.com"


def test_hello_fragmented_over_two_records():
    ch = client_hello("a.example", pad_to=600)
    hs = ch[5:]
    two = b"\x16\x03\x01" + (300).to_bytes(2, "big") + hs[:300] + b"\x16\x03\x01" + \
        (len(hs) - 300).to_bytes(2, "big") + hs[300:]
    assert parse_client_hello(two).sni == "a.example"
    assert parse_client_hello(two[:310]).status == "need_more"
    assert client_hello_length(two + b"tail") == len(two)


def test_no_sni_ech_trailing_and_invalid():
    assert parse_client_hello(client_hello(None)).status == "ok"
    assert parse_client_hello(client_hello(None)).sni is None
    e = parse_client_hello(client_hello("cloudflare-ech.com", ech=True))
    assert e.ech and e.sni == "cloudflare-ech.com"           # outer public name only
    ch = client_hello("x.example", early_data=b"EARLY")
    assert client_hello_length(ch) == len(ch) - 5 and parse_client_hello(ch).sni == "x.example"
    server_hello = b"\x16\x03\x03\x00\x30\x02" + bytes(47)
    assert not looks_like_client_hello(server_hello)
    assert parse_client_hello(server_hello).status == "invalid"
    assert parse_client_hello(b"\x17\x03\x03\x00\x10" + bytes(16)).status == "invalid"
    bad = bytearray(client_hello("y.example"))
    bad[-1:] = b""                                          # handshake shorter than its length field
    assert parse_client_hello(bytes(bad)).status == "need_more"


def test_sni_map_rules():
    m = SniMap()
    assert m.label("www.google.com") == "google-www"          # exact pattern
    assert m.label("rr3---sn-abc.googlevideo.com") == "youtube"  # wildcard
    assert m.label("WWW.YOUTUBE.COM.") == "youtube"           # case + trailing dot
    assert m.label("github.com") == "github"                  # apex of *.github.com (config: included)
    assert SniMap(wildcard_includes_apex=False).label("github.com") is None
    assert m.label("google.com") is None and m.label(None) is None and m.label("") is None
    assert m.label("nothing.invalid") is None


def test_most_specific_pattern_wins():
    m = SniMap()
    pairs = [(a, b) for a in m.wild for b in m.wild if a != b and a.endswith("." + b) and m.wild[a] != m.wild[b]]
    print(f"    nested wildcard pairs with different tags: {len(pairs)}")
    for a, b in pairs:                       # e.g. a = video.google.com inside b = google.com
        assert m.lookup("x." + a) == m.wild[a], (a, b)
        assert m.lookup("x.other." + b) == m.wild[b], (a, b)


def test_non_training_tags_give_no_label():
    data = json.load(open(os.path.join(ROOT, "artifacts", "sni_domains.json")))
    m = SniMap()
    assert data["training_classes_without_domains"] == []
    for tag in data["tags_not_training_classes"]:
        pat = next(p for p, t in data["patterns"].items() if t == tag)
        host = "x." + pat[2:] if pat.startswith("*.") else pat
        assert m.lookup(host) == tag and m.label(host) is None, tag
    print(f"    servicemap tags that are not training classes: {data['tags_not_training_classes']}")


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
