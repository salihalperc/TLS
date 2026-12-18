"""
demo/capture.py
Live capture for the demo (docs/demo_design.md sections 3-4, 11). Process chain:

    dumpcap (BPF access via ChmodBPF, or `sudo -n dumpcap` with --sudo)    the ONLY privileged process
      | classic pcap on a pipe (-F pcap -w -), BPF filter "tcp port 443", kernel snaplen = capture.snaplen, no promisc
    python -m demo.capture live      (normal user)                         payload bytes exist only here, in memory
      | JSON lines, one Packet (demo/flows.py) per TCP packet: timestamps, addresses, ports, flags, lengths, SNI
    demo.server LiveSource           (normal user, never root)

Why the kernel snaplen is not 128: a snaplen is one number for all packets, and the SNI can sit anywhere in a
~1.8 kB ClientHello (Chrome permutes extensions; en0 has TSO, so an outgoing ClientHello can be one >1500-byte
frame). So the kernel snaplen must cover a ClientHello, and Extractor cuts every other packet down to its
link + IP + TCP headers as soon as it is read. Bytes after the end of the ClientHello (e.g. TLS 0-RTT early data in
the same segment) are cut too.

Nothing is written to disk in `live`. `record` writes a pcap whose frames are trimmed the same way BEFORE writing
(headers + ClientHello only; orig_len kept, so tshark still computes tcp.len from the IP header).

Commands:
  python -m demo.capture check  --iface en0 [--sudo]          permission check; prints the exact fix; exit 0/2
  python -m demo.capture live   --iface en0 [--sudo]          JSON lines on stdout (used by the server)
  python -m demo.capture record --iface en0 --out F.pcap --duration 60 [--sudo]
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import grp
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import BinaryIO, Iterable, Iterator, List, Optional, Tuple

import yaml

from demo.flows import Packet
from demo.pcapio import (DLT_RAW_ALT, DLT_RAW_BSD, LINKTYPE_ETHERNET, LINKTYPE_LOOP, LINKTYPE_NULL, LINKTYPE_RAW,
                         Frame, PcapWriter, read_frames)
from demo.tls_sni import client_hello_length, looks_like_client_hello, parse_client_hello

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")
WIRESHARK_BIN = "/Applications/Wireshark.app/Contents/MacOS"
CHMODBPF_PLIST = "/Library/LaunchDaemons/org.wireshark.ChmodBPF.plist"
CHMODBPF_PKG = "/Applications/Wireshark.app/Contents/Resources/Extras/Install ChmodBPF.pkg"


def load_capture_config() -> dict:
    with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["capture"]


def find_tool(name: str, configured: Optional[str] = None) -> Optional[str]:
    """dumpcap / tshark: config value, then env (DUMPCAP / TSHARK), then PATH, then Wireshark.app."""
    for cand in (configured, os.environ.get(name.upper())):
        if cand and os.access(cand, os.X_OK):
            return cand
    p = shutil.which(name)
    if p:
        return p
    p = os.path.join(WIRESHARK_BIN, name)
    return p if os.access(p, os.X_OK) else None


# ---------------------------------------------------------------------------------------------- decoding
@dataclass(frozen=True)
class Decoded:
    src: str
    sport: int
    dst: str
    dport: int
    seq: int
    syn: bool
    ack: bool
    fin: bool
    rst: bool
    ip_len: int           # IP total length (header + payload)
    payload_len: int      # TCP payload length from the IP/TCP headers (= tshark tcp.len)
    payload_off: int      # offset of the TCP payload in Frame.data


def decode(fr: Frame) -> Optional[Decoded]:
    """Link + IPv4/IPv6 + TCP headers. None for anything that is not a (first-fragment) TCP packet."""
    d, lt = fr.data, fr.linktype
    try:
        if lt == LINKTYPE_ETHERNET:
            off, et = 14, int.from_bytes(d[12:14], "big")
            while et in (0x8100, 0x88A8):          # VLAN tags
                et, off = int.from_bytes(d[off + 2:off + 4], "big"), off + 4
            ver = {0x0800: 4, 0x86DD: 6}.get(et)
        elif lt in (LINKTYPE_NULL, LINKTYPE_LOOP):
            fam = int.from_bytes(d[0:4], "big" if lt == LINKTYPE_LOOP else sys.byteorder)
            if fam not in (2, 24, 28, 30):
                fam = int.from_bytes(d[0:4], "little" if sys.byteorder == "big" else "big")
            off, ver = 4, (4 if fam == 2 else 6 if fam in (24, 28, 30) else None)
        elif lt in (LINKTYPE_RAW, DLT_RAW_BSD, DLT_RAW_ALT):
            off, ver = 0, d[0] >> 4
        else:
            return None
        if ver == 4:
            ihl = (d[off] & 0x0F) * 4
            total = int.from_bytes(d[off + 2:off + 4], "big")
            if d[off + 9] != 6 or int.from_bytes(d[off + 6:off + 8], "big") & 0x1FFF:
                return None                         # not TCP, or a non-first fragment
            if total == 0:                          # TSO frame: length not filled in; use the wire length
                total = fr.orig_len - off
            src, dst = socket.inet_ntop(socket.AF_INET, d[off + 12:off + 16]), socket.inet_ntop(socket.AF_INET, d[off + 16:off + 20])
            tcp, ip_payload = off + ihl, total - ihl
        elif ver == 6:
            plen = int.from_bytes(d[off + 4:off + 6], "big")
            nh, src = d[off + 6], socket.inet_ntop(socket.AF_INET6, d[off + 8:off + 24])
            dst = socket.inet_ntop(socket.AF_INET6, d[off + 24:off + 40])
            tcp, ip_payload, total = off + 40, plen, plen + 40
            while nh in (0, 43, 60, 44):            # hop-by-hop, routing, destination options, fragment
                if nh == 44:
                    if int.from_bytes(d[tcp + 2:tcp + 4], "big") & 0xFFF8:
                        return None
                    hl = 8
                else:
                    hl = (d[tcp + 1] + 1) * 8
                nh = d[tcp]
                tcp, ip_payload = tcp + hl, ip_payload - hl
            if nh != 6:
                return None
        else:
            return None
        sport, dport = int.from_bytes(d[tcp:tcp + 2], "big"), int.from_bytes(d[tcp + 2:tcp + 4], "big")
        seq = int.from_bytes(d[tcp + 4:tcp + 8], "big")
        thl = (d[tcp + 12] >> 4) * 4
        fl = d[tcp + 13]
        if thl < 20:
            return None
    except (IndexError, ValueError, OSError):
        return None                                  # frame truncated inside the headers
    return Decoded(src=src, sport=sport, dst=dst, dport=dport, seq=seq, syn=bool(fl & 0x02), ack=bool(fl & 0x10),
                   fin=bool(fl & 0x01), rst=bool(fl & 0x04), ip_len=total, payload_len=max(0, ip_payload - thl),
                   payload_off=tcp + thl)


# ---------------------------------------------------------------------------------------------- extraction
@dataclass
class _Hello:
    buf: bytearray
    next_seq: int
    segments: int


class Extractor:
    """Frame -> (Packet, bytes to keep). Keeps only per-direction ClientHello reassembly state, bounded."""

    def __init__(self, max_hello_bytes: int = 16384, max_hello_segments: int = 8, max_pending: int = 4096):
        self.max_hello_bytes = max_hello_bytes
        self.max_hello_segments = max_hello_segments
        self.max_pending = max_pending
        self.pending: "collections.OrderedDict[tuple, _Hello]" = collections.OrderedDict()
        self.counts = collections.Counter()

    def feed(self, fr: Frame) -> Optional[Tuple[Packet, int]]:
        h = decode(fr)
        if h is None:
            self.counts["not_tcp_or_undecodable"] += 1
            return None
        self.counts["tcp_packets"] += 1
        keep = min(h.payload_off, len(fr.data))       # default: headers only
        is_ch, sni = False, None
        key = (h.src, h.sport, h.dst, h.dport)
        captured = fr.data[h.payload_off:h.payload_off + h.payload_len]
        if h.payload_len > 0:
            st = self.pending.get(key)
            if st is None and looks_like_client_hello(captured):
                is_ch = True
                self.counts["client_hello"] += 1
                st = _Hello(bytearray(), h.seq, 0)
                self.pending[key] = st
                while len(self.pending) > self.max_pending:
                    self.pending.popitem(last=False)
                    self.counts["client_hello_dropped_state"] += 1
            if st is not None and h.seq == st.next_seq:
                need = client_hello_length(bytes(st.buf) + captured)
                part = captured if need is None else captured[:need - len(st.buf)]
                keep = h.payload_off + len(part)
                st.buf += part
                st.segments += 1
                st.next_seq = (h.seq + h.payload_len) & 0xFFFFFFFF
                info = parse_client_hello(bytes(st.buf))
                if info.status == "need_more" and len(captured) < h.payload_len:
                    del self.pending[key]                   # snaplen cut this segment: cannot reassemble
                    self.counts["client_hello_truncated_by_snaplen"] += 1
                elif info.status == "need_more" and (len(st.buf) >= self.max_hello_bytes
                                                     or st.segments >= self.max_hello_segments):
                    del self.pending[key]
                    self.counts["client_hello_too_long"] += 1
                elif info.status != "need_more":
                    del self.pending[key]
                    self.counts["client_hello_" + info.status] += 1
                    if info.status == "ok":
                        sni = info.sni
                        self.counts["sni_found" if sni else "sni_absent"] += 1
                        self.counts["ech"] += int(info.ech)
        p = Packet(ts=fr.ts_us / 1e6, src=h.src, sport=h.sport, dst=h.dst, dport=h.dport, payload_len=h.payload_len,
                   ip_len=h.ip_len, syn=h.syn, ack=h.ack, fin=h.fin, rst=h.rst, is_client_hello=is_ch,
                   client_hello_sni=sni)
        return p, keep


def packets_from_frames(frames: Iterable[Frame], extractor: Optional[Extractor] = None) -> Iterator[Packet]:
    ex = extractor or Extractor()
    for fr in frames:
        r = ex.feed(fr)
        if r is not None:
            yield r[0]


def packets_from_pcap(path: str, extractor: Optional[Extractor] = None) -> List[Packet]:
    with open(path, "rb") as f:
        return list(packets_from_frames(read_frames(f), extractor))


def trim_frames(frames: Iterable[Frame], out: BinaryIO, snaplen: int, extractor: Optional[Extractor] = None) -> int:
    """Write frames trimmed to headers + ClientHello. Returns the number of frames written."""
    ex = extractor or Extractor()
    w, n = None, 0
    for fr in frames:
        if w is None:
            w = PcapWriter(out, fr.linktype, snaplen)
        if fr.linktype != w.linktype:
            continue
        r = ex.feed(fr)
        if r is None:
            continue
        w.write(fr.ts_us, fr.data[:r[1]], fr.orig_len)
        n += 1
    return n


def packet_to_json(p: Packet) -> str:
    return json.dumps(dataclasses.asdict(p), separators=(",", ":"))


def packet_from_json(line: str) -> Packet:
    return Packet(**json.loads(line))


# ---------------------------------------------------------------------------------------------- permission
def bpf_facts(dumpcap: Optional[str], iface: str, sudo: bool = False) -> dict:
    f = {"platform": sys.platform, "dumpcap": dumpcap, "iface": iface, "sudo": sudo, "euid": os.geteuid()}
    if not dumpcap:
        return f
    cmd = (["sudo", "-n"] if sudo else []) + [dumpcap, "-i", iface, "-L"]   # -L opens the device: needs BPF access
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    f["open_ok"], f["open_err"] = r.returncode == 0, (r.stderr or r.stdout).strip()
    if sys.platform == "darwin":
        f["chmodbpf_installed"] = os.path.exists(CHMODBPF_PLIST)
        try:
            g = grp.getgrnam("access_bpf")
            f["group_exists"], f["group_gid"] = True, g.gr_gid
            user = os.environ.get("USER") or ""
            f["user_in_group_db"] = user in g.gr_mem
            f["process_has_group"] = g.gr_gid in os.getgroups()
        except KeyError:
            f["group_exists"] = False
        devs = [os.path.join("/dev", d) for d in os.listdir("/dev") if d.startswith("bpf")]
        f["bpf_group_rw"] = bool(devs) and all(
            (os.stat(d).st_gid == f.get("group_gid")) and (os.stat(d).st_mode & 0o060 == 0o060) for d in devs)
    return f


def diagnose(f: dict) -> List[str]:
    """Exact fix for a failed capture permission check (empty list = capture is possible)."""
    if not f.get("dumpcap"):
        return ["dumpcap not found (it ships with Wireshark). Install Wireshark:",
                "  brew install --cask wireshark      # or https://www.wireshark.org/download.html"]
    if f.get("open_ok"):
        return []
    err = f.get("open_err", "")
    if f.get("sudo"):
        return [f"`sudo -n dumpcap -i {f['iface']} -L` failed: {err}",
                "  Run `sudo -v` first (run_demo.sh --sudo-capture does this), or check the interface name:",
                "  /Applications/Wireshark.app/Contents/MacOS/dumpcap -D"]
    if not any(w in err.lower() for w in ("permission", "not permitted")):
        return [f"Capture on {f['iface']!r} failed (not a permission error): {err}",
                f"  Check the interface name: {f['dumpcap']} -D    (Wi-Fi on macOS is usually en0)"]
    fixes = [f"Cannot open {f['iface']} for capture: {err}"]
    if f.get("platform") == "darwin":
        if not f.get("chmodbpf_installed") or not f.get("group_exists"):
            fixes += ["Fix A (once): install Wireshark's ChmodBPF helper, then log out and back in:",
                      f'  open "{CHMODBPF_PKG}"']
        elif not f.get("user_in_group_db"):
            fixes += ["Fix A: add yourself to the access_bpf group, then log out and back in:",
                      '  sudo dseditgroup -o edit -a "$USER" -t user access_bpf']
        elif not f.get("process_has_group"):
            fixes += ["Fix A: you are in access_bpf but this login session predates it: log out and back in "
                      "(or restart the terminal app)."]
        elif not f.get("bpf_group_rw"):
            fixes += ["Fix A: /dev/bpf* lost the access_bpf group permission (ChmodBPF did not run since boot):",
                      "  sudo chgrp access_bpf /dev/bpf* && sudo chmod g+rw /dev/bpf*"]
    else:
        fixes += ["Fix A (Linux): sudo setcap cap_net_raw,cap_net_admin=eip " + f["dumpcap"]]
    fixes += ["Fix B: start only the capture (dumpcap) as root; the web server stays a normal user:",
              "  ./demo/run_demo.sh --sudo-capture"]
    return fixes


# ---------------------------------------------------------------------------------------------- dumpcap
def dumpcap_cmd(dumpcap: str, iface: str, cfg: dict, sudo: bool = False, duration: Optional[float] = None) -> List[str]:
    cmd = (["sudo", "-n"] if sudo else []) + [dumpcap, "-i", iface, "-f", cfg["bpf_filter"], "-s", str(cfg["snaplen"]),
                                             "-p", "-F", "pcap", "-q", "-w", "-"]
    if duration:
        cmd += ["-a", f"duration:{int(duration)}"]
    return cmd


def _spawn(args, cfg, duration=None) -> subprocess.Popen:
    dumpcap = find_tool("dumpcap", cfg.get("dumpcap"))
    probs = diagnose(bpf_facts(dumpcap, args.iface, args.sudo))
    if probs:
        print("\n".join(probs), file=sys.stderr)
        raise SystemExit(2)
    return subprocess.Popen(dumpcap_cmd(dumpcap, args.iface, cfg, args.sudo, duration), stdout=subprocess.PIPE,
                            bufsize=0)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def cmd_check(args, cfg) -> int:
    dumpcap = find_tool("dumpcap", cfg.get("dumpcap"))
    tshark = find_tool("tshark", cfg.get("tshark"))
    probs = diagnose(bpf_facts(dumpcap, args.iface, args.sudo))
    print(f"dumpcap: {dumpcap or 'NOT FOUND'}")
    print(f"tshark:  {tshark or 'NOT FOUND (needed only for demo/tests/test_pcap_parity.py)'}")
    if probs:
        print("\n".join(probs))
        return 2
    print(f"capture permission on {args.iface}: OK" + (" (via sudo)" if args.sudo else ""))
    return 0


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def cmd_live(args, cfg) -> int:
    # The server stops this process with SIGTERM (mode switch, shutdown). Turn it into KeyboardInterrupt so the
    # finally block below stops dumpcap; without it, dumpcap would outlive us until its next write hit a closed pipe.
    signal.signal(signal.SIGTERM, _raise_interrupt)
    proc = None
    ex = Extractor(cfg["max_client_hello_bytes"], cfg["max_client_hello_segments"])
    out = sys.stdout
    n, lag_sum, last_report = 0, 0.0, time.monotonic()
    try:
        proc = _spawn(args, cfg)
        for fr in read_frames(proc.stdout):
            r = ex.feed(fr)
            if r is None:
                continue
            out.write(packet_to_json(r[0]) + "\n")
            out.flush()
            n += 1
            lag_sum += time.time() - r[0].ts
            if time.monotonic() - last_report >= args.report_every:
                print(f"[capture] packets {n}, mean capture->parse lag {1000 * lag_sum / max(n, 1):.1f} ms, "
                      f"{dict(ex.counts)}", file=sys.stderr, flush=True)
                last_report = time.monotonic()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        if proc is not None:
            _stop(proc)
    return 0


def cmd_record(args, cfg) -> int:
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    proc = _spawn(args, cfg, duration=args.duration)
    ex = Extractor(cfg["max_client_hello_bytes"], cfg["max_client_hello_segments"])
    print(f"recording {args.iface} for {args.duration} s -> {args.out} (headers + ClientHello only); Ctrl-C stops",
          file=sys.stderr)
    tmp = args.out + ".part"
    n = 0
    try:
        with open(tmp, "wb") as f:
            n = trim_frames(read_frames(proc.stdout), f, cfg["snaplen"], ex)
    except KeyboardInterrupt:
        pass
    finally:
        _stop(proc)
    os.replace(tmp, args.out)
    flows = {tuple(sorted([(p.src, p.sport), (p.dst, p.dport)])) for p in packets_from_pcap(args.out)}
    print(f"wrote {n} trimmed frames, {len(flows)} TCP 5-tuples, counts {dict(ex.counts)}", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cfg = load_capture_config()
    for name in ("check", "live", "record"):
        s = sub.add_parser(name)
        s.add_argument("--iface", default=cfg["iface"])
        s.add_argument("--sudo", action="store_true", help="run dumpcap via `sudo -n` (run `sudo -v` first)")
        if name == "live":
            s.add_argument("--report-every", type=float, default=10.0, help="seconds between stderr status lines")
        if name == "record":
            s.add_argument("--out", required=True)
            s.add_argument("--duration", type=float, default=60.0)
    args = ap.parse_args(argv)
    if os.geteuid() == 0:
        print("Do not run demo.capture as root; use --sudo so that only dumpcap is privileged.", file=sys.stderr)
        return 2
    return {"check": cmd_check, "live": cmd_live, "record": cmd_record}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
